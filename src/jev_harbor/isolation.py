"""Trusted file snapshotting and unprivileged model subprocesses."""

import json
import os
import pickle
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from jev_tabular.agent_runtime import submission as bundle
from jev_tabular.hl_runtime import audit, replay
from jev_tabular.hl_runtime import submission as hl


def allow_runner(stage):
    """Only root and the model worker may traverse this temporary directory."""
    if os.geteuid() == 0:
        os.chown(stage, 0, 10002)
        stage.chmod(0o750)


def snapshot_file(source, dest, limit, *, dir_fd=None):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(source, flags, dir_fd=dir_fd), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Invalid bundle file")
        if info.st_size > limit:
            raise ValueError("Bundle too large")
        with dest.open("xb") as output:
            shutil.copyfileobj(stream, output)
            os.fchmod(output.fileno(), 0o644)
        if dest.stat().st_size != info.st_size:
            raise ValueError("File changed during copy")
        return info.st_size


def snapshot(source, dest, limit):
    """Copy regular files only. Never follow an agent-replaced link, even during copy."""
    bundle.files(source, limit)
    dest.mkdir()
    count = 0
    for directory, dirs, names, fd in os.fwalk(source):
        target = dest / Path(directory).relative_to(source)
        target.chmod(0o755)
        for name in dirs:
            (target / name).mkdir()
        for name in names:
            count += 1
            if count > 4096:
                raise ValueError("Bundle too large")
            limit -= snapshot_file(name, target / name, limit, dir_fd=fd)


def check_manifest(root, meta, mode):
    if mode == "ml":
        return bundle.validate_manifest(root, meta)
    manifest = bundle.validate_manifest(root, meta, hl.CONTRACT)
    if (root / "model.py").read_bytes() != hl.LOADER.encode():
        raise ValueError("Invalid model loader")
    # Only the frozen Python source is audited. A compiled module or bytecode
    # alongside it could otherwise take precedence at import time.
    for path in root.rglob("*"):
        if (
            path.is_file()
            and path.suffix != ".py"
            and str(path.relative_to(root)) not in {"manifest.json", "artifacts/model.joblib"}
        ):
            raise ValueError("Unexpected HL artifact")
    audit.audit_bundle(root, meta)
    return manifest


def restrict_filesystem(root, scratch):
    """Limit submitted code to its bundle, runtime libraries and private scratch space.

    Use the Linux Landlock ABI directly on the Docker images (x86-64 / arm64).
    In particular, a worker cannot read /data, /tests, /proc, another worker's
    files, or a copy of the labels left by the agent in a shared directory.
    """
    import ctypes
    import struct

    if sys.platform != "linux" or os.uname().machine not in ("x86_64", "aarch64"):
        raise RuntimeError("Model workers require Linux Landlock on x86-64 or arm64")
    libc = ctypes.CDLL(None, use_errno=True)
    create_ruleset, add_rule, restrict_self = 444, 445, 446
    path_beneath, no_new_privs = 1, 38
    execute, write, read, list_dir = 1, 2, 4, 8

    def checked(result):
        if result < 0:
            code = ctypes.get_errno()
            raise OSError(code, f"Landlock: {os.strerror(code)}")
        return result

    def allow(path, access):
        fd = os.open(path, os.O_PATH)
        try:
            rule = struct.pack("=Qi", access, fd)
            checked(libc.syscall(add_rule, rules, path_beneath, rule, 0))
        finally:
            os.close(fd)

    # ABI v1 handles the first 13 filesystem rights. ABI v3 also covers
    # cross-directory renames and truncation.
    abi = checked(libc.syscall(create_ruleset, 0, 0, 1))
    rights = (1 << (15 if abi >= 3 else 13)) - 1
    rules = checked(libc.syscall(create_ruleset, struct.pack("=Q", rights), 8, 0))
    try:
        for path in {"/usr", "/opt", "/lib", "/lib64", sys.prefix, sys.base_prefix}:
            if os.path.isdir(path):
                allow(path, read | list_dir | execute)
        for path in (
            "/etc/ld.so.cache",
            "/etc/localtime",
            "/etc/passwd",
            "/etc/group",
            "/etc/nsswitch.conf",
            "/dev/urandom",
            "/proc/self/maps",
        ):
            if os.path.exists(path):
                allow(path, read)
        allow("/dev/null", read | write)
        allow(root, read | list_dir)
        allow(scratch, rights & ~execute)
        checked(libc.prctl(no_new_privs, 1, 0, 0, 0))
        checked(libc.syscall(restrict_self, rules, 0))
    finally:
        os.close(rules)


def worker(action, mode):
    # Inputs are serialized by the trusted parent only. Never deserialize worker
    # output in that parent, including the opaque joblib produced by a refit.
    meta, X, y, features, seed = pickle.load(sys.stdin.buffer)
    root = Path.cwd()
    classes = meta["classes"]
    restrict_filesystem(root, os.environ["TMPDIR"])
    with os.fdopen(os.dup(1), "wb") as out:
        os.dup2(2, 1)
        if action in ("fold", "refit"):
            import joblib

            factory = json.loads((root / "manifest.json").read_text())["factory"]
            with replay.fitted(root, factory, X, y, seed) as model:
                if action == "refit":
                    joblib.dump(model, out)
                    return
                p = bundle.predict(model, features, classes)
        elif action == "check":
            contract = hl.CONTRACT if mode == "hl" else bundle.CONTRACT
            model = bundle.verify(root, meta, features, contract)
            if mode == "hl":
                audit.independence(model, features, classes)
            return
        elif action == "predict":
            start = time.monotonic()
            p = bundle.predict(bundle.load(root), features, classes)
            out.write(np.array([time.monotonic() - start], dtype="<f8").tobytes())
        else:
            raise ValueError("Unknown worker action")
        out.write(p.astype("<f8").tobytes())


def execute(root, meta, mode, action, deadline, features=None, *, X=None, y=None, seed=0):
    """Run one fold, refit, bundle check or prediction in a fresh process."""
    env = {
        "PYTHONPATH": "/opt",
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": "/nonexistent",
    }
    # Preserve the image's CPU limits in the otherwise clean worker environment.
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if key in os.environ:
            env[key] = os.environ[key]
    cmd = [sys.executable, "-sP", "-m", "jev_harbor.isolation", action, mode]
    public = {key: meta[key] for key in (*bundle.FIELDS, "seed", "max_bundle_mb")}
    classes = meta["classes"]
    rows = len(features) if action in ("predict", "fold") else 0
    expected = rows * (len(classes) or 1) + int(action == "predict")
    with (
        tempfile.TemporaryDirectory(dir=root.parent) as scratch,
        tempfile.TemporaryFile() as inputs,
        tempfile.TemporaryFile() as output,
        tempfile.TemporaryFile() as errors,
    ):
        env["TMPDIR"] = scratch
        identity = {}
        if os.geteuid() == 0:
            os.chown(scratch, 10002, 10002)
            identity = {"user": 10002, "group": 10002, "extra_groups": []}
        pickle.dump((public, X, y, features, seed), inputs, protocol=5)
        inputs.seek(0)
        result = subprocess.run(
            cmd,
            check=False,
            cwd=root,
            env=env,
            **identity,
            stdin=inputs,
            stdout=output,
            stderr=errors,
            timeout=deadline - time.monotonic(),
        )
        if result.returncode:
            errors.seek(max(0, errors.tell() - 4096))
            raise ValueError(errors.read().decode(errors="replace") or "Model process failed")
        output.seek(0)
        if action == "refit":
            artifact = output.read(meta["max_bundle_mb"] * 1024**2 + 1)
            if not artifact or len(artifact) > meta["max_bundle_mb"] * 1024**2:
                raise ValueError("Invalid refitted artifact size")
            path = root / "artifacts/model.joblib"
            path.write_bytes(artifact)
            path.chmod(0o644)
            return
        values = np.fromfile(output, dtype="<f8", count=expected + 1)
    if len(values) != expected:
        raise ValueError("Invalid model output length")
    if action == "check":
        return
    seconds = None
    if action == "predict":
        seconds, values = float(values[0]), values[1:]
        if not np.isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid inference time")
    if classes:
        values = values.reshape(rows, len(classes))
    bundle.validate(values, rows, classes)
    return values, seconds


if __name__ == "__main__":
    if sys.argv[1:] == ["--preflight"]:
        # Check the Docker host kernel and seccomp profile before a paid session.
        restrict_filesystem(Path.cwd(), "/tmp/pi-agent")
    else:
        worker(sys.argv[1], sys.argv[2])
