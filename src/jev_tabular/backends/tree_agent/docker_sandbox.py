"""Docker boundary. Only host-created inputs are bind-mounted, always read-only."""

import json
import subprocess
import threading
import time
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory

from ...errors import PredictionValidationError, SandboxTimeoutError


def image_id(image):
    try:
        return subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}}", image], timeout=15, text=True
        ).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise PredictionValidationError(
            f"Cannot inspect {image}. Check Docker access and build the configured image."
        ) from exc


class Sandbox:
    stop = None
    _active = None

    def interrupt(self, _):
        proc = self._active
        if proc is not None:
            proc.kill()

    def __init__(self, config, image, mounts, audit, runtime_module="jev_tree_tools.cli"):
        self.runtime_module = runtime_module
        self.config = config
        self.name = f"jev-agent-{self.phase}-{uuid.uuid4().hex}"
        self.audit = {"name": self.name, "image": image, "inputs": list(mounts), "removed": False}
        audit.append(self.audit)
        threads = max(1, int(config.cpus))
        self.args = [
            "docker",
            "run",
            "-d",
            "--name",
            self.name,
            "--pull=never",
            "--log-driver=none",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true",
            "--user=10001:10001",
            "--ipc=private",
            f"--pids-limit={config.pids_limit}",
            f"--cpus={config.cpus}",
            f"--memory={config.memory}",
            f"--memory-swap={config.memory}",
            "--tmpfs",
            "/tmp:rw,nosuid,nodev,size=1g",
            "--tmpfs",
            "/work:rw,nosuid,nodev,size=2g,uid=10001,gid=10001",
            "--ulimit",
            "nofile=1024:1024",
            "--ulimit",
            "fsize=536870912",
            "-e",
            "HOME=/work",
        ]
        # Docker client config can otherwise inject authenticated proxy URLs.
        for proxy in ("HTTP_PROXY", "HTTPS_PROXY", "FTP_PROXY", "ALL_PROXY", "NO_PROXY"):
            self.args.extend(["-e", f"{proxy}=", "-e", f"{proxy.lower()}="])
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            self.args.extend(["-e", f"{var}={threads}"])
        for target, path in mounts.items():
            self.args.extend(
                ["--mount", f"type=bind,source={path.resolve()},target={target},readonly"]
            )
        self.args.append(image)

    def __enter__(self):
        try:
            subprocess.run(
                self.args,
                check=True,
                stdout=subprocess.DEVNULL,
                timeout=min(30, self.config.max_wall_seconds),
            )
        except BaseException:
            self.remove(check=False)
            raise
        return self

    def remove(self, check=True):
        result = subprocess.run(
            ["docker", "rm", "-f", self.name], timeout=30, check=check, stdout=subprocess.DEVNULL
        )
        self.audit["removed"] = result.returncode == 0

    def __exit__(self, *args):
        self.remove()

    def execute(self, argv, timeout, limit, request=b"", *, quiet=False):
        if timeout <= 0:
            raise SandboxTimeoutError("Agent budget exhausted")
        # Bound output even for arbitrary Python writing directly to stdout.
        with subprocess.Popen(
            ["docker", "exec", "-i", self.name, *argv],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL if quiet else subprocess.STDOUT,
        ) as proc:
            self._active = proc
            if self.stop is not None and self.stop.done():
                proc.kill()
                raise SandboxTimeoutError("Agent stopped")
            expired = threading.Event()

            def kill():
                expired.set()
                proc.kill()

            timer = threading.Timer(timeout, kill)

            def send():
                try:
                    with proc.stdin:
                        proc.stdin.write(request)
                except BrokenPipeError:
                    # A process may exit before consuming its input. Preserve its diagnostics.
                    pass

            writer = threading.Thread(target=send, daemon=True)
            timer.start()
            writer.start()
            try:
                output = proc.stdout.read(limit + 1)
                if not quiet:
                    # Drain verbose tools without retaining the excess in host memory.
                    while chunk := proc.stdout.read(65536):
                        output = (output + chunk)[-limit:]
                    output = output[-limit:]
                if len(output) > limit:
                    raise PredictionValidationError("Sandbox output limit exceeded")
                status = proc.wait()
                if self.stop is not None and self.stop.done():
                    raise SandboxTimeoutError("Agent stopped")
                if expired.is_set():
                    raise SandboxTimeoutError("Sandbox tool deadline exceeded")
                return status, output
            finally:
                self._active = None
                timer.cancel()
                if proc.poll() is None:
                    proc.kill()
                writer.join()


class TrainingSandbox(Sandbox):
    phase = "train"
    deadline = None

    def tool(self, name, args, timeout):
        size = self.config.max_tool_output_chars
        # Allow TERM, five seconds for KILL, and Docker overhead within the job budget.
        host_timeout = timeout + 10
        if self.deadline is not None:
            host_timeout = min(host_timeout, self.deadline - time.monotonic())
        if timeout <= 0 or host_timeout <= 0:
            raise SandboxTimeoutError("Agent wall-clock budget exhausted")
        status, data = self.execute(
            [
                "/usr/bin/timeout", "--signal=TERM", "--kill-after=5", str(timeout),
                "python", "-u", "-P", "-m", self.runtime_module, name,
            ],
            host_timeout,
            4 * size + 4096,
            json.dumps(args).encode(),
        )
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise SandboxTimeoutError("Agent wall-clock budget exhausted")
        if status in (124, 137):
            return False, (
                f"Tool timed out after {timeout:g}s; "
                "use faster parameters or submit an existing model."
            )
        text = data.decode(errors="replace")
        if status or name == "run_python":
            return status == 0, text[-size:]
        if len(text) > size:
            return False, "Structured response exceeds max_tool_output_chars"
        return True, text

    def export(self, timeout, *, max_bytes=None):
        limit = max_bytes if max_bytes is not None else self.config.max_bundle_mb * 1024**2
        status, data = self.execute(
            ["python", "-P", "-m", self.runtime_module, "_export"],
            timeout,
            limit + 1048576,
            quiet=True,
        )
        if status:
            raise PredictionValidationError("Submission export failed")
        return data


class EvalSandbox(Sandbox):
    phase = "eval"

    def predict(self, timeout, expected):
        status, data = self.execute(
            ["python", "-P", "-m", self.runtime_module, "_predict"], timeout, expected, quiet=True
        )
        if status or len(data) != expected:
            raise PredictionValidationError("Invalid evaluation output or model execution failed")
        return data


def extract_bundle(data, directory, meta, *, handoff=False):
    """Decode only length-prefixed regular files into a new private directory."""
    size = int.from_bytes(data[:4], "big")
    if not 0 < size <= 1048576:
        raise ValueError("Invalid bundle header")
    files = json.loads(data[4 : 4 + size])
    payload = memoryview(data)[4 + size :]
    if (
        not isinstance(files, list)
        or len(files) > 4096
        or len(payload) > meta["max_bundle_mb"] * 1024**2 * (2 if handoff else 1)
    ):
        raise ValueError("Invalid bundle size")
    directory.mkdir()
    for name, length in files:
        path = Path(name)
        if (
            path.is_absolute()
            or ".." in path.parts
            or len(path.parts) > 32
            or type(length) is not int
            or not 0 <= length <= len(payload)
        ):
            raise ValueError("Invalid submission entry")
        dest = directory / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(payload[:length])
        payload = payload[length:]
    if handoff:
        if payload or {p.name for p in directory.iterdir()} != {"submission", "handoff"}:
            raise ValueError("Invalid HL export")
        return
    if payload or not (directory / "model.py").is_file():
        raise ValueError("Invalid submission")
    from ...agent_runtime.submission import validate_manifest

    validate_manifest(directory, meta)


def prepare_mount(root):
    """Make a private staging tree readable by the unprivileged container UID."""
    root.chmod(0o755)
    for path in root.rglob("*"):
        path.chmod(0o755 if path.is_dir() else 0o644)


TREE_PROBE = "import jev_tree_tools.cli, lightgbm, catboost, xgboost, optuna"


def check_sandbox(config, runtime_module="jev_tree_tools.cli", *, probe=TREE_PROBE):
    image = image_id(config.docker_image)
    audit = []
    with TemporaryDirectory() as tmp:
        data = Path(tmp) / "data"
        data.mkdir()
        prepare_mount(data)
        with TrainingSandbox(config, image, {"/data": data}, audit, runtime_module) as box:
            status, result = box.execute(
                [
                    "python",
                    "-c",
                    """import os,socket,pathlib
assert os.getuid()==10001 and os.statvfs("/").f_flag & os.ST_RDONLY
assert os.statvfs("/data").f_flag & os.ST_RDONLY
os.listdir("/data")
assert set(os.listdir("/sys/class/net"))=={"lo"}
assert int(next(s.split()[1] for s in open("/proc/self/status") if s.startswith("CapEff:")),16)==0
for path in ("/work","/tmp"):
    pathlib.Path(path,"probe").touch()
""" + probe,
                ],
                30,
                4096,
            )
            if status:
                raise PredictionValidationError(
                    "Sandbox check failed " + result.decode(errors="replace")
                )
    return audit[0]
