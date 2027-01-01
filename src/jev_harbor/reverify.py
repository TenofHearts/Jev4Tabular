"""Independent HL selection. Only root-owned snapshots can become starters."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, BadZipFile, ZipFile

import numpy as np
import pandas as pd

from jev_tabular.agent_runtime import submission as bundle
from jev_tabular.hl_runtime import audit, replay, submission

from . import HL_PROTOCOL
from .atomic import publish_pair
from .isolation import allow_runner, check_manifest, execute, snapshot, snapshot_file


def publish(verified, work):
    """Replace each whole directory, keeping a gradeable submission during swaps."""
    with TemporaryDirectory(dir=work) as tmp:
        stage = Path(tmp)
        for name in ("submission", "handoff"):
            shutil.copytree(verified / name, stage / name)
            (stage / name).chmod(0o700)
        publish_pair(stage, work)


def replay_and_refit(root, meta, X, y, end):
    # Keep validation labels and other folds out of each model process.
    timeout = meta.get("eval_timeout_seconds", 180)
    deadline = min(end, time.monotonic() + timeout)
    classes = meta["classes"]
    p = np.empty((len(y), len(classes)) if classes else len(y))
    for i, (train, valid) in enumerate(replay.folds(y, meta)):
        p[valid], _ = execute(
            root,
            meta,
            "hl",
            "fold",
            deadline,
            X.iloc[valid].reset_index(drop=True),
            X=X.iloc[train].reset_index(drop=True),
            y=y.iloc[train].reset_index(drop=True),
            seed=(meta["seed"] + i) % 2**32,
        )
    deadline = min(end, time.monotonic() + timeout)
    execute(root, meta, "hl", "refit", deadline, X=X, y=y)
    execute(
        root, meta, "hl", "check", deadline, X.sample(min(len(X), 128), random_state=meta["seed"])
    )
    return p


def verify_starter(starter, root):
    def paths(folder):
        return {p.relative_to(folder) for p in folder.rglob("*") if p.is_file()}

    if paths(starter) != paths(root):
        raise ValueError("Starter file set changed")
    for name in paths(root):
        if (
            str(name) != "manifest.json"
            and (starter / name).read_bytes() != (root / name).read_bytes()
        ):
            raise ValueError("Starter modified")
    record = json.loads((starter / "manifest.json").read_text())
    exported = json.loads((root / "manifest.json").read_text())
    for field in ("present_artifacts", "missing_artifacts"):
        exported.pop(field, None)
        record.pop(field, None)
    if exported != record:
        raise ValueError("Starter manifest changed")
    return record


def cv_scores(meta, y, truth, p):
    scores = [replay.score(meta["cv_metric"], truth[v], p[v]) for _, v in replay.folds(y, meta)]
    cv = float(np.mean(scores))
    if not np.isfinite(cv):
        raise ValueError("Non-finite CV score")
    return cv, scores


def trial_paths(candidate_dir):
    trials = candidate_dir / "trials"
    if trials.is_symlink() or not trials.is_dir():
        return []
    return sorted(
        path
        for path in trials.iterdir()
        if re.fullmatch(r"t_[0-9]{3,}", path.name)
        and not path.is_symlink()
        and (path / "trial.json").is_file()
    )


def trial_score(path, meta, y, truth, limit):
    # OOF is an untrusted ordering hint only. Read exactly the uncompressed
    # float64 array written by evaluate_policy, without allocating from its header.
    with TemporaryDirectory() as tmp:
        trial = Path(tmp) / "trial"
        snapshot(path, trial, limit)
        keys = ("trial", "factory", "source_digest", "oof_digest")
        raw = json.loads((trial / "trial.json").read_text())
        if not isinstance(raw, dict) or not all(isinstance(raw.get(k), str) for k in keys):
            raise ValueError("Invalid trial record")
        record = {k: raw[k] for k in keys}
        if record["trial"] != path.name:
            raise ValueError("Trial ID mismatch")
        if audit.fingerprint(trial, record["factory"]) != record["source_digest"]:
            raise ValueError("Trial sources changed")
        oof = trial / "oof.npz"
        if hashlib.sha256(oof.read_bytes()).hexdigest() != record["oof_digest"]:
            raise ValueError("Trial OOF changed")
        classes = meta["classes"]
        expected = (len(y), len(classes)) if classes else (len(y),)
        with ZipFile(oof) as archive:
            entry = archive.getinfo("predictions.npy")
            if entry.compress_type != ZIP_STORED or entry.file_size > limit:
                raise ValueError("Invalid OOF archive")
            with archive.open(entry) as stream:
                fmt = np.lib.format
                if fmt.read_magic(stream) != (1, 0):
                    raise ValueError("Invalid OOF format")
                shape, fortran, dtype = fmt.read_array_header_1_0(stream)
                if shape != expected or fortran or dtype != np.dtype(float):
                    raise ValueError("Invalid OOF predictions")
                p = np.frombuffer(stream.read(), dtype=float).reshape(expected)
        bundle.validate(p, len(y), classes)
        cv, _ = cv_scores(meta, y, truth, p)
        return cv, record


def stage_trial(stage, path, record, meta, limit):
    """Build a source-only bundle. The isolated refit worker creates its pickle."""
    frozen, root = stage / "diagnostics", stage / "submission"
    snapshot(path, frozen, limit)
    root.mkdir()
    (root / "artifacts").mkdir()
    submission.copy_sources(frozen, root)
    (root / "model.py").write_text(submission.LOADER)
    manifest = {
        **submission.CONTRACT,
        **{k: meta[k] for k in bundle.FIELDS},
        **record,
        "model_family": "hl",
        "notes": "",
        "cv_score": None,
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    # The root-only staging directory becomes traversable to the model worker.
    # The sibling diagnostics directory stays private.
    frozen.chmod(0o700)
    for item in [root, *root.rglob("*")]:
        item.chmod(0o755 if item.is_dir() else 0o644)


def collect_diagnostics(stage, candidate_dir, limit):
    handoff, diagnostics = stage / "handoff", stage / "diagnostics"
    # Reports may be written after the last explicit checkpoint. Only copy
    # regular, bounded files. Optional notes must not invalidate a working model.
    remaining = limit - sum(size for _, size in bundle.files(handoff, limit))
    names = [*audit.ARTIFACTS, "trials.jsonl"]
    names.extend(p.name for p in sorted(diagnostics.glob("contrast_*.npz")))
    for name in names:
        dest = handoff / name
        sources = [diagnostics / name]
        if name in audit.ARTIFACTS or name == "trials.jsonl":
            sources.insert(0, candidate_dir / name)
        for source in sources:
            try:
                remaining -= snapshot_file(source, dest, remaining)
                break
            except (OSError, ValueError):
                dest.unlink(missing_ok=True)


def verify_one(meta, data, candidate_dir, starter_dir, verified_dir, y, truth, end, trial=None):
    limit = meta["max_bundle_mb"] * 1024**2
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        root, handoff = stage / "submission", stage / "handoff"
        if trial is None:
            snapshot(candidate_dir / "submission", root, limit)
        else:
            stage_trial(stage, *trial, meta, limit)
        manifest = check_manifest(root, meta, "hl")
        allow_runner(stage)
        starter = starter_dir and starter_dir / "submission"
        # A starter copy carries the host's manifest marker. An independent
        # rerun can match every digest and trial ID. Always verify marked copies.
        if trial is None and (manifest["trial"] == "starter" or "verified_by" in manifest):
            if not starter:
                raise ValueError("No starter available")
            record = verify_starter(starter, root)
            oof = starter_dir / "handoff/oof.npz"
            if hashlib.sha256(oof.read_bytes()).hexdigest() != record["oof_digest"]:
                raise ValueError("Starter OOF changed")
            with np.load(oof, allow_pickle=False) as archive:
                p = archive["predictions"]
            bundle.validate(p, len(y), meta["classes"])
            source = "starter"
        else:
            if trial is None:
                # Explicit submissions must contain a pickle. Never load it.
                (root / "artifacts/model.joblib").unlink()
            p = replay_and_refit(root, meta, pd.read_parquet(data / "X_train.parquet"), y, end)
            source = "fallback" if trial else "explicit"
        cv, scores = cv_scores(meta, y, truth, p)
        original = candidate_dir / "handoff"
        if trial is None and original.exists():
            snapshot(original, stage / "diagnostics", limit)
        handoff.mkdir()
        submission.copy_sources(root, handoff)
        (handoff / "model.py").unlink()
        np.savez(handoff / "oof.npz", predictions=p)
        collect_diagnostics(stage, candidate_dir, limit)
        digest = hashlib.sha256((handoff / "oof.npz").read_bytes()).hexdigest()
        result = {
            "cv_score": cv,
            "factory": manifest["factory"],
            "source_digest": manifest["source_digest"],
            "oof_digest": digest,
            "present_artifacts": [n for n in audit.ARTIFACTS if (handoff / n).is_file()],
            "missing_artifacts": [n for n in audit.ARTIFACTS if not (handoff / n).is_file()],
        }
        manifest.update(result, fold_scores=scores, verified_by=HL_PROTOCOL)
        (root / "manifest.json").write_text(json.dumps(manifest, allow_nan=False))
        result["bundle_bytes"] = audit.audit_bundle(root, meta)
        bundle.files(handoff, limit)
        verified_dir.mkdir(parents=True, exist_ok=False)
        for folder in (root, handoff):
            snapshot(folder, verified_dir / folder.name, limit)
        return {
            **result,
            "submission_source": source,
            "selected_trial": "starter" if source == "starter" else manifest["trial"],
        }


def reverify(meta, data, candidate_dir, starter_dir=None, verified_dir=None):
    if candidate_dir.is_symlink():
        raise ValueError("Invalid candidate directory")
    # Harbor caps this entire command at 2 * eval_timeout + 30s. Reserve five
    # seconds for interpreter startup, cleanup and returning the diagnostics.
    end = time.monotonic() + 2 * meta.get("eval_timeout_seconds", 180) + 25
    y = pd.read_parquet(data / "y_train.parquet").iloc[:, 0]
    truth = replay.targets(y, meta["classes"])
    if verified_dir is None:
        verified_dir = Path("/var/lib/jev") / candidate_dir.parent.name / candidate_dir.name
    paths = trial_paths(candidate_dir)
    info = {"evaluated_trials": len(paths), "fallback_attempts": 0, "fallback_rejections": []}

    def verify(trial=None):
        return verify_one(
            meta, data, candidate_dir, starter_dir, verified_dir, y, truth, end, trial
        )

    # Even a dangling symlink is an invalid explicit submission, never an opt-in
    # to fallback. Do not consult trial scores when the agent made a selection.
    if os.path.lexists(candidate_dir / "submission"):
        return {**verify(), **info}

    def reject(path, exc):
        info["fallback_rejections"].append(
            {"trial": path.name, "reason": f"{type(exc).__name__}: {exc}"[-256:]}
        )

    ranked = []
    direction = -1 if meta["cv_metric"] == "roc_auc" else 1
    for path in paths:
        if time.monotonic() >= end:
            break
        try:
            cv, record = trial_score(path, meta, y, truth, meta["max_bundle_mb"] * 1024**2)
            ranked.append((direction * cv, int(path.name[2:]), path, record))
        except (ValueError, KeyError, TypeError, SyntaxError, OSError, BadZipFile, EOFError) as exc:
            reject(path, exc)

    for _, _, path, record in sorted(ranked):
        if time.monotonic() >= end:
            break
        info["fallback_attempts"] += 1
        try:
            return {**verify((path, record)), **info}
        except (
            ValueError,
            KeyError,
            TypeError,
            SyntaxError,
            OSError,
            subprocess.TimeoutExpired,
        ) as exc:
            reject(path, exc)
    exhausted = time.monotonic() >= end
    return {
        "submission_source": "none",
        "selected_trial": None,
        "error": "Verification deadline exhausted"
        if exhausted
        else "No deployable evaluated trial",
        **info,
    }


if __name__ == "__main__":
    publish(Path(sys.argv[1]), Path("/work"))
