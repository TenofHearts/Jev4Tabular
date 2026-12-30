"""Independent HL selection. Only root-owned snapshots can become starters."""

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from jev_tabular.agent_runtime import submission as bundle
from jev_tabular.hl_runtime import audit, replay, submission

from .isolation import allow_runner, check_manifest, execute, snapshot


def publish(verified, work):
    """Replace each whole directory, keeping a gradeable submission during swaps."""
    import ctypes

    with TemporaryDirectory(dir=work) as tmp:
        for name in ("submission", "handoff"):
            new, current = Path(tmp) / name, work / name
            shutil.copytree(verified / name, new)
            new.chmod(0o700)
            if not current.exists():
                new.rename(current)
                continue
            # Linux renameat2(RENAME_EXCHANGE) atomically swaps nonempty trees.
            libc = ctypes.CDLL(None, use_errno=True)
            at_fdcwd, exchange = -100, 2
            if libc.renameat2(at_fdcwd, os.fsencode(new), at_fdcwd, os.fsencode(current), exchange):
                code = ctypes.get_errno()
                raise OSError(code, os.strerror(code))


def replay_and_refit(root, meta, X, y):
    # Discard the agent's pickle before any submitted code runs. Keep validation
    # labels and other folds out of each process, even through Python globals.
    (root / "artifacts/model.joblib").unlink()
    timeout = meta.get("eval_timeout_seconds", 180)
    deadline = time.monotonic() + timeout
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
    deadline = time.monotonic() + timeout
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


def reverify(meta, data, candidate_dir, starter_dir=None, verified_dir=None):
    if candidate_dir.is_symlink():
        raise ValueError("Invalid candidate directory")
    limit = meta["max_bundle_mb"] * 1024**2
    y = pd.read_parquet(data / "y_train.parquet").iloc[:, 0]
    truth = replay.targets(y, meta["classes"])
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        root, handoff = stage / "submission", stage / "handoff"
        snapshot(candidate_dir / "submission", root, limit)
        manifest = check_manifest(root, meta, "hl")
        allow_runner(stage)
        starter = starter_dir and starter_dir / "submission"
        previous = json.loads((starter / "manifest.json").read_text()) if starter else None
        # submit_model('starter') preserves the original trial id. A fresh
        # candidate may also be t_001, so compare the full source identity.
        same = previous and all(
            manifest[k] == previous[k] for k in ("trial", "factory", "source_digest", "oof_digest")
        )
        if manifest["trial"] == "starter" or same:
            if not starter:
                raise ValueError("No starter available")
            record = verify_starter(starter, root)
            oof = starter_dir / "handoff/oof.npz"
            if hashlib.sha256(oof.read_bytes()).hexdigest() != record["oof_digest"]:
                raise ValueError("Starter OOF changed")
            with np.load(oof, allow_pickle=False) as archive:
                p = archive["predictions"]
            bundle.validate(p, len(y), meta["classes"])
        else:
            p = replay_and_refit(root, meta, pd.read_parquet(data / "X_train.parquet"), y)
        scores = [replay.score(meta["cv_metric"], truth[v], p[v]) for _, v in replay.folds(y, meta)]
        cv = float(np.mean(scores))
        if not np.isfinite(cv):
            raise ValueError("Non-finite CV score")
        # Preserve diagnostics, but always rebuild sources and OOF from the frozen submission.
        original = candidate_dir / "handoff"
        if original.exists():
            diagnostics = stage / "diagnostics"
            snapshot(original, diagnostics, limit)
        handoff.mkdir()
        submission.copy_sources(root, handoff)
        (handoff / "model.py").unlink()
        if original.exists():
            for path in diagnostics.iterdir():
                if path.is_file() and (
                    path.name in audit.ARTIFACTS
                    or path.name == "trials.jsonl"
                    or path.match("contrast_*.npz")
                ):
                    shutil.copyfile(path, handoff / path.name)
        np.savez(handoff / "oof.npz", predictions=p)
        digest = hashlib.sha256((handoff / "oof.npz").read_bytes()).hexdigest()
        result = {
            "cv_score": cv,
            "factory": manifest["factory"],
            "source_digest": manifest["source_digest"],
            "oof_digest": digest,
            "present_artifacts": [n for n in audit.ARTIFACTS if (handoff / n).is_file()],
            "missing_artifacts": [n for n in audit.ARTIFACTS if not (handoff / n).is_file()],
        }
        manifest.update(result, fold_scores=scores)
        (root / "manifest.json").write_text(json.dumps(manifest, allow_nan=False))
        result["bundle_bytes"] = audit.audit_bundle(root, meta)
        bundle.files(handoff, limit)
        if verified_dir is None:
            verified_dir = Path("/var/lib/jev") / candidate_dir.parent.name / candidate_dir.name
        verified_dir.mkdir(parents=True, exist_ok=False)
        for folder in (root, handoff):
            snapshot(folder, verified_dir / folder.name, limit)
        return result


if __name__ == "__main__":
    publish(Path(sys.argv[1]), Path("/work"))
