"""Offline test verifier. Labels and reward files stay in the parent process."""

import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from jev_tabular.agent_runtime import submission as bundle
from jev_tabular.evaluation import classification_metrics, ranking_metrics, regression_metrics
from jev_tabular.hl_runtime import replay

from .isolation import allow_runner, check_manifest, execute, snapshot


def metrics(meta, y, p):
    metric, classes = meta["cv_metric"], meta["classes"]
    truth = replay.targets(y, classes)
    primary = replay.score(metric, truth, p)
    if classes:
        ranking = np.argsort(-p, axis=1, kind="stable")
        extra = classification_metrics(y, [classes[i] for i in ranking[:, 0]])
        if len(classes) > 2:
            extra.update(
                ranking_metrics(
                    y, {str(i): c for i, c in enumerate(classes)}, ranking.astype(str).tolist()
                )
            )
    else:
        extra = regression_metrics(y, p)
        baseline = np.sqrt(np.mean((truth - meta["train_mean"]) ** 2))
        if baseline:
            extra["rmse_ratio"] = float(primary / baseline)
    return {
        "valid": 1,
        "reward": primary if metric == "roc_auc" else -primary,
        metric: primary,
        **{k: v for k, v in extra.items() if v is not None},
    }


def verify(mode, submission, test_dir, output_dir, data=Path("/data")):
    if output_dir.is_symlink():
        raise ValueError("Invalid verifier output directory")
    output_dir.mkdir(exist_ok=True, parents=True)
    failure = {"valid": 0, "reward": -1e9}
    # Never open an existing output for writing, even on a retry. Publish
    # regular files by rename and make the successful reward visible last.
    with TemporaryDirectory(dir=output_dir) as tmp:
        pending = Path(tmp)
        for name in ("reward.txt", "summary.json", "predictions.npz", "error.txt"):
            (output_dir / name).unlink(missing_ok=True)
        reward_path = pending / "reward.json"
        reward_path.write_text(json.dumps(failure))
        reward_path.replace(output_dir / "reward.json")
        result = evaluate(mode, submission, test_dir, pending, data, failure)
        for path in pending.iterdir():
            path.replace(output_dir / path.name)
        reward_path.write_text(json.dumps(result, allow_nan=False))
        reward_path.replace(output_dir / "reward.json")
        return result


def evaluate(mode, submission, test_dir, output_dir, data, failure):
    summary = {"mode": mode}
    predictions = output_dir / "predictions.npz"
    error = output_dir / "error.txt"
    try:
        meta = json.loads((test_dir / "task_meta.json").read_text())
        summary["task"] = meta
        limit = meta["max_bundle_mb"] * 1024**2
        with TemporaryDirectory() as tmp:
            stage = Path(tmp)
            root = stage / "eval_bundle"
            snapshot(submission, root, limit)
            entries = bundle.files(root, limit)
            manifest = check_manifest(root, meta, mode)
            json.dumps(manifest, allow_nan=False)
            summary["manifest"] = manifest
            lines = sum(
                bool(line.strip())
                for name, _ in entries
                if name.endswith(".py") and not (mode == "hl" and name == "model.py")
                for line in (root / name).read_bytes().splitlines()
            )
            y = pd.read_parquet(test_dir / "y_test.parquet").iloc[:, 0]
            allow_runner(stage)
            deadline = time.monotonic() + meta.get("eval_timeout_seconds", 180)
            X = pd.read_parquet(data / "X_train.parquet")
            probe = X.sample(min(len(X), 128), random_state=meta["seed"])
            execute(root, meta, mode, "check", deadline, probe)
            features = pd.read_parquet(test_dir / "X_test.parquet")
            if len(features) != len(y):
                raise ValueError("Mismatched test lengths")
            p, seconds = execute(root, meta, mode, "predict", deadline, features)
            result = {
                **metrics(meta, y, p),
                "infer_seconds": seconds,
                "loc": lines,
                "bundle_bytes": sum(size for _, size in entries),
            }
            json.dumps(result, allow_nan=False)
            np.savez(predictions, predictions=p)
    except Exception as exc:  # noqa: BLE001 - report failures at the process boundary
        result = failure
        summary["error"] = f"{type(exc).__name__}: {exc}"
        error.write_text(summary["error"])
    summary["metrics"] = result
    (output_dir / "summary.json").write_text(json.dumps(summary, allow_nan=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["ml", "hl"], required=True)
    for arg in ("submission", "test-dir", "output-dir"):
        parser.add_argument("--" + arg, required=True, type=Path)
    verify(**vars(parser.parse_args()))
