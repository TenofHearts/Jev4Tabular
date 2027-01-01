"""Export a single model/mode Harbor job to the existing Jev run layout."""

import argparse
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from jev_tabular.agent_runtime.submission import validate
from jev_tabular.evaluation import score_predictions
from jev_tabular.prediction import PredictionResult
from jev_tabular.runs import job_directory, write_results
from jev_tabular.storage import atomic_json


def read(path):
    return json.loads(path.read_text())


def prediction(meta, p):
    classes = meta["classes"]
    validate(p, len(meta["index"]), classes)
    if not classes:
        return PredictionResult([], {}, p.tolist())
    order = np.argsort(-p, axis=1, kind="stable")
    return PredictionResult(
        classes,
        {str(i): c for i, c in enumerate(classes)},
        [classes[i] for i in order[:, 0]],
        pd.DataFrame(p, columns=classes),
        details={"ranked_classes": order.astype(str).tolist()},
    )


def cross_check(task_dir, meta, pred, reward):
    y = pd.read_parquet(task_dir / "tests/y_test.parquet").iloc[:, 0]
    task = SimpleNamespace(eval_metric=meta["cv_metric"], problem_type=meta["problem_type"])
    values = pred.probabilities if pred.classes else np.asarray(pred.predictions)
    official = score_predictions(task, y, values)
    if not np.isclose(official["score"], reward, atol=1e-9, rtol=0):
        raise ValueError(f"{task_dir}: official score {official['score']} differs from {reward}")


def export(job_dir, output_dir, check=False):
    if output_dir.is_symlink() or (
        output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir()))
    ):
        raise ValueError(f"Use a fresh export directory: {output_dir}")
    job_result = job_dir / "result.json"
    if not job_result.is_file():
        raise ValueError(f"Missing Harbor job result: {job_result}")
    plan = read(job_result)
    total = plan.get("n_total_trials")
    stats = plan.get("stats", {})
    paths = sorted(job_dir.glob("*/result.json"))
    if (
        not paths
        or len(paths) != total
        or stats.get("n_completed_trials", total) != total
        or stats.get("n_pending_trials")
        or stats.get("n_running_trials")
        or stats.get("n_cancelled_trials")
    ):
        raise ValueError(
            f"Incomplete Harbor job: found {len(paths)} of {total} trial results, "
            f"{stats.get('n_running_trials', 0)} running, {stats.get('n_pending_trials', 0)} pending"
        )

    completed = []
    summary = {"planned_jobs": total, "completed": [], "failed": []}
    metadata = {"jobs": []}
    for path in paths:
        trial = read(path)
        source = path.parent
        verifier = source / "verifier"
        reward_path = verifier / "reward.json"
        reward = read(reward_path) if reward_path.exists() else {}
        if not reward.get("valid") or not trial.get(
            "reward_valid", not trial.get("exception_info")
        ):
            summary["failed"].append(
                {
                    "trial": source.name,
                    "exception": trial.get("exception_info"),
                    "error": (verifier / "error.txt").read_text()
                    if (verifier / "error.txt").exists()
                    else None,
                }
            )
            continue
        info = read(verifier / "summary.json")
        meta = info["task"]
        job = meta["job"]
        model = trial["agent_info"].get("model_info") or {}
        tournament = source / "agent/tournament.json"
        stages = read(tournament) if tournament.exists() else {}
        identity = {
            "protocol": stages.get("protocol", f"harbor-pi-{info['mode']}-v1"),
            "model_identity": {"model": model.get("name"), "provider": model.get("provider")},
            "tabarena_revision": meta["tabarena_revision"],
        }
        if completed and any(metadata[k] != value for k, value in identity.items()):
            raise ValueError("Export one model, mode and TabArena revision at a time")
        metadata.update(identity)
        if job in metadata["jobs"]:
            raise ValueError(f"Duplicate split: {job}")
        metadata["jobs"].append(job)
        with np.load(verifier / "predictions.npz", allow_pickle=False) as archive:
            pred = prediction(meta, archive["predictions"])
        score = reward["reward"]
        if check:
            cross_check(Path(trial["task_id"]["path"]), meta, pred, score)
        metric = job["metric"]
        metrics = dict(
            reward, metric=metric, score=score, error=1 - score if metric == "roc_auc" else -score
        )
        agent = trial.get("agent_result") or {}
        tokens = {
            "input_tokens": agent.get("n_input_tokens"),
            "output_tokens": agent.get("n_output_tokens"),
            "cached_input_tokens": agent.get("n_cache_tokens"),
        }
        seconds = (
            datetime.fromisoformat(trial["finished_at"])
            - datetime.fromisoformat(trial["started_at"])
        ).total_seconds()
        result = {
            "status": "complete",
            "job": job,
            "metrics": metrics,
            "evaluated_rows": len(meta["index"]),
            "tokens": tokens,
            "cost_usd": agent.get("cost_usd"),
            "total_seconds": seconds,
            "prediction_requests": (agent.get("metadata") or {}).get("turns"),
            "harbor_trial": source.name,
            "predict_seconds": reward["infer_seconds"],
        }
        dest = job_directory(output_dir, SimpleNamespace(**job))
        marker = dest / "result.json"
        if marker.exists():
            raise ValueError(f"Use a fresh export directory. Existing result: {marker}")
        if stages:
            result["winner"] = stages["winner"]
            atomic_json(dest / "tournament.json", stages)
        atomic_json(dest / "predictions.json", pred.payload(meta["index"]))
        atomic_json(dest / "requests.json", [])  # Native event streams remain in the Harbor job.
        atomic_json(marker, result)
        completed.append((marker, result))
        summary["completed"].append(job)
    summary["status"] = "failed" if summary["failed"] else "complete"
    write_results(output_dir, completed)
    atomic_json(output_dir / "metadata.json", metadata)
    atomic_json(output_dir / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cross-check", dest="check", action="store_true")
    export(**vars(parser.parse_args()))
