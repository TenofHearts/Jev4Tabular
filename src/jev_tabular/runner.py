"""Run official held-out splits with per-job atomic completion and row-level recovery."""
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from .classifier import scalar
from .storage import atomic_json, digest
from .tasks import TABARENA_REVISION, load_task


def package_versions():
    result = {}
    for name in ("jev-tabular", "typesafe-sdk", "tabarena", "bencheval", "pandas", "numpy"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = "unavailable"
    return result


def score_predictions(task, y, probabilities):
    """Use the task's official scorer and its framework label ordering."""
    from autogluon.core.data.label_cleaner import LabelCleaner
    from autogluon.core.metrics import get_metric
    scorer = get_metric(task.eval_metric, problem_type=task.problem_type)
    # Encoding is confined to evaluation; Jev always sees original semantic labels.
    cleaner = LabelCleaner.construct(problem_type=task.problem_type, y=pd.Series(probabilities.columns))
    encoded_y = cleaner.transform(y)
    # LabelCleaner's transform_proba renames columns in place; it does not sort
    # them. Align the original-label frame first, including binary positive class.
    ordered = probabilities.loc[:, cleaner.ordered_class_labels]
    encoded_p = cleaner.transform_proba(ordered, as_pandas=True)
    if scorer.needs_pred:
        values = probabilities.idxmax(axis=1)
        pred = cleaner.transform(values)
    elif task.problem_type == "binary":
        pred = encoded_p.iloc[:, 1].to_numpy() if getattr(encoded_p, "ndim", 1) == 2 else np.asarray(encoded_p)
    else:
        pred = np.asarray(encoded_p)
    return {"metric": task.eval_metric, "score": float(scorer(encoded_y, pred)),
            "error": float(scorer.error(encoded_y, pred))}


def run(config, jobs, backend, *, task_loader=load_task, model_factory=None, scorer=score_predictions):
    if model_factory is None:
        from .adapter import JevSystemModel
        model_factory = JevSystemModel
    identity = dict(backend.identity)
    experiment = {"configuration": config.redacted(), "model_identity": identity,
                  "tabarena_revision": TABARENA_REVISION, "packages": package_versions(),
                  "jobs": [j.public() for j in jobs], "protocol": "zero-shot-v1"}
    root = Path(config.output_dir) / digest(experiment)[:20]
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / "metadata.json", experiment)
    summary = {"status": "running", "completed": [], "failed": [], "interrupted": [],
               "planned_jobs": len(jobs), "resolution_request": getattr(backend, "resolution_record", None)}
    atomic_json(root / "summary.json", summary)
    try:
        for job in jobs:
            directory = root / digest(job.public())[:20]
            marker = directory / "result.json"
            if marker.exists():
                result = json.loads(marker.read_text())
                if result.get("status") == "complete":
                    summary["completed"].append(job.public())
                    continue
            started = time.monotonic()
            model = None
            try:
                atomic_json(directory / "status.json", {"status": "running", "job": job.public()})
                task = task_loader(job)
                X_train, y_train, X_test, y_test = task.get_train_test_split(fold=job.fold, repeat=job.repeat)
                from autogluon.core.metrics import get_metric
                model = model_factory(
                    backend=backend, problem_type=task.problem_type,
                    eval_metric=get_metric(task.eval_metric, problem_type=task.problem_type),
                    validation_metadata=task.get_validation_metadata(),
                    classifier_options={"cache_dir": config.cache_dir, "concurrency": config.concurrency,
                                        "instructions": config.instructions.get(job.dataset, ""),
                                        "label_descriptions": config.label_descriptions.get(job.dataset, {})},
                )
                model.fit(X_train, y_train)
                fitted = time.monotonic()
                probabilities = model.predict_proba(X_test)
                predicted = time.monotonic()
                metrics = scorer(task, y_test, probabilities)
                # JSON preserves original label types and column order; row order matches X_test.
                atomic_json(directory / "predictions.json", {
                    "classes": [scalar(c) for c in probabilities.columns],
                    "option_to_label": model.classifier.option_to_label_,
                    "index": [scalar(i) for i in X_test.index],
                    "predictions": [scalar(x) for x in probabilities.idxmax(axis=1)],
                    "probabilities": probabilities.to_numpy().tolist(),
                })
                records = model.classifier.records
                atomic_json(directory / "requests.json", records)
                result = {"status": "complete", "job": job.public(), "metrics": metrics,
                          "fit_seconds": fitted - started, "predict_seconds": predicted - fitted,
                          "total_seconds": time.monotonic() - started,
                          "prediction_requests": sum(not r["cached"] for r in records),
                          "cache_hits": sum(r["cached"] for r in records),
                          "tokens": {key: sum((r.get("usage") or {}).get(key, 0) or 0
                                              for r in records if not r["cached"])
                                     for key in ("input_tokens", "output_tokens")}}
                atomic_json(marker, result)  # Written last; this is the sole completion marker.
                atomic_json(directory / "status.json", {"status": "complete", "job": job.public()})
                summary["completed"].append(job.public())
            except BaseException as exc:
                interrupted = not isinstance(exc, Exception)
                state = "interrupted" if interrupted else "failed"
                # SDK errors may contain request bodies or credentials: persist only structured
                # status/type, never exception text or arbitrary response headers.
                failure = {"status": state, "job": job.public(), "error_type": type(exc).__name__,
                           "http_status": getattr(exc, "status", None),
                           "seconds": time.monotonic() - started}
                atomic_json(directory / "status.json", failure)
                if model is not None and hasattr(model, "classifier"):
                    atomic_json(directory / "requests.json", model.classifier.records)
                summary[state].append(failure)
                if interrupted:
                    raise
            finally:
                if model is not None:
                    model.cleanup()
                atomic_json(root / "summary.json", summary)
        summary["status"] = "failed" if summary["failed"] else "complete"
    except BaseException:
        summary["status"] = "interrupted"
        raise
    finally:
        atomic_json(root / "summary.json", summary)
    return root, summary
