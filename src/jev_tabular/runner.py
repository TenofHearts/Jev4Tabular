"""Run official held-out splits with per-job atomic completion and row-level recovery."""
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

from .classifier import scalar
from .errors import RowPredictionError, blocks_run, error_details
from .runs import RunError, job_directory, prepare_resume, resume_directories, write_results
from .storage import atomic_json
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
    ordered = probabilities.reindex(columns=cleaner.ordered_class_labels)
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


def run(config, jobs, backend, *, task_loader=load_task, model_factory=None, scorer=score_predictions,
        resume=False, resume_paths=(), progress=None):
    if model_factory is None:
        from .adapter import JevSystemModel
        model_factory = JevSystemModel
    root = Path(config.output_dir)
    if not resume and root.exists() and any(root.rglob("metadata.json")):
        raise RunError(f"Output already contains a run: {root}. Use --resume or --output-dir.")
    sources = list(resume_paths)
    if resume and root.exists():
        sources.append(root)
    sources = resume_directories(sources)
    reused = prepare_resume(config, jobs, sources) if sources else {}
    if reused and any(record[2]["model_identity"]["model"] != backend.identity["model"]
                      for record in reused.values()):
        raise RunError("Resolved model differs from resume results")
    identity = dict(backend.identity)
    experiment = {"configuration": config.redacted(), "model_identity": identity,
                  "tabarena_revision": TABARENA_REVISION, "packages": package_versions(),
                  "jobs": [j.public() for j in jobs], "protocol": "zero-shot-v1",
                  "decision_policy": {"prediction": "probability_argmax",
                                      "request_layout": "question_features_v1" if config.batch_size > 1 else "state_features_v1",
                                      "confidence": "api_choice_confidence",
                                      "rounding": "normalize_two_decimal_roundoff_capped_at_0.05"}}
    root.mkdir(parents=True, exist_ok=True)
    experiment["resume_sources"] = [str(p.resolve()) for p in sources if p.resolve() != root.resolve()]
    atomic_json(root / "metadata.json", experiment)
    summary = {"status": "running", "completed": [], "failed": [], "interrupted": [],
               "planned_jobs": len(jobs), "reused": [], "incomplete": [], "resolution_request": getattr(backend, "resolution_record", None)}
    atomic_json(root / "summary.json", summary)
    completed = []
    write_results(root, completed)
    try:
        for position, job in enumerate(jobs, 1):
            directory = job_directory(root, job)
            marker = directory / "result.json"
            key = (str(job.task_id), job.dataset, job.split)
            if key in reused:
                source, result, _ = reused[key]
                if progress:
                    progress(position, len(jobs), job, "reused")
                summary["completed"].append(job.public())
                summary["reused"].append({"job": job.public(), "result_path": str(source)})
                completed.append((source, result))
                write_results(root, completed)
                atomic_json(root / "summary.json", summary)
                continue
            if progress:
                progress(position, len(jobs), job, "running")
            started = time.monotonic()
            model = None
            stage = "loading"
            try:
                atomic_json(directory / "status.json", {"status": "running", "job": job.public()})
                task = task_loader(job)
                X_train, y_train, X_test, y_test = task.get_train_test_split(fold=job.fold, repeat=job.repeat)
                from autogluon.core.metrics import get_metric
                model = model_factory(
                    backend=backend, problem_type=task.problem_type,
                    eval_metric=get_metric(task.eval_metric, problem_type=task.problem_type),
                    validation_metadata=task.get_validation_metadata(),
                    classifier_options={"cache_dir": config.cache_dir, "concurrency": config.concurrency, "batch_size": config.batch_size,
                                        "max_input_tokens": config.max_input_tokens,
                                        "max_question_tokens": config.max_question_tokens,
                                        "instructions": config.instructions.get(job.dataset, ""),
                                        "label_descriptions": config.label_descriptions.get(job.dataset, {})},
                )
                stage = "fitting"
                model.fit(X_train, y_train)
                fitted = time.monotonic()
                stage = "predicting"
                probabilities = model.predict_proba(X_test)
                predicted = time.monotonic()
                stage = "scoring"
                metrics = scorer(task, y_test, probabilities)
                stage = "saving"
                # JSON preserves original label types and column order; row order matches X_test.
                atomic_json(directory / "predictions.json", {
                    "status": "complete", "classes": [scalar(c) for c in probabilities.columns],
                    "option_to_label": model.classifier.option_to_label_,
                    "index": [scalar(i) for i in X_test.index],
                    "predictions": [scalar(x) for x in probabilities.idxmax(axis=1)],
                    "probabilities": probabilities.to_numpy().tolist(),
                    **model.classifier.decision_details(len(X_test)),
                })
                records = model.classifier.records
                atomic_json(directory / "requests.json", records)
                atomic_json(directory / "batches.json", model.classifier.batch_records)
                atomic_json(directory / "row_failures.json", [])
                result = {"status": "complete", "job": job.public(), "metrics": metrics,
                          "fit_seconds": fitted - started, "predict_seconds": predicted - fitted,
                          "total_seconds": time.monotonic() - started,
                          **model.classifier.request_statistics()}

                atomic_json(marker, result)  # Written last; this is the sole completion marker.
                atomic_json(directory / "status.json", {"status": "complete", "job": job.public()})
                summary["completed"].append(job.public())
                if progress:
                    progress(position, len(jobs), job, "complete")
                completed.append((marker, result))
                write_results(root, completed)
            except RowPredictionError as exc:
                # Preserve every successful prediction, but never score missing rows.
                valid = np.isfinite(exc.probabilities).all(axis=1)
                labels = model.classifier.classes_
                atomic_json(directory / "predictions.json", {
                    "status": "incomplete", "classes": [scalar(c) for c in labels],
                    **model.classifier.decision_details(len(X_test)),
                    "option_to_label": model.classifier.option_to_label_,
                    "index": [scalar(i) for i in X_test.index],
                    "predictions": [scalar(labels[row.argmax()]) if ok else None
                                    for row, ok in zip(exc.probabilities, valid)],
                    "probabilities": [row.tolist() if ok else None
                                      for row, ok in zip(exc.probabilities, valid)],
                })
                atomic_json(directory / "row_failures.json", exc.failures)
                atomic_json(directory / "requests.json", model.classifier.records)
                atomic_json(directory / "batches.json", model.classifier.batch_records)
                failure = {"status": "incomplete", "job": job.public(), "stage": stage,
                           "successful_rows": int(valid.sum()), "failed_rows": len(exc.failures),
                           "total_rows": len(X_test), "seconds": time.monotonic() - started,
                           **model.classifier.request_statistics(), **error_details(exc)}
                atomic_json(directory / "status.json", failure)
                summary["incomplete"].append(failure)
                if progress:
                    progress(position, len(jobs), job, f"incomplete: {failure['message']}")
            except BaseException as exc:
                interrupted = not isinstance(exc, Exception)
                state = "interrupted" if interrupted else "failed"
                failure = {"status": state, "job": job.public(), "stage": stage,
                           "seconds": time.monotonic() - started, **error_details(exc)}
                atomic_json(directory / "status.json", failure)
                if model is not None and hasattr(model, "classifier"):
                    atomic_json(directory / "requests.json", model.classifier.records)
                    atomic_json(directory / "batches.json", model.classifier.batch_records)
                    atomic_json(directory / "row_failures.json", getattr(model.classifier, "failures", []))
                summary[state].append(failure)
                if progress:
                    progress(position, len(jobs), job, f"{state} at {stage}: {failure['message']}")
                if interrupted:
                    raise
                if blocks_run(exc):
                    summary["stop_reason"] = failure
                    break
            finally:
                if model is not None:
                    model.cleanup()
                atomic_json(root / "summary.json", summary)
        summary["status"] = ("failed" if summary["failed"] else
                             "incomplete" if summary["incomplete"] else "complete")
    except BaseException:
        summary["status"] = "interrupted"
        raise
    finally:
        atomic_json(root / "summary.json", summary)
    return root, summary
