"""Run official held-out splits with per-job atomic completion and row-level recovery."""
import json
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .backends import decision_policy, processing_signature, regression_policy
from .data import ROW_SAMPLING, sample_test_rows
from .errors import blocks_run, error_details
from .evaluation import evaluate, score_predictions
from .runs import (
    RunError,
    check_output_protocol,
    job_directory,
    prepare_resume,
    resume_directories,
    write_results,
)
from .storage import atomic_json
from .tasks import TABARENA_REVISION, load_task


def package_versions():
    result = {}
    for name in ("jev-tabular", "typesafe-sdk", "openai", "tabarena", "bencheval", "pandas", "numpy"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = "unavailable"
    return result


def run(config, jobs, backend, *, task_loader=load_task, model_factory=None, scorer=score_predictions,
        resume=False, resume_paths=(), progress=None):
    if model_factory is None:
        from .backends import create_model
        model_factory = create_model(config)
    root = Path(config.output_dir)
    if not resume and root.exists() and any(root.rglob("metadata.json")):
        raise RunError(f"Output already contains a run: {root}. Use --resume or --output-dir.")
    check_output_protocol(config)
    if config.rules_dir:
        from .rules import preflight
        rules = preflight(config, jobs)
    sources = list(resume_paths)
    if resume and root.exists():
        sources.insert(0, root)
    sources = resume_directories(sources)
    reused = prepare_resume(config, jobs, sources) if sources else {}
    if backend is None:
        if len(reused) != len(jobs) or not reused:
            raise RunError("An inference backend is required for pending jobs")
        identity = dict(next(iter(reused.values()))[2]["model_identity"])
    else:
        identity = dict(backend.identity)
        if any(record[2]["model_identity"]["model"] != identity["model"] for record in reused.values()):
            raise RunError("Resolved model differs from resume results")
    if config.model_type == 'llm' and config.few_shot_examples:
        # The zero in the backend identity is retained for legacy row-cache keys.
        identity.pop('few_shot_examples', None)
    experiment = {"configuration": config.redacted(), "model_identity": identity,
                  "tabarena_revision": TABARENA_REVISION, "packages": package_versions(),
                  "jobs": [j.public() for j in jobs], "protocol": config.experiment_protocol,
                  "processing_signature": processing_signature(config),
                  "decision_policy": decision_policy(config), "regression_policy": regression_policy(config)}
    if config.max_rows is not None:
        experiment['row_sampling'] = ROW_SAMPLING
    root.mkdir(parents=True, exist_ok=True)
    legacy_concurrency = None
    if resume and config.model_type == "hl-agent" and (root / "metadata.json").is_file():
        legacy_concurrency = (
            json.loads((root / "metadata.json").read_text())
            .get("processing_signature", {})
            .get("agent", {})
            .get("hl_candidate_concurrency")
        )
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
                X_test, y_test = sample_test_rows(X_test, y_test, config.max_rows, task.problem_type)
                options = {"cache_dir": config.cache_dir, "concurrency": config.concurrency,
                           "instructions": config.instructions.get(job.dataset, ""),
                           "label_descriptions": config.label_descriptions.get(job.dataset, {})}
                if config.model_type in ('tree-agent', 'hl-agent'):
                    eval_metric = task.eval_metric
                    options = {"agent": config.agent, "job_dir": directory,
                                   "image": experiment["processing_signature"]["image"],
                                   "progress": (lambda state, i=position, j=job: progress(i, len(jobs), j, state))
                                   if progress else None}
                    if config.model_type == 'hl-agent':
                        options.update(resume=resume, signature=[experiment["processing_signature"], identity,
                                                                 config.api.endpoint, TABARENA_REVISION, job.public()],
                                       legacy_concurrency=legacy_concurrency)
                elif config.model_type == 'llm':
                    options.update(**config.few_shot_options,
                                   row_progress_seconds=config.row_progress_seconds,
                                   max_consecutive_row_failures=config.max_consecutive_row_failures,
                                   row_progress=(lambda state, i=position, j=job: progress(i, len(jobs), j, state))
                                   if progress else None)
                    eval_metric = None
                else:
                    from autogluon.core.metrics import get_metric

                    eval_metric = get_metric(task.eval_metric, problem_type=task.problem_type)
                    if config.rules_dir:
                        rule = rules[job.dataset, job.split]
                        options.update(dataset_rules=rule["rules"], rule_placement=config.rule_placement)
                    options.update(batch_size=config.batch_size, max_input_tokens=config.max_input_tokens,
                                   max_question_tokens=config.max_question_tokens)
                model = model_factory(
                    backend=backend, problem_type=task.problem_type, eval_metric=eval_metric,
                    validation_metadata=task.get_validation_metadata(), classifier_options=options,
                )
                stage = "fitting"
                model.fit(X_train, y_train)
                fitted = time.monotonic()
                stage = "predicting"
                prediction = model.predict_result(X_test)
                predicted = time.monotonic()
                stage = "saving"
                atomic_json(directory / "predictions.json", prediction.payload(X_test.index))
                atomic_json(directory / "requests.json", prediction.records)
                atomic_json(directory / "batches.json", prediction.batch_records)
                atomic_json(directory / "row_failures.json", prediction.failures)
                if prediction.failures:
                    unattempted = prediction.statistics.get('unattempted_rows', 0)
                    failure = {"status": "incomplete", "job": job.public(), "stage": "predicting",
                               "successful_rows": len(X_test) - len(prediction.failures) - unattempted,
                               "failed_rows": len(prediction.failures), "total_rows": len(X_test),
                               "seconds": time.monotonic() - started,
                               "message": f"{len(prediction.failures)} rows failed",
                               **prediction.statistics}
                    atomic_json(directory / "status.json", failure)
                    summary["incomplete"].append(failure)
                    if progress:
                        state = prediction.statistics.get('stop_reason', 'incomplete')
                        progress(position, len(jobs), job, state)
                    continue
                stage = "scoring"
                metrics = evaluate(task, y_test, prediction, scorer)
                stage = "saving"
                result = {"status": "complete", "job": job.public(), "metrics": metrics,
                          "evaluated_rows": len(X_test),
                          "fit_seconds": fitted - started, "predict_seconds": predicted - fitted,
                          "total_seconds": time.monotonic() - started, **prediction.statistics}
                if config.rules_dir:
                    result.update({k: v for k, v in rule.items() if k != "rules"})
                if config.few_shot_examples:
                    result.update(model.prediction_processor.example_metadata_)

                atomic_json(marker, result)  # Written last; this is the sole completion marker.
                atomic_json(directory / "status.json", {"status": "complete", "job": job.public()})
                summary["completed"].append(job.public())
                if progress:
                    progress(position, len(jobs), job, "complete")
                completed.append((marker, result))
                write_results(root, completed)
            except BaseException as exc:
                interrupted = not isinstance(exc, Exception)
                state = "interrupted" if interrupted else "failed"
                failure = {"status": state, "job": job.public(), "stage": stage,
                           "seconds": time.monotonic() - started, **error_details(exc)}
                atomic_json(directory / "status.json", failure)
                if model is not None and hasattr(model, "prediction_processor"):
                    atomic_json(directory / "requests.json", model.prediction_processor.records)
                    atomic_json(directory / "batches.json", model.prediction_processor.batch_records)
                    atomic_json(directory / "row_failures.json", getattr(model.prediction_processor, "failures", []))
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
