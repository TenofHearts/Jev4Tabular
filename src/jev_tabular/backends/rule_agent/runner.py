"""Training-only rule generation, persistence and in-place resume."""

import csv
import io
import json
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ...data import TabularSchema
from ...errors import blocks_run, error_details
from ...regression import JEV_SCORE_ANCHORS, fit_regression
from ...rules import load_rules, read_metadata, rules_digest
from ...runs import RunError, job_directory
from ...storage import atomic_json, atomic_text, canonical
from ...tasks import TABARENA_REVISION, load_task
from .. import processing_signature
from ..tree_agent.adapter import parquet
from ..tree_agent.docker_sandbox import TrainingSandbox, prepare_mount
from .orchestrator import run_agent


def prepare_generation(config, jobs, *, resume=True):
    root = Path(config.output_dir)
    if not resume and root.exists() and any(root.rglob("metadata.json")):
        raise RunError("Output already contains a run. Use --resume or --output-dir.")
    if not (root / "metadata.json").exists():
        if any(root.glob("jobs/*/*/rules.json")):
            raise RunError("Existing rules.json files have no metadata.json. Use a new output directory.")
        return {}
    meta = read_metadata(root)
    old = meta["configuration"]
    if (
        old["api"]["endpoint"] != config.api.endpoint
        or config.api.model
        not in {
            old["api"]["model"],
            meta["model_identity"]["model"],
            meta["model_identity"].get("requested_model"),
        }
        or meta["processing_signature"] != processing_signature(config)
    ):
        raise RunError("Rule generation settings differ from resume metadata")
    reused = {}
    for job in jobs:
        directory = job_directory(root, job)
        # One dataset can have completed splits outside the current selection.
        before = old.get("label_descriptions", {}).get(job.dataset, {})
        after = config.label_descriptions.get(job.dataset, {})
        if canonical(before) != canonical(after) and any(directory.parent.glob("*/rules.json")):
            raise RunError(f"Resume label_descriptions differ for {job.dataset}")
        if (directory / "rules.json").exists():
            record = load_rules(root, job, meta)
            for name in ("agent_trace.json", "requests.json", "container_audit.json"):
                if not (directory / name).is_file():
                    raise RunError(f"Missing rule artifact: {directory / name}")
            reused[str(job.task_id), job.dataset, job.split] = (
                directory / "rules.json",
                record,
                meta,
            )
    return reused


def training_data(task, job, config):
    train, _ = task.get_split_indices(fold=job.fold, repeat=job.repeat)
    X, y = task.get_train_test_split(
        fold=job.fold, repeat=job.repeat, train_indices=train, test_indices=np.empty(0, dtype=int)
    )[:2]
    y = pd.Series(y)
    schema = TabularSchema()
    schema.target_name = task.get_validation_metadata().get_target_name()
    meta = {
        "problem_type": job.problem_type,
        "target_name": schema.target_name,
        "feature_names": list(X.columns),
        "cv_metric": job.metric,
        "seed": config.agent.seed,
        "max_tool_output_chars": config.agent.max_tool_output_chars,
        "max_rule_chars": config.agent.max_rule_chars,
        "classes": [],
    }
    if job.problem_type == "regression":
        fit_regression(schema, X, y)
        limits = [schema.minimum_, schema.maximum_]
        meta.update(
            training_target_range=limits,
            score_anchors=np.linspace(*limits, JEV_SCORE_ANCHORS).tolist(),
        )
    else:
        options = schema.fit(X, y).option_to_label_
        meta.update(
            classes=list(options.values()),
            label_descriptions=config.label_descriptions.get(job.dataset, {}),
        )
    return X, y, meta


def generate_job(config, job, task, directory, backend, image, progress):
    deadline = time.monotonic() + config.agent.max_wall_seconds
    trace, audit = [], []
    try:
        X, y, meta = training_data(task, job, config)
        with TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            data.mkdir(mode=0o755)
            parquet(X, data / "X_train.parquet")
            parquet(y.to_frame(meta["target_name"]), data / "y_train.parquet")
            (data / "task_meta.json").write_text(json.dumps(meta))
            prepare_mount(data)
            with TrainingSandbox(config.agent, image, {"/data": data}, audit) as box:
                box.deadline = deadline
                submission = run_agent(backend, box, meta, trace, deadline, progress)
    finally:
        requests = [entry["request"] for entry in trace if "request" in entry]
        atomic_json(directory / "agent_trace.json", trace)
        atomic_json(directory / "container_audit.json", audit)
        atomic_json(directory / "requests.json", requests)
    tokens = Counter()
    for request in requests:
        tokens.update(request.get("usage") or {})
    rules = submission["rules"]
    return dict(
        status="complete",
        job=job.public(),
        **submission,
        rules_chars=len(rules),
        rules_digest=rules_digest(rules),
        tokens=dict(tokens),
        agent_turns=len(trace),
        agent_tools=sum(len(entry["tools"]) for entry in trace),
    )


def write_summary(root, records):
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(
        [
            "dataset",
            "split",
            "problem_type",
            "rules_chars",
            "agent_turns",
            "tokens",
            "total_seconds",
            "rules_path",
        ]
    )
    for path, record in records:
        job = record["job"]
        writer.writerow(
            [
                job["dataset"],
                job["split"],
                job["problem_type"],
                record["rules_chars"],
                record["agent_turns"],
                canonical(record["tokens"]),
                record["total_seconds"],
                path,
            ]
        )
    atomic_text(root / "rules_summary.csv", stream.getvalue())


def generate_rules(config, jobs, backend, *, task_loader=load_task, resume=False, progress=None):
    if config.model_type != "rule-agent":
        raise RunError("generate-rules requires model_type: rule-agent")
    root = Path(config.output_dir)
    reused = prepare_generation(config, jobs, resume=resume)
    previous = read_metadata(root) if (root / "metadata.json").exists() else None
    if backend is None and (not reused or len(reused) != len(jobs)):
        raise RunError("A proposer backend is required for pending jobs")
    identity = dict(backend.identity if backend is not None else previous["model_identity"])
    configuration = config.redacted()
    if previous:
        # An explicit snapshot and its original alias share the same resolved identity.
        original = previous["model_identity"]
        if "requested_model" in original:
            identity["requested_model"] = original["requested_model"]
        if original != identity:
            raise RunError("Resolved proposer differs from resume metadata")
        # A subset resume must not rewrite provenance for unselected datasets.
        selected = {j.dataset for j in jobs}
        descriptions = previous["configuration"].get("label_descriptions", {})
        configuration["label_descriptions"] = {
            **{k: v for k, v in descriptions.items() if k not in selected},
            **{k: v for k, v in config.label_descriptions.items() if k in selected},
        }
    signature = processing_signature(config)
    atomic_json(
        root / "metadata.json",
        {
            "configuration": configuration,
            "model_identity": identity,
            "tabarena_revision": TABARENA_REVISION,
            "protocol": config.experiment_protocol,
            "processing_signature": signature,
            "docker_image_id": signature["image"],
            "jobs": [j.public() for j in jobs],
        },
    )
    summary = {
        "status": "running",
        "completed": [],
        "reused": [],
        "failed": [],
        "interrupted": [],
        "incomplete": [],
        "planned_jobs": len(jobs),
        "resolution_request": getattr(backend, "resolution_record", None),
    }
    records = []
    atomic_json(root / "summary.json", summary)
    write_summary(root, records)
    try:
        for i, job in enumerate(jobs, 1):
            directory = job_directory(root, job)
            key = str(job.task_id), job.dataset, job.split
            marker = directory / "rules.json"
            if progress:
                progress(i, len(jobs), job, "reused" if key in reused else "running")
            if key in reused:
                record = reused[key][1]
                summary["reused"].append(job.public())
            else:
                started = time.monotonic()
                status = directory / "status.json"
                atomic_json(status, {"status": "running", "job": job.public()})
                try:
                    report = (
                        (lambda state, i=i, j=job: progress(i, len(jobs), j, state))
                        if progress
                        else None
                    )
                    record = generate_job(
                        config,
                        job,
                        task_loader(job),
                        directory,
                        backend,
                        signature["image"],
                        report,
                    )
                    record["total_seconds"] = time.monotonic() - started
                    atomic_json(marker, record)
                except BaseException as exc:
                    state = "failed" if isinstance(exc, Exception) else "interrupted"
                    failure = dict(
                        status=state,
                        job=job.public(),
                        seconds=time.monotonic() - started,
                        **error_details(exc),
                    )
                    summary[state].append(failure)
                    atomic_json(status, failure)
                    atomic_json(root / "summary.json", summary)
                    if progress:
                        progress(i, len(jobs), job, f"{state}: {failure['message']}")
                    if state == "interrupted":
                        raise
                    if blocks_run(exc):
                        summary["stop_reason"] = failure
                        break
                    continue
                atomic_json(status, {"status": "complete", "job": job.public()})
                if progress:
                    progress(i, len(jobs), job, "complete")
            records.append((marker, record))
            summary["completed"].append(job.public())
            write_summary(root, records)
            atomic_json(root / "summary.json", summary)
        summary["status"] = "failed" if summary["failed"] else "complete"
    except BaseException:
        summary["status"] = "interrupted"
        raise
    finally:
        atomic_json(root / "summary.json", summary)
    return root, summary
