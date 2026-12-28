"""A model instance owns exactly one dataset split and two disposable containers."""

import json
import shutil
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ...agent_runtime.submission import validate
from ...data import scalar
from ...prediction import PredictionResult
from ...storage import atomic_json
from .docker_sandbox import EvalSandbox, TrainingSandbox, extract_bundle, prepare_mount
from .orchestrator import run_agent


def parquet(frame, path):
    frame = frame.reset_index(drop=True)
    # Sliced pandas categoricals retain unused levels from the full dataset.
    for col in frame.select_dtypes(include="category"):
        frame[col] = frame[col].cat.remove_unused_categories()
    frame.attrs = {}
    frame.columns.name = None
    frame.to_parquet(path, index=False)


class TreeAgentSystemModel:
    def __init__(self, *, backend, problem_type, eval_metric, classifier_options, **kwargs):
        self.backend = backend
        self.problem = problem_type
        self.metric = eval_metric
        self.config = classifier_options["agent"]
        self.image = classifier_options["image"]
        self.job = classifier_options["job_dir"]
        self.progress = classifier_options["progress"]
        self.trace = []
        self.audit = []

    runtime_module = "jev_tree_tools.cli"

    def persist(self):
        atomic_json(self.job / "agent_trace.json", self.trace)
        atomic_json(self.job / "container_audit.json", self.audit)
        atomic_json(
            self.job / "requests.json",
            [item["request"] for item in self.trace if "request" in item],
        )

    def fit(self, X, y):
        cfg = self.config
        deadline = time.monotonic() + cfg.max_wall_seconds
        y = pd.Series(y)
        self.classes = [] if self.problem == "regression" else sorted(map(scalar, y.unique()))
        meta = {
            "problem_type": self.problem,
            "target_name": str(y.name or "target"),
            "classes": self.classes,
            "feature_names": list(X.columns),
            "cv_metric": self.metric,
            "seed": cfg.seed,
            "cv_folds": cfg.cv_folds,
            "max_bundle_mb": cfg.max_bundle_mb,
            "max_tool_output_chars": cfg.max_tool_output_chars,
        }
        self.persist()
        try:
            with TemporaryDirectory() as tmp:
                data = Path(tmp) / "data"
                data.mkdir(mode=0o755)
                parquet(X, data / "X_train.parquet")
                parquet(y.to_frame(meta["target_name"]), data / "y_train.parquet")
                path = data / "task_meta.json"
                path.write_text(json.dumps(meta))
                prepare_mount(data)
                self.train(data, meta, deadline)
            return self
        finally:
            self.persist()

    def train(self, data, meta, deadline):
        with TrainingSandbox(self.config, self.image, {"/data": data}, self.audit) as box:
            box.deadline = deadline
            bundle = run_agent(self.backend, box, meta, self.trace, deadline, self.progress)
        source = data.parent / "bundle"
        extract_bundle(bundle, source, meta)
        dest = self.job / "submission"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(source, dest)

    def predict_result(self, X):
        n = len(X)
        shape = (n, len(self.classes)) if self.classes else (n,)
        with TemporaryDirectory() as tmp:
            data = Path(tmp) / "test_data"
            data.mkdir()
            parquet(X, data / "X_test.parquet")
            bundle = Path(tmp) / "submission"
            shutil.copytree(self.job / "submission", bundle)
            prepare_mount(data)
            prepare_mount(bundle)
            mounts = {"/test_data": data, "/submission": bundle}
            with EvalSandbox(self.config, self.image, mounts, self.audit, self.runtime_module) as box:
                data = box.predict(self.config.eval_timeout_seconds, 8 * int(np.prod(shape)))
        self.persist()
        values = validate(np.frombuffer(data, dtype="<f8").reshape(shape), n, self.classes)
        records = [item["request"] for item in self.trace if "request" in item]
        tokens = Counter()
        for record in records:
            tokens.update(record["usage"])
        stats = {
            "prediction_requests": len(records),
            "cache_hits": 0,
            "tokens": dict(tokens),
            "agent_turns": len(records),
            "agent_tools": sum(len(t["tools"]) for t in self.trace),
        }
        details = {}
        options = {str(i): c for i, c in enumerate(self.classes)}
        probabilities = None
        if self.classes:
            probabilities = pd.DataFrame(values, index=X.index, columns=self.classes)
            ranking = np.argsort(-values, axis=1, kind="stable")
            details["ranked_classes"] = ranking.astype(str).tolist()
            predictions = [self.classes[i] for i in ranking[:, 0]]
        else:
            predictions = values.tolist()
        return PredictionResult(
            self.classes,
            options,
            predictions,
            probabilities,
            records=records,
            statistics=stats,
            details=details,
        )

    def cleanup(self):
        self.persist()
