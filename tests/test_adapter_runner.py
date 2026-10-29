"""Offline fixtures simulate the framework boundary; installed-framework tests are separate."""
import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import pandas as pd

from jev_tabular.config import Config, Selection
from jev_tabular.runner import run
from jev_tabular.tasks import discover
from test_classifier import FakeBackend
from test_config_tasks import fixture_collection


class RawSystemFixture:
    """Minimal parent contract; deliberately checks raw-label preprocessing flags."""
    def __init__(self, *, problem_type, eval_metric, validation_metadata, **kwargs):
        self.problem_type = problem_type
        self.eval_metric = eval_metric
        self.validation_metadata = validation_metadata

    def fit(self, X, y):
        assert self.preprocess_label is False
        assert self.preprocess_data is False
        return self._fit_system(X, y, target_name=self.validation_metadata.target_name,
                                problem_type=self.problem_type)

    def predict_proba(self, X):
        return self._predict_proba(X)

    def cleanup(self):
        pass


def fixture_task(problem="binary"):
    X = pd.DataFrame({"signal": [1, 2, 3]}, index=[9, 4, 7])
    labels = ["positive", "negative", "neutral"] if problem == "multiclass" else ["positive", "negative", "positive"]
    y = pd.Series(labels, index=X.index, name="meaningful_target")
    return NS(problem_type=problem, eval_metric="log_loss",
              get_train_test_split=lambda **kwargs: (X, y, X.iloc[:2], y.iloc[:2]),
              get_validation_metadata=lambda: NS(target_name=y.name))


class AdapterRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        exec_module = ModuleType("tabarena.benchmark.exec_models")
        exec_module.ExternalSystemModel = RawSystemFixture
        metrics = ModuleType("autogluon.core.metrics")
        metrics.get_metric = lambda *args, **kwargs: "official_metric_fixture"
        self.modules = patch.dict(sys.modules, {"tabarena.benchmark.exec_models": exec_module,
                                               "autogluon.core.metrics": metrics})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        sys.modules.pop("jev_tabular.adapter", None)
        self.adapter = importlib.import_module("jev_tabular.adapter").JevSystemModel
        self.addCleanup(lambda: sys.modules.pop("jev_tabular.adapter", None))
        self.config = Config(cache_dir=self.tmp.name + "/cache", output_dir=self.tmp.name + "/outputs")

    def model(self, problem="binary", backend=None):
        return self.adapter(backend=backend or FakeBackend(), problem_type=problem,
                            eval_metric="log_loss", validation_metadata=NS(target_name="meaningful_target"),
                            classifier_options={"cache_dir": self.config.cache_dir, "concurrency": 1})

    def test_binary_and_multiclass_preserve_labels_and_index(self):
        for problem in ("binary", "multiclass"):
            task = fixture_task(problem)
            X, y, test, _ = task.get_train_test_split()
            model = self.model(problem)
            model.fit(X, y)
            p = model.predict_proba(test)
            self.assertEqual(list(p.columns), list(pd.unique(y)))
            self.assertEqual(list(p.index), list(test.index))
            self.assertEqual(p.shape[1], 3 if problem == "multiclass" else 2)
            criteria = model.backend.calls[0]["question"]["criteria"]
            self.assertEqual(criteria["class_0"]["label"], "positive")
            self.assertEqual(model.backend.calls[0]["state"]["target_name"], "meaningful_target")

    def test_resume_skips_completed_jobs_and_no_substitute_on_failure(self):
        jobs = discover(Selection(), fixture_collection())
        def loader(job):
            if job.dataset == "b":
                raise ValueError("a task failed")
            return fixture_task()
        kwargs = dict(task_loader=loader, model_factory=self.adapter,
                      scorer=lambda *args: {"metric": "log_loss", "score": 0.5})
        backend = FakeBackend()
        root, result = run(self.config, jobs, backend, **kwargs)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(len(result["completed"]), 2)
        self.assertEqual(len(result["failed"]), 2)
        self.assertEqual(len(list(root.glob("*/result.json"))), 2)
        calls = len(backend.calls)
        resumed_root, resumed = run(self.config, jobs, backend, **kwargs)
        self.assertEqual(root, resumed_root)
        self.assertEqual(len(backend.calls), calls)
        self.assertEqual(len(resumed["completed"]), 2)
        self.assertEqual(len(resumed["failed"]), 2)
        self.assertTrue(list(root.glob("*/predictions.json")))
        self.assertNotIn("a task failed", (root / "summary.json").read_text())

    def test_interruption_persists_status_and_successful_rows(self):
        jobs = discover(Selection(max_datasets=1, splits=["r0f0"]), fixture_collection())
        backend = FakeBackend()
        backend.fail_after = 1
        # Use concurrency one to deterministically interrupt after the first cached row.
        self.config.concurrency = 1
        kwargs = dict(task_loader=lambda _: fixture_task(), model_factory=self.adapter,
                      scorer=lambda *args: {"score": 0.5})
        with self.assertRaises(KeyboardInterrupt):
            run(self.config, jobs, backend, **kwargs)
        summaries = list(Path(self.config.output_dir).glob("*/summary.json"))
        self.assertEqual(json.loads(summaries[0].read_text())["status"], "interrupted")
        self.assertEqual(list(Path(self.config.output_dir).glob("*/*/result.json")), [])
        backend.fail_after = None
        _, summary = run(self.config, jobs, backend, **kwargs)
        self.assertEqual(summary["status"], "complete")
        self.assertEqual(len(backend.calls), 3)  # first success, interrupt, remaining row
