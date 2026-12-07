"""Offline fixtures simulate the framework boundary; installed-framework tests are separate."""
import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import patch

import pandas as pd
from test_classifier import FakeBackend
from test_config_tasks import fixture_collection

from jev_tabular.config import Config, Selection
from jev_tabular.runner import run
from jev_tabular.tasks import discover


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
        sys.modules.pop("jev_tabular.backends.jev.adapter", None)
        self.adapter = importlib.import_module("jev_tabular.backends.jev.adapter").JevSystemModel
        self.addCleanup(lambda: sys.modules.pop("jev_tabular.backends.jev.adapter", None))
        self.config = Config(cache_dir=self.tmp.name + "/cache", output_dir=self.tmp.name + "/outputs", batch_size=1)

    def model(self, problem="binary", backend=None):
        return self.adapter(backend=backend or FakeBackend(), problem_type=problem,
                            eval_metric="log_loss", validation_metadata=NS(target_name="meaningful_target"),
                            classifier_options={"cache_dir": self.config.cache_dir, "concurrency": 1, "batch_size": 1})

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
        jobs = discover(Selection(problem_types=["binary", "multiclass"]), fixture_collection())
        def loader(job):
            if job.dataset == "b":
                raise ValueError("a task failed")
            return fixture_task()
        kwargs = {"task_loader": loader, "model_factory": self.adapter,
                      "scorer": lambda *args: {"metric": "log_loss", "score": 0.5}}
        backend = FakeBackend()
        root, result = run(self.config, jobs, backend, **kwargs)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(len(result["completed"]), 2)
        self.assertEqual(len(result["failed"]), 2)
        self.assertEqual(len(list(root.glob("jobs/*/*/result.json"))), 2)
        calls = len(backend.calls)
        resumed_root, resumed = run(self.config, jobs, backend, resume=True, **kwargs)
        self.assertEqual(root, resumed_root)
        self.assertEqual(len(backend.calls), calls)
        self.assertEqual(len(resumed["completed"]), 2)
        self.assertEqual(len(resumed["failed"]), 2)
        self.assertTrue(list(root.glob("jobs/*/*/predictions.json")))
        self.assertNotIn("a task failed", (root / "summary.json").read_text())

    def test_interruption_persists_status_and_successful_rows(self):
        jobs = discover(Selection(problem_types=["binary", "multiclass"], max_datasets=1, splits=["r0f0"]), fixture_collection())
        backend = FakeBackend()
        backend.fail_after = 1
        # Use concurrency one to deterministically interrupt after the first cached row.
        self.config.concurrency = 1
        kwargs = {"task_loader": lambda _: fixture_task(), "model_factory": self.adapter,
                      "scorer": lambda *args: {"score": 0.5}}
        with self.assertRaises(KeyboardInterrupt):
            run(self.config, jobs, backend, **kwargs)
        summaries = list(Path(self.config.output_dir).glob("summary.json"))
        self.assertEqual(json.loads(summaries[0].read_text())["status"], "interrupted")
        self.assertEqual(list(Path(self.config.output_dir).glob("jobs/*/*/result.json")), [])
        backend.fail_after = None
        _, summary = run(self.config, jobs, backend, resume=True, **kwargs)
        self.assertEqual(summary["status"], "complete")
        self.assertEqual(len(backend.calls), 3)  # first success, interrupt, remaining row

    def test_native_resume_reuses_previous_run_and_keeps_readable_outputs(self):
        from jev_tabular.runs import RunError
        jobs = discover(Selection(problem_types=["binary", "multiclass"]), fixture_collection())
        backend = FakeBackend()
        kwargs = {"task_loader": lambda _: fixture_task(), "model_factory": self.adapter,
                      "scorer": lambda *args: {"metric": "log_loss", "score": 0.5, "error": 0.5}}
        smoke_root, _ = run(self.config, jobs[:1], backend, **kwargs)
        self.assertTrue((smoke_root / "jobs/a/r0f0/result.json").is_file())
        with self.assertRaises(RunError):
            run(self.config, jobs[:1], backend, **kwargs)
        self.config.output_dir = self.tmp.name + "/full"
        full_root, summary = run(self.config, jobs, backend, resume=True,
                                 resume_paths=[smoke_root], **kwargs)
        self.assertEqual(len(summary["completed"]), 4)
        self.assertEqual(len(summary["reused"]), 1)
        self.assertEqual(len(list(full_root.glob("jobs/*/*/result.json"))), 3)
        self.assertEqual(len((full_root / "results.csv").read_text().splitlines()), 5)
        calls = len(backend.calls)
        _, summary = run(self.config, jobs, backend, resume=True, **kwargs)
        self.assertEqual(len(backend.calls), calls)
        self.assertEqual(len(summary["reused"]), 4)
        self.config.instructions = {"a": "changed semantics"}
        with self.assertRaises(RunError):
            run(self.config, jobs, backend, resume=True, **kwargs)

    def test_legacy_hashed_smoke_is_reused(self):
        from jev_tabular.runs import prepare_resume
        jobs = discover(Selection(problem_types=["binary", "multiclass"], max_datasets=1, splits=["r0f0"]), fixture_collection())
        root, _ = run(self.config, jobs, FakeBackend(), task_loader=lambda _: fixture_task(),
                      model_factory=self.adapter, scorer=lambda *args: {"score": 0.5})
        # The reader also supports the original hash/hash layout.
        old = Path(self.tmp.name) / "legacy" / "old-run-hash"
        old.mkdir(parents=True)
        import shutil
        shutil.copy(root / "metadata.json", old / "metadata.json")
        shutil.copytree(root / "jobs/a/r0f0", old / "old-job-hash")
        records = prepare_resume(self.config, jobs, [old.parent])
        self.assertEqual(len(records), 1)

    def test_resume_prefers_current_results_over_transitive_ancestor(self):
        from jev_tabular.runs import completed_results

        jobs = discover(Selection(problem_types=['binary'], splits=['r0f0']), fixture_collection())
        kwargs = {'task_loader': lambda _: fixture_task(), 'model_factory': self.adapter}
        ancestor, _ = run(self.config, jobs, FakeBackend(), scorer=lambda *args: {'score': 0.25}, **kwargs)
        self.config.output_dir = self.tmp.name + '/newer'
        newer, _ = run(self.config, jobs, FakeBackend(), scorer=lambda *args: {'score': 0.75}, **kwargs)
        marker = newer / 'metadata.json'
        metadata = json.loads(marker.read_text())
        metadata['resume_sources'] = [str(ancestor)]
        marker.write_text(json.dumps(metadata))
        _, result, _ = next(iter(completed_results([newer]).values()))
        self.assertEqual(result['metrics']['score'], 0.75)
        _, summary = run(self.config, jobs, FakeBackend(), resume=True, resume_paths=[ancestor], **kwargs)
        self.assertTrue(summary['reused'][0]['result_path'].startswith(str(newer)))

    def test_cli_resume_dryrun_excludes_completed_job_without_api(self):
        import contextlib
        import copy
        import io

        from jev_tabular.cli import main
        jobs = discover(Selection(problem_types=["binary", "multiclass"]), fixture_collection())
        smoke, _ = run(self.config, jobs[:1], FakeBackend(), task_loader=lambda _: fixture_task(),
                       model_factory=self.adapter, scorer=lambda *args: {"score": 0.5})
        config = copy.deepcopy(self.config)
        config.output_dir = self.tmp.name + "/full"
        with patch("jev_tabular.cli.load_config", return_value=config), \
             patch("jev_tabular.tasks.discover", return_value=jobs), \
             patch("jev_tabular.backends.jev.api.SDKBackend") as sdk, \
             contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["run", "--resume", str(smoke), "--dry-run"]), 0)
            sdk.assert_not_called()
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["completed_jobs_reused"], 1)
        self.assertEqual(plan["pending_jobs"], 3)
        self.assertEqual(plan["model"], "jev-2026-10-01")

    def test_partial_job_preserves_predictions_and_resume_fills_only_missing_row(self):
        class FlakyBackend(FakeBackend):
            broken = True
            def predict(self, request):
                if self.broken and request["state"]["features"]["signal"] == 1:
                    self.calls.append(request)
                    raise TimeoutError("raw SDK body must not be saved")
                result = super().predict(request)
                result["confidence"] = 0.72
                return result
        backend = FlakyBackend()
        jobs = discover(Selection(problem_types=["binary", "multiclass"], max_datasets=1, splits=["r0f0"]), fixture_collection())
        calls = []
        def scorer(*args):
            calls.append(True)
            return {"score": 0.5}
        kwargs = {"task_loader": lambda _: fixture_task(), "model_factory": self.adapter, "scorer": scorer}
        root, summary = run(self.config, jobs, backend, **kwargs)
        directory = root / "jobs/a/r0f0"
        self.assertEqual(summary["status"], "incomplete")
        self.assertEqual(len(summary["failed"]), 0)
        self.assertEqual(summary["incomplete"][0]["successful_rows"], 1)
        self.assertEqual(summary["incomplete"][0]["failed_rows"], 1)
        self.assertEqual(calls, [])
        self.assertFalse((directory / "result.json").exists())
        partial = json.loads((directory / "predictions.json").read_text())
        self.assertEqual(partial["probabilities"], [None, [0.1, 0.9]])
        self.assertEqual(partial["index"], [9, 4])
        self.assertEqual(partial["confidence"], [None, 0.72])
        detail = json.loads((directory / "row_failures.json").read_text())[0]
        self.assertEqual(detail["row_index"], 9)
        self.assertEqual(detail["error_type"], "TimeoutError")
        backend.broken = False
        _, summary = run(self.config, jobs, backend, resume=True, **kwargs)
        self.assertEqual(summary["status"], "complete")
        self.assertEqual(len(backend.calls), 3)
        self.assertEqual(calls, [True])
        self.assertEqual(json.loads((directory / "row_failures.json").read_text()), [])
        final = json.loads((directory / "predictions.json").read_text())
        self.assertEqual(final["confidence"], [0.72, 0.72])
        self.assertEqual(final["api_choice"], ["class_1", "class_1"])

    def test_account_error_stops_following_jobs(self):
        class PaymentError(Exception):
            status = 402
        jobs = discover(Selection(problem_types=["binary", "multiclass"]), fixture_collection())
        backend = FakeBackend(response=PaymentError())
        _, summary = run(self.config, jobs, backend, task_loader=lambda _: fixture_task(),
                         model_factory=self.adapter)
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(len(summary["failed"]), 1)
        self.assertEqual(summary["stop_reason"]["http_status"], 402)
        self.assertLessEqual(len(backend.calls), self.config.concurrency)

    def test_runner_batch_counts_tokens_and_saved_confidence(self):
        from test_batching import BatchBackend
        X = pd.DataFrame({"x": range(103)})
        y = pd.Series([x % 2 for x in range(103)])
        task = NS(problem_type="binary", eval_metric="log_loss",
                  get_train_test_split=lambda **kw: (X, y, X, y),
                  get_validation_metadata=lambda: NS(target_name="meaningful_target"))
        self.config.batch_size = 50
        jobs = discover(Selection(problem_types=["binary", "multiclass"], max_datasets=1, splits=["r0f0"]), fixture_collection())
        root, summary = run(self.config, jobs, BatchBackend(), task_loader=lambda _: task,
                            model_factory=self.adapter,
                            scorer=lambda *args: {"metric": "log_loss", "score": 0.5, "error": 0.5})
        directory = root / "jobs/a/r0f0"
        self.assertEqual(summary["status"], "complete")
        result = json.loads((directory / "result.json").read_text())
        self.assertEqual(result["prediction_requests"], 3)
        self.assertEqual(result["prediction_rows"], 103)
        self.assertEqual(result["tokens"]["input_tokens"], 300)
        self.assertEqual(len(json.loads((directory / "batches.json").read_text())), 3)
        self.assertEqual(json.loads((directory / "predictions.json").read_text())["confidence"], [0.75] * 103)
