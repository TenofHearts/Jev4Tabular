"""Real-library offline checks, enabled when optional dependencies are installed."""
import importlib.util
import json
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import pandas as pd
from test_classifier import FakeBackend


def installed(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


@unittest.skipUnless(installed("typesafe_sdk") and installed("httpx2"), "Install typesafe-sdk to test SDK transport")
class InstalledSDKTests(unittest.TestCase):
    def invoke(self, statuses):
        import httpx2
        from typesafe_sdk import RetryPolicy, TypeSafeClient

        from jev_tabular.backends.jev.api import SDKBackend
        from jev_tabular.config import APIConfig
        self.calls = []
        def handler(request):
            self.calls.append(json.loads(request.content))
            status = statuses[min(len(self.calls) - 1, len(statuses) - 1)]
            if status != 200:
                return httpx2.Response(status, json={"detail": "mock failure"})
            return httpx2.Response(200, headers={"x-typesafe-request-id": "offline-test"}, json={
                "model": "jev-2026-10-01", "usage": {"input_tokens": 2, "output_tokens": 1},
                "answers": {"target": {"type": "choice", "choice": "class_1", "confidence": 0.9,
                                       "probabilities": {"class_0": 0.1, "class_1": 0.9}}},
            })
        client = TypeSafeClient(api_key="offline-test-key", transport=httpx2.MockTransport(handler),
                               retry=RetryPolicy(max_retries=2, backoff_max=0), compression=False)
        with patch("typesafe_sdk.TypeSafeClient", return_value=client):
            backend = SDKBackend(APIConfig())
        self.addCleanup(backend.close)
        return backend.predict({"state": {"features": {"x": 4}}, "question": {
            "instructions": "Predict", "criteria": {"class_0": "negative", "class_1": "positive"}}})

    def test_real_sdk_transient_retry(self):
        result = self.invoke([503, 429, 200])
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(result["probabilities"]["class_1"], 0.9)
        self.assertEqual(list(self.calls[0]["questions"]), ["target"])

    def test_real_sdk_authentication_not_retried(self):
        from typesafe_sdk import TypeSafeAPIError
        with self.assertRaises(TypeSafeAPIError):
            self.invoke([401])
        self.assertEqual(len(self.calls), 1)

    def test_real_sdk_batched_questions_preserve_confidence(self):
        import httpx2
        from typesafe_sdk import TypeSafeClient

        from jev_tabular.backends.jev.api import SDKBackend
        from jev_tabular.config import APIConfig
        sent = []
        def handler(request):
            data = json.loads(request.content)
            sent.append(data)
            return httpx2.Response(200, headers={"x-typesafe-request-id": "batch-test"}, json={
                "model": "jev-1.14.0", "usage": {"input_tokens": 10, "output_tokens": 2},
                "answers": {name: {"type": "choice", "choice": "class_1", "confidence": 0.81,
                                   "probabilities": {"class_0": 0.1, "class_1": 0.9}}
                            for name in data["questions"]}})
        client = TypeSafeClient(api_key="offline-key", transport=httpx2.MockTransport(handler), compression=False)
        with patch("typesafe_sdk.TypeSafeClient", return_value=client):
            backend = SDKBackend(APIConfig())
        self.addCleanup(backend.close)
        requests = [{"state": {"target_name": "outcome", "features": {"x": i}},
                     "question": {"instructions": "Predict outcome", "criteria": {"class_0": "no", "class_1": "yes"}}}
                    for i in range(50)]
        response = backend.predict_batch(requests)
        self.assertEqual(len(sent), 1)
        self.assertEqual(len(sent[0]["questions"]), 50)
        self.assertEqual(sent[0]["state"], {"target_name": "outcome"})
        self.assertEqual(sent[0]["questions"]["row_49"]["instructions"]["features"], {"x": 49})
        self.assertEqual([a["confidence"] for a in response["answers"]], [0.81] * 50)


@unittest.skipUnless(installed("tabarena") and installed("autogluon"), "Install tabarena extra to test real framework")
class InstalledTabArenaTests(unittest.TestCase):
    def test_real_external_system_and_official_metrics(self):
        from autogluon.core.metrics import get_metric
        from tabarena.benchmark.task.metadata import ValidationMetadata

        from jev_tabular.backends.jev.adapter import JevSystemModel
        from jev_tabular.runner import score_predictions
        with tempfile.TemporaryDirectory() as directory:
            for problem, labels, metric in [
                ("binary", ["yes", "no", "yes", "no", "yes", "no"], "roc_auc"),
                ("multiclass", ["C", "A", "B", "C", "A", "B"], "log_loss"),
            ]:
                X = pd.DataFrame({"real_feature_name": range(6)}, index=[4, 8, 1, 7, 2, 5])
                y = pd.Series(labels, index=X.index)
                model = JevSystemModel(
                    backend=FakeBackend(), problem_type=problem, eval_metric=get_metric(metric, problem_type=problem),
                    validation_metadata=ValidationMetadata(target_name="original_target"),
                    classifier_options={"cache_dir": directory, "concurrency": 1, "batch_size": 1},
                )
                model.fit(X, y)
                probabilities = model.predict_proba(X)
                self.assertEqual(set(probabilities.columns), set(labels))
                self.assertEqual(list(probabilities.index), list(X.index))
                self.assertEqual(model.backend.calls[0]["question"]["criteria"]["class_0"]["label"], labels[0])
                result = score_predictions(NS(eval_metric=metric, problem_type=problem), y, probabilities)
                self.assertEqual(result["metric"], metric)
                self.assertGreaterEqual(result["error"], 0)
                model.cleanup()

    def test_boolean_labels_keep_both_probability_columns(self):
        import numpy as np

        from jev_tabular.runner import score_predictions
        task = NS(problem_type="binary", eval_metric="roc_auc")
        for order in ([False, True], [True, False]):
            with self.subTest(order=order):
                p = pd.DataFrame({False: [0.8, 0.1], True: [0.2, 0.9]}).reindex(columns=order)
                result = score_predictions(task, pd.Series([False, True]), p)
                self.assertAlmostEqual(result["score"], 1)
                self.assertAlmostEqual(result["error"], 0)
                p.columns = pd.Index(np.array(order, dtype=np.bool_))
                self.assertAlmostEqual(score_predictions(task, pd.Series([False, True]), p)["score"], 1)

    def test_official_metadata_is_discovered_without_downloads(self):
        from jev_tabular.config import Selection
        from jev_tabular.tasks import discover
        jobs = discover(Selection())
        self.assertTrue(jobs)
        self.assertEqual({j.problem_type for j in jobs}, {"binary", "multiclass", "regression"})
