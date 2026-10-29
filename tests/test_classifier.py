import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd

from jev_tabular.classifier import JevClassifier


class FakeBackend:
    def __init__(self, model="jev-2026-10-01", response=None):
        self.identity = {"endpoint": "https://example.test", "model": model}
        self.calls = []
        self.response = response
        self.fail_after = None

    def predict(self, request):
        self.calls.append(copy.deepcopy(request))
        if self.fail_after is not None and len(self.calls) > self.fail_after:
            raise KeyboardInterrupt()
        if isinstance(self.response, BaseException):
            raise self.response
        if self.response is not None:
            return self.response
        keys = list(request["question"]["criteria"])
        p = [0.1 / (len(keys) - 1)] * (len(keys) - 1) + [0.9]
        return {"model": self.identity["model"], "choice": keys[-1],
                "probabilities": dict(zip(reversed(keys), reversed(p))),
                "usage": {"input_tokens": 10, "output_tokens": 2}, "request_id": "test"}

    def close(self):
        pass


class ClassifierTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.X = pd.DataFrame({"age": [20, 30], "city": ["Paris", "London"]})

    def classifier(self, backend=None, **kwargs):
        return JevClassifier(backend or FakeBackend(), cache_dir=self.tmp.name,
                             concurrency=1, target_name="outcome", **kwargs)

    def test_binary_order_and_roundtrip(self):
        c = self.classifier().fit(self.X, ["yes", "no"])
        np.testing.assert_allclose(c.predict_proba(self.X), [[0.1, 0.9]] * 2)
        self.assertEqual(c.predict(self.X).tolist(), ["no", "no"])
        self.assertEqual(len(c.backend.calls), 2)
        for key, label in c.option_to_label_.items():
            self.assertEqual(c.label_to_option_[label], key)

    def test_multiclass_declared_order_and_mixed_label_types(self):
        c = self.classifier().fit(self.X, [1, "1"], classes=["1", 1, "third"])
        np.testing.assert_allclose(c.predict_proba(self.X)[0], [0.05, 0.05, 0.9])
        self.assertEqual(c.predict(self.X).tolist(), ["third", "third"])
        self.assertNotEqual(c.label_to_option_[1], c.label_to_option_["1"])

    def test_no_training_examples_schema_semantics_missing_and_target_exclusion(self):
        backend = FakeBackend()
        X = pd.DataFrame({"integer": pd.Series([5, 6], dtype="Int64"), "real": [1.2, np.nan],
                          "category": [None, "opaque"], "timestamp": [pd.NaT, pd.Timestamp("2026-01-01")]})
        c = self.classifier(backend, instructions="Use the clinical meaning.",
                            label_descriptions={0: "healthy", 1: "disease"}).fit(X, [0, 1])
        self.assertEqual(backend.calls, [])
        c.predict_proba(X)
        state = backend.calls[0]["state"]
        self.assertEqual(set(state), {"features", "target_name"})
        self.assertIsNone(state["features"]["timestamp"])
        self.assertIsNone(state["features"]["category"])
        self.assertIs(type(state["features"]["integer"]), int)
        self.assertIsNone(backend.calls[1]["state"]["features"]["real"])
        self.assertEqual(backend.calls[0]["question"]["criteria"]["class_0"]["meaning"], "healthy")
        self.assertNotIn('"outcome":', json.dumps(backend.calls))
        with self.assertRaises(ValueError):
            c.fit(X.assign(outcome=[0, 1]), [0, 1])
        with self.assertRaises(ValueError):
            c.predict_proba(X.assign(outcome=[0, 1]))

    def test_malformed_responses_are_not_cached(self):
        valid = FakeBackend().predict({"question": {"criteria": {"class_0": None, "class_1": None}}})
        invalids = [{}, {"class_0": 1}, {"class_0": -0.1, "class_1": 1.1},
                    {"class_0": float("nan"), "class_1": 0.9}, {"class_0": 0.2, "class_1": 0.2}]
        for probabilities in invalids:
            with self.subTest(probabilities=probabilities):
                response = dict(valid, probabilities=probabilities)
                c = self.classifier(FakeBackend(response=response)).fit(self.X, [0, 1])
                with self.assertRaises(ValueError):
                    c.predict_proba(self.X)
                self.assertEqual(list(Path(self.tmp.name).glob("*.json")), [])
        for updates in ({"choice": "unknown"}, {"choice": "class_0"}, {"model": "different"}):
            c = self.classifier(FakeBackend(response=dict(valid, **updates))).fit(self.X, [0, 1])
            with self.assertRaises(ValueError):
                c.predict_proba(self.X)

    def test_authentication_failure_propagates_without_cache(self):
        c = self.classifier(FakeBackend(response=PermissionError("auth"))).fit(self.X, [0, 1])
        with self.assertRaises(PermissionError):
            c.predict(self.X)
        self.assertEqual(list(Path(self.tmp.name).glob("*.json")), [])

    def test_cache_survives_interruption_and_separates_models_and_prompts(self):
        backend = FakeBackend()
        backend.fail_after = 1
        c = self.classifier(backend).fit(self.X, [0, 1])
        with self.assertRaises(KeyboardInterrupt):
            c.predict_proba(self.X)
        resumed = self.classifier().fit(self.X, [0, 1])
        resumed.predict_proba(self.X)
        self.assertEqual(len(resumed.backend.calls), 1)
        other = self.classifier(FakeBackend("jev-other-version")).fit(self.X, [0, 1])
        other.predict_proba(self.X)
        self.assertEqual(len(other.backend.calls), 2)
        changed = self.classifier(instructions="A different task instruction").fit(self.X, [0, 1])
        changed.predict_proba(self.X)
        self.assertEqual(len(changed.backend.calls), 2)

    def test_empty_predict_and_schema_errors(self):
        c = self.classifier()
        with self.assertRaises(ValueError):
            c.predict(self.X)
        c.fit(self.X, [1, 2])
        self.assertEqual(c.predict_proba(self.X.iloc[:0]).shape, (0, 2))
        with self.assertRaises(ValueError):
            c.predict(self.X[["city", "age"]])
        with self.assertRaises(ValueError):
            c.fit(self.X, [1, 1])
        with self.assertRaises(ValueError):
            c.fit(self.X, [1, None])

    def test_concurrency_is_bounded(self):
        import threading
        import time
        class CountingBackend(FakeBackend):
            active = 0
            maximum = 0
            lock = threading.Lock()
            def predict(self, request):
                with self.lock:
                    self.active += 1
                    self.maximum = max(self.maximum, self.active)
                time.sleep(0.01)
                result = super().predict(request)
                with self.lock:
                    self.active -= 1
                return result
        backend = CountingBackend()
        c = JevClassifier(backend, cache_dir=self.tmp.name, concurrency=2)
        X = pd.DataFrame({"x": range(6)})
        c.fit(X, [0, 1, 0, 1, 0, 1]).predict(X)
        self.assertEqual(backend.maximum, 2)
