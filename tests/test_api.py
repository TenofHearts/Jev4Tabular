"""SDK boundary tests: injected clients, real request shape, SDK retry delegation."""
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

from jev_tabular.backends.jev.api import SDKBackend
from jev_tabular.config import APIConfig


class APITests(unittest.TestCase):
    def setUp(self):
        self.client = MagicMock()
        self.module = NS(TypeSafeClient=MagicMock(return_value=self.client),
                         RetryPolicy=MagicMock(side_effect=lambda **kw: NS(**kw)),
                         Choice=MagicMock(side_effect=lambda **kw: NS(**kw)))
        self.modules = patch.dict(sys.modules, {"typesafe_sdk": self.module})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.client.system_one.return_value = self.response()
        self.request = {"state": {"features": {"name": "value"}},
                        "question": {"instructions": "Predict the label", "criteria": {"class_0": None, "class_1": None}}}

    def response(self, model="jev-2026-10-01"):
        return NS(model=model, choices={"target": NS(choice="class_1", confidence=0.82, probabilities={"class_0": 0.1, "class_1": 0.9})},
                  usage=NS(model_dump=lambda: {"input_tokens": 3, "output_tokens": 1}), request_id="id")

    def test_sdk_retry_and_timeout_configuration(self):
        backend = SDKBackend(APIConfig(timeout=17, retries=4))
        kwargs = self.module.TypeSafeClient.call_args.kwargs
        self.assertEqual(kwargs["retry"].max_retries, 4)
        self.assertEqual(kwargs["timeout"], 17)
        self.assertEqual(kwargs["base_url"], "https://api.typesafe.ai")
        result = backend.predict(self.request)
        self.assertEqual(result["probabilities"]["class_1"], 0.9)
        self.assertEqual(result["confidence"], 0.82)
        self.assertEqual(self.client.system_one.call_count, 1)
        self.assertEqual(set(self.client.system_one.call_args.kwargs["questions"]), {"target"})
        backend.close()
        self.client.close.assert_called_once()

    def test_resolve_then_pin_every_request(self):
        backend = SDKBackend(APIConfig())
        self.assertIsNone(backend.identity["model"])
        backend.resolve()
        self.assertEqual(backend.identity["model"], "jev-2026-10-01")
        self.assertIsNone(backend.identity["unresolved_session"])
        backend.predict(self.request)
        self.assertEqual(self.client.system_one.call_args.kwargs["model"], "jev-2026-10-01")
        self.client.system_one.return_value = self.response("jev-other")
        with self.assertRaisesRegex(ValueError, "changed"):
            backend.predict(self.request)

    def test_unresolved_alias_refused_for_persistent_resume(self):
        self.client.system_one.return_value = self.response("jev-latest")
        backend = SDKBackend(APIConfig())
        with self.assertRaisesRegex(ValueError, "concrete model"):
            backend.resolve()
        other = SDKBackend(APIConfig())
        self.assertNotEqual(backend.identity, other.identity)

    def test_auth_and_exhausted_transient_failure_propagate(self):
        # The adapter does not implement a second retry loop around SDK retries.
        # The installed-SDK MockTransport tests exercise actual retry behavior separately.
        for failure in (PermissionError("auth"), TimeoutError("exhausted SDK retries")):
            self.client.system_one.side_effect = failure
            backend = SDKBackend(APIConfig())
            before = self.client.system_one.call_count
            with self.assertRaises(type(failure)):
                backend.predict(self.request)
            self.assertEqual(self.client.system_one.call_count, before + 1)

    def test_batch_scopes_features_to_each_question_and_preserves_answer_order(self):
        backend = SDKBackend(APIConfig())
        answer0 = NS(choice="class_0", confidence=0.72, probabilities={"class_0": 0.8, "class_1": 0.2})
        answer1 = NS(choice="class_1", confidence=0.91, probabilities={"class_0": 0.1, "class_1": 0.9})
        self.client.system_one.return_value = NS(
            model="jev-2026-10-01", choices={"row_1": answer1, "row_0": answer0},
            usage=NS(model_dump=lambda: {"input_tokens": 12, "output_tokens": 4}), request_id="batch-id")
        rows = [{"state": {"features": {"x": i}, "target_name": "outcome"},
                 "question": self.request["question"]} for i in (11, 22)]
        response = backend.predict_batch(rows)
        sent = self.client.system_one.call_args.kwargs
        self.assertEqual(sent["state"], {"target_name": "outcome"})
        self.assertEqual(sent["questions"]["row_0"].instructions["features"], {"x": 11})
        self.assertEqual(sent["questions"]["row_1"].instructions["features"], {"x": 22})
        self.assertEqual([a["confidence"] for a in response["answers"]], [0.72, 0.91])
        self.assertEqual(response["usage"]["input_tokens"], 12)
        self.assertEqual(response["request_id"], "batch-id")
