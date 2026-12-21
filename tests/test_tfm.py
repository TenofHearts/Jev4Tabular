"""Network-free contract, recovery and regression tests for decision providers."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import pandas as pd

from jev_tabular.backends import create_backend, processing_signature
from jev_tabular.backends.jev.classifier import JevClassifier
from jev_tabular.backends.jev.regressor import JevRegressor
from jev_tabular.backends.tfm import PROVIDERS, DecisionBackend
from jev_tabular.config import APIConfig, Config, load_config
from jev_tabular.errors import BackendError, PredictionValidationError, RowPredictionError


class TFMTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.X = pd.DataFrame({'measurement': [1, 2]}, index=[7, 9])
        self.calls = []

    def config(self, provider='glide-1.2', protocol='systemone', **kwargs):
        return Config(model_type=provider, credential_env='TFM_TEST_KEY',
                      api=APIConfig(endpoint='http://127.0.0.1:8000/v1', model='configured',
                                    deployment='local', protocol=protocol, **({'retries': 0} | kwargs)))

    def backend(self, config=None, handler=None):
        config = config or self.config()

        def respond(request):
            body = json.loads(request.content)
            self.calls.append(body)
            if handler:
                return handler(body)
            is_decisions = 'input' in body
            questions = body['questions'] if is_decisions else body['questions'].values()
            answers = [] if is_decisions else {}
            for i, q in enumerate(questions):
                if q['type'] == 'score':
                    probabilities = {str(k): (0.2 if k == 0 else 0.8 if k == 9 else 0.0)
                                     for k in range(10)}
                    answer = {'type': 'score', 'score': 9, 'probabilities': probabilities}
                    if is_decisions:
                        answer['probabilities'] = [{'value': int(k), 'label': k, 'probability': p}
                                                   for k, p in probabilities.items()]
                else:
                    answer = {'type': 'choice', 'choice': 'class_1', 'confidence': 0.3,
                              'probabilities': {'class_0': 0.1, 'class_1': 0.9}}
                    if is_decisions:
                        answer['probabilities'] = [{'value': k, 'probability': p}
                                                   for k, p in answer['probabilities'].items()]
                if is_decisions:
                    answer['name'] = q['name']
                    answers.insert(0, answer)  # Deliberately reorder: names must align rows.
                else:
                    answers[list(body['questions'])[i]] = answer
            return httpx.Response(200, json={'model': 'resolved', 'answers': answers,
                                            'usage': {'input_tokens': 20, 'output_tokens': 0}},
                                  headers={'x-request-id': 'req-test'})
        backend = DecisionBackend(config, transport=httpx.MockTransport(respond))
        self.addCleanup(backend.close)
        return backend

    def classifier(self, backend, batch_size=1):
        return JevClassifier(backend, cache_dir=self.tmp.name, concurrency=1,
                             batch_size=batch_size, target_name='outcome').fit(self.X, ['yes', 'no'])

    def test_rule_placement_on_wire(self):
        for protocol in ("systemone", "decisions"):
            backend = self.backend(self.config(protocol=protocol))
            for processor in (JevClassifier, JevRegressor):
                for placement in ("state", "instructions"):
                    for batch in (1, 2):
                        with self.subTest(protocol=protocol, processor=processor, placement=placement, batch=batch):
                            model = processor(backend, dataset_rules="rule text", rule_placement=placement,
                                              batch_size=batch).fit(self.X, [1, 2])
                            rows = [model.request(row) for _, row in self.X.iterrows()]
                            if batch == 1:
                                backend.predict(rows[0])
                            else:
                                backend.predict_batch(rows)
                                rows[1]["state"]["extra"] = True
                                with self.assertRaisesRegex(ValueError, "shared state"):
                                    backend.predict_batch(rows)
                            body = self.calls[-1]
                            state = json.loads(body["input"]) if "input" in body else body["state"]
                            self.assertEqual("features" in state, batch == 1)
                            self.assertEqual(state.get("dataset_rules") == "rule text", placement == "state")
                            if placement == "state":
                                self.assertIn("Apply the provided dataset_rules", str(body["questions"]))
                                self.assertNotIn("dataset_rules in state", str(body["questions"]))
                            self.assertEqual(str(body["questions"]).count("rule text"),
                                             batch if placement == "instructions" else 0)

    def test_all_provider_configs_and_factory(self):
        seen = set()
        for path in Path('configs/tfm').glob('*.yaml'):
            config = load_config(path)
            seen.add(config.model_type)
            with patch.dict('os.environ', {config.credential_env: 'secret'}):
                backend = create_backend(config)
                self.assertIsInstance(backend, DecisionBackend)
                self.assertNotIn('secret', json.dumps(backend.identity))
                backend.close()
        self.assertEqual(seen, PROVIDERS)

    def test_api_credentials_local_http_and_no_local_openai(self):
        with self.assertRaises(ValueError):
            APIConfig(endpoint='http://example.com/v1', deployment='local')
        with self.assertRaises(ValueError):
            Config(model_type='openai-decisions', api=APIConfig(deployment='local'))
        with patch.dict('os.environ', {}, clear=True), self.assertRaisesRegex(ValueError, 'Missing credential'):
            DecisionBackend(Config(model_type='mammoth-1'))
        with patch.dict('os.environ', {}, clear=True):
            self.backend()

    def test_classification_batching_row_features_labels_and_cache(self):
        for protocol in ('systemone', 'decisions'):
            with self.subTest(protocol=protocol):
                backend = self.backend(self.config(protocol=protocol))
                backend.resolve()
                classifier = self.classifier(backend, batch_size=2)
                p = classifier.predict_proba(self.X)
                np.testing.assert_allclose(p, [[0.1, 0.9], [0.1, 0.9]])
                self.assertEqual(list(classifier.classes_), ['yes', 'no'])
                body = self.calls[-1]
                self.assertNotIn('measurement', json.dumps(body.get('state', body.get('input'))))
                questions = body['questions'] if protocol == 'decisions' else list(body['questions'].values())
                self.assertEqual(json.loads(questions[0]['instructions'])['features'], {'measurement': 1})
                self.assertEqual(json.loads(questions[1]['instructions'])['features'], {'measurement': 2})
                count = len(self.calls)
                classifier.predict_proba(self.X)
                self.assertEqual(len(self.calls), count)
                self.assertEqual(classifier.request_statistics()['cache_hits'], 2)

    def test_openai_uses_decisions_with_pinned_old_sdk(self):
        config = Config(model_type='openai-decisions', credential_env='TFM_TEST_KEY',
                        api=APIConfig(endpoint='https://api.openai.com/v1', model='gpt-6-luna'))
        with patch.dict('os.environ', {'TFM_TEST_KEY': 'secret'}):
            backend = self.backend(config)
        backend.resolve()
        self.assertIn('input', self.calls[-1])
        self.assertEqual(self.calls[-1]['model'], 'gpt-6-luna')
        self.assertEqual(backend.identity['model'], 'resolved')

    def test_regression_expected_distribution_instead_of_modal_score(self):
        for protocol in ('systemone', 'decisions'):
            backend = self.backend(self.config(protocol=protocol))
            backend.resolve()
            for batch_size in (1, 2):
                regressor = JevRegressor(backend, batch_size=batch_size, concurrency=1,
                                         cache_dir=f'{self.tmp.name}/{protocol}/{batch_size}')
                regressor.fit(self.X, [10, 20])
                result = regressor.predict_result(self.X)
                np.testing.assert_allclose(result.predictions, [18, 18])

    def test_partial_refusal_retains_good_rows_and_retries_only_missing(self):
        attempts = 0

        def handler(body):
            nonlocal attempts
            attempts += 1
            keys = list(body['questions'])
            answers = {keys[0]: {'type': 'choice', 'choice': 'class_0',
                                 'probabilities': {'class_0': 0.7, 'class_1': 0.3}}}
            return httpx.Response(200, json={'model': 'resolved', 'answers': answers})
        backend = self.backend(handler=handler)
        backend.resolved_model = 'resolved'
        classifier = self.classifier(backend, batch_size=2)
        with self.assertRaises(RowPredictionError):
            classifier.predict_proba(self.X)
        self.assertEqual(len(classifier.failures), 1)
        classifier.predict_proba(self.X)
        self.assertEqual(len(self.calls[-1]['questions']), 1)
        self.assertEqual(attempts, 2)

    def test_duplicate_names_unknown_options_and_model_drift_rejected(self):
        backend = self.backend(self.config(protocol='decisions'), handler=lambda body: httpx.Response(
            200, json={'model': 'resolved', 'answers': [
                {'name': 'row_0', 'type': 'refusal'}, {'name': 'row_0', 'type': 'refusal'}]}))
        request = self.classifier(backend).request(self.X.iloc[0])
        with self.assertRaisesRegex(PredictionValidationError, 'Duplicate'):
            backend.predict(request)
        backend = self.backend()
        backend.resolved_model = 'different'
        with self.assertRaisesRegex(PredictionValidationError, 'changed'):
            backend.predict(request)
        classifier = self.classifier(self.backend())
        with self.assertRaises(PredictionValidationError):
            classifier._validate({'model': 'resolved', 'choice': 'class_0',
                                  'probabilities': {'class_0': 0.7, 'unknown': 0.3}})

    def test_glide_four_decimal_rounding_and_invalid_distributions(self):
        classifier = self.classifier(self.backend())
        for probabilities, valid in [({'class_0': 0.1234, 'class_1': 0.8765}, True),
                                     ({'class_0': 0.12, 'class_1': 0.5}, False)]:
            response = {'model': 'resolved', 'choice': 'class_1', 'probabilities': probabilities}
            if valid:
                self.assertAlmostEqual(sum(classifier._validate(response)), 1)
            else:
                with self.assertRaises(PredictionValidationError):
                    classifier._validate(response)

    def test_auth_failure_no_retry_and_redaction(self):
        backend = self.backend(handler=lambda body: httpx.Response(401, text='secret'))
        with self.assertRaises(BackendError) as caught:
            backend.resolve()
        self.assertEqual(caught.exception.status, 401)
        self.assertNotIn('secret', str(caught.exception))
        self.assertEqual(len(self.calls), 1)

    def test_transient_retry_and_startlux_none_setting(self):
        count = 0

        def handler(body):
            nonlocal count
            count += 1
            return httpx.Response(503 if count == 1 else 401)
        backend = self.backend(self.config('startlux-decision-v1.1', retries=1), handler)
        with patch('jev_tabular.backends.tfm.time.sleep'), self.assertRaises(BackendError):
            backend.resolve()
        self.assertEqual(count, 2)
        self.assertFalse(self.calls[-1]['allow_none'])

    def test_revision_and_mode_separate_cache_and_resume_signatures(self):
        first = self.config('h2o-lightning-4b', revision='weights-sha/server-sha', options={'mode': 'decision_index'})
        second = self.config('h2o-lightning-4b', revision='new-weights/server-sha', options={'mode': 'decision_index'})
        self.assertNotEqual(processing_signature(first), processing_signature(second))
        self.assertNotEqual(self.backend(first).identity, self.backend(second).identity)
        second.api.revision = first.api.revision
        second.api.options = {'mode': 'jevbench'}
        self.assertNotEqual(processing_signature(first), processing_signature(second))
