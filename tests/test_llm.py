"""Network-free coverage of hard-label inference and shared recovery."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pandas as pd
from test_config_tasks import fixture_collection

from jev_tabular.backends import processing_signature
from jev_tabular.backends.llm import LLMClassifier, LLMSystemModel
from jev_tabular.config import APIConfig, Config, Selection
from jev_tabular.evaluation import evaluate
from jev_tabular.runner import run
from jev_tabular.runs import RunError, prepare_resume
from jev_tabular.tasks import discover


class FakeLLM:
    def __init__(self):
        self.identity = {'endpoint': 'https://example.test/v1', 'model': 'model-v1',
                'model_type': 'llm', 'processing': 'hard-choice-v1'}

        self.calls = []
        self.bad = False
        self.error = None

    def predict(self, request):
        self.calls.append(request)
        if self.error:
            raise self.error
        features = json.loads(request['messages'][1]['content'])['features']
        return {'choice': 'unknown' if self.bad and features['signal'] == 2 else 'class_0',
                'model': 'model-v1', 'usage': {'input_tokens': 2, 'output_tokens': 1}}


class LLMTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.X = pd.DataFrame({'signal': [1, 2], 'missing': [None, None]}, index=[9, 4])
        self.y = pd.Series([False, True], index=self.X.index, name='target')
        self.backend = FakeLLM()

    def classifier(self):
        return LLMClassifier(self.backend, cache_dir=self.tmp.name + '/cache',
                             concurrency=1).fit(self.X, self.y)

    def test_labels_without_probability_or_confidence_and_shared_accuracy(self):
        processor = self.classifier()
        result = processor.predict_result(self.X)
        self.assertIsNone(result.probabilities)
        self.assertEqual(result.predictions, [False, False])
        self.assertEqual(result.payload(self.X.index)['index'], [9, 4])
        self.assertNotIn('confidence', result.payload(self.X.index))
        metrics = evaluate(None, self.y, result,
                           scorer=lambda *args: self.fail('Probability scorer called'))
        self.assertEqual(metrics['accuracy'], 0.5)
        body = json.loads(self.backend.calls[0]['messages'][1]['content'])
        self.assertEqual(body['features'], {'signal': 1, 'missing': None})
        self.assertNotIn('target', body['features'])
        self.assertEqual(body['classes']['class_0']['label'], False)
        self.classifier().predict_result(self.X)
        self.assertEqual(len(self.backend.calls), 2)

    def test_multiclass_and_typed_labels(self):
        for labels in ([1, '1', 'other'], ['a', 'b', 'c']):
            processor = LLMClassifier(self.backend, cache_dir=self.tmp.name)
            X = pd.DataFrame({'signal': [1, 2, 3]})
            processor.fit(X, pd.Series(labels))
            self.assertEqual(processor.parse({'choice': ' class_1 '}), labels[1])
            self.assertEqual(list(processor.classes_), labels)

    def test_partial_recovery_and_cache_isolation(self):
        self.backend.bad = True
        result = self.classifier().predict_result(self.X)
        self.assertEqual(result.predictions, [False, None])
        self.assertEqual(result.failures[0]['row_position'], 1)
        self.backend.bad = False
        result = self.classifier().predict_result(self.X)
        self.assertFalse(result.failures)
        self.assertEqual(len(self.backend.calls), 3)
        self.backend.identity = {**self.backend.identity, 'processing': 'changed'}
        self.classifier().predict_result(self.X)
        self.assertEqual(len(self.backend.calls), 5)

    def test_account_errors_stop_and_timeout_is_recoverable(self):
        from jev_tabular.errors import BackendError
        self.backend.error = BackendError(401)
        with self.assertRaises(BackendError):
            self.classifier().predict_result(self.X)
        self.assertEqual(len(self.backend.calls), 1)
        self.backend.error = TimeoutError()
        result = self.classifier().predict_result(self.X)
        self.assertEqual(len(result.failures), 2)
        self.assertIsNone(result.probabilities)

    def test_shared_runner_resume_and_signature_checks(self):
        config = Config(model_type='llm', api=APIConfig(endpoint=self.backend.identity['endpoint'],
                        model='model-v1'), cache_dir=self.tmp.name + '/cache',
                        output_dir=self.tmp.name + '/run', concurrency=1)
        jobs = discover(Selection(problem_types=["binary", "multiclass"], max_datasets=1, splits=['r0f0']), fixture_collection())
        task = NS(problem_type='binary', eval_metric='log_loss',
                  get_train_test_split=lambda **kw: (self.X, self.y, self.X, self.y),
                  get_validation_metadata=lambda: NS(get_target_name=lambda: 'target'))
        metrics = NS(get_metric=lambda *a, **kw: None)
        with patch.dict('sys.modules', {'autogluon.core.metrics': metrics}):
            self.backend.bad = True
            _, summary = run(config, jobs, self.backend, task_loader=lambda job: task,
                             model_factory=LLMSystemModel)
            self.assertEqual(summary['status'], 'incomplete')
            payload = json.loads(next(Path(config.output_dir).rglob('predictions.json')).read_text())
            self.assertIsNone(payload['probabilities'])
            self.backend.bad = False
            _, summary = run(config, jobs, self.backend, task_loader=lambda job: task,
                             model_factory=LLMSystemModel, resume=True)
            self.assertEqual(summary['status'], 'complete')
            self.assertEqual(len(self.backend.calls), 3)
            _, summary = run(config, jobs, self.backend, task_loader=lambda job: self.fail('Loaded reused task'),
                             model_factory=LLMSystemModel, resume=True)
            self.assertEqual(len(summary['reused']), 1)
        with (patch('jev_tabular.runs.processing_signature', return_value={'processing': 'changed'}),
              self.assertRaises(RunError)):
            prepare_resume(config, jobs, [config.output_dir])
        config.model_type = 'jev'
        with self.assertRaises(RunError):
            prepare_resume(config, jobs, [config.output_dir])
        self.assertEqual(processing_signature(config)['preprocessing'], 'raw-table-v1')


class LLMTransportTests(unittest.TestCase):
    def test_real_sdk_retry_parsing_and_safe_errors(self):
        try:
            import httpx
            from openai import OpenAI
        except ImportError:
            self.skipTest('Install the llm extra for SDK transport checks')
        import os

        from jev_tabular.backends.llm import LLMBackend
        from jev_tabular.errors import BackendError, error_details
        attempts = []

        def transport(request):
            attempts.append(json.loads(request.content))
            if len(attempts) == 1:
                return httpx.Response(429, json={'error': {'message': 'retry'}})
            return httpx.Response(200, json={
                'id': 'test-request', 'object': 'chat.completion', 'created': 0,
                'model': 'concrete-returned-model',
                'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': ' class_1 \n'},
                             'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 4, 'completion_tokens': 2, 'total_tokens': 6}})

        with patch.dict(os.environ, {'CUSTOM_LLM_KEY': 'super-secret'}):
            backend = LLMBackend(APIConfig(endpoint='https://example.test/v1',
                                           model='alias', retries=1), 'CUSTOM_LLM_KEY')
        self.assertEqual(backend.client.max_retries, 1)
        backend.client.close()
        backend.client = OpenAI(base_url='https://example.test/v1', api_key='super-secret',
                                max_retries=1,
                                http_client=httpx.Client(transport=httpx.MockTransport(transport)))
        self.addCleanup(backend.close)
        response = backend.check()
        self.assertEqual(response['choice'], 'class_1')
        self.assertEqual(response['usage'], {'input_tokens': 4, 'output_tokens': 2})
        self.assertEqual(len(attempts), 2)
        self.assertEqual(backend.identity['model'], 'alias')
        self.assertEqual(response['model'], 'concrete-returned-model')
        self.assertNotIn('temperature', attempts[0])
        self.assertNotIn('response_format', attempts[0])
        backend.client.close()
        backend.client = OpenAI(base_url='https://example.test/v1', api_key='super-secret',
                                max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(
                                    lambda request: httpx.Response(401, json={'error': {
                                        'message': 'super-secret'}}))))
        with self.assertRaises(BackendError) as caught:
            backend.check()
        self.assertEqual(caught.exception.status, 401)
        self.assertNotIn('super-secret', json.dumps(error_details(caught.exception)))

    def test_llm_dry_run_and_config_need_no_client_or_key(self):
        import contextlib
        import io

        from jev_tabular.cli import main
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / 'llm.yaml'
            config.write_text('model_type: llm\ncredential_env: CUSTOM_TEST_KEY\n'
                              'api: {endpoint: https://example.test/v1, model: test-model}\n')
            with (patch('jev_tabular.backends.create_backend', side_effect=AssertionError('Network')),
                  patch('jev_tabular.tasks.discover', return_value=[]),
                  contextlib.redirect_stdout(io.StringIO()) as output):
                self.assertEqual(main(['run', '--config', str(config), '--dry-run']), 0)
            self.assertEqual(json.loads(output.getvalue())['model_resolution_requests'], 0)

    def test_shared_feature_preparation_matches_jev(self):
        from jev_tabular.backends.jev.classifier import JevClassifier
        with tempfile.TemporaryDirectory() as tmp:
            X = pd.DataFrame({'number': [1, 2], 'missing': [None, None]})
            y = pd.Series(['yes', 'no'])
            jev = JevClassifier(FakeLLM(), cache_dir=tmp).fit(X, y)
            llm = LLMClassifier(FakeLLM(), cache_dir=tmp).fit(X, y)
            row = X.iloc[0].to_dict()
            llm_input = json.loads(llm.request(row)['messages'][1]['content'])
            self.assertEqual(jev.request(row)['state']['features'], llm_input['features'])
            self.assertEqual(jev.option_to_label_, llm.option_to_label_)
