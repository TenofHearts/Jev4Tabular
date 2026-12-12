"""Network-free coverage of hard-label inference and shared recovery."""
import json
import math
import os
import tempfile
import time
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pandas as pd
from test_config_tasks import fixture_collection
from test_installed_integrations import installed

from jev_tabular.backends import processing_signature
from jev_tabular.backends.llm import LLMBackend, LLMClassifier, LLMRegressor, LLMSystemModel
from jev_tabular.config import APIConfig, Config, Selection, load_config
from jev_tabular.data import sample_few_shot_examples
from jev_tabular.errors import BackendError, blocks_run, error_details
from jev_tabular.evaluation import evaluate
from jev_tabular.runner import run
from jev_tabular.runs import RunError, prepare_resume
from jev_tabular.storage import PredictionCache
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
        self.assertEqual((metrics['metric'], metrics['score'], metrics['error']), ('mcc', 0.0, 1.0))
        body = json.loads(self.backend.calls[0]['messages'][1]['content'])
        self.assertEqual(list(body)[-1], 'features')
        schema = self.backend.calls[0]['response_format']['json_schema']
        self.assertTrue(schema['strict'])
        properties = schema['schema']['properties']
        self.assertEqual(list(properties), ['choice', 'ranked_classes', 'class_scores'])
        self.assertEqual(properties['choice']['enum'], ['class_0', 'class_1'])
        self.assertEqual(properties['ranked_classes'], {'type': 'array', 'items': properties['choice']})
        self.assertEqual(properties['class_scores']['required'], ['class_0', 'class_1'])
        self.assertEqual(properties['class_scores']['properties'],
                         {choice: {'type': 'number'} for choice in ('class_0', 'class_1')})
        self.assertFalse(properties['class_scores']['additionalProperties'])
        self.assertEqual(body['features'], {'signal': 1, 'missing': None})
        self.assertNotIn('target', body['features'])
        self.assertEqual(body['classes']['class_0']['label'], False)
        self.classifier().predict_result(self.X)
        self.assertEqual(len(self.backend.calls), 2)

    def test_auxiliary_classification_fields_are_best_effort_and_row_aligned(self):
        replies = [
            {'choice': 'class_0', 'ranked_classes': ['class_1', 'class_0'],
             'class_scores': {'class_0': 70.5, 'class_1': 80}},
            {'choice': 'class_1', 'ranked_classes': ['class_1', 'class_1'],
             'class_scores': {'class_0': float('nan'), 'class_1': 60, 'unknown': 90}},
        ]
        with patch.object(self.backend, 'predict', side_effect=replies) as predict:
            first = self.classifier().predict_result(self.X)
            resumed = self.classifier().predict_result(self.X)
        self.assertEqual(predict.call_count, 2)
        self.assertEqual(first.predictions, [False, True])
        self.assertEqual(first.failures, [])
        payload = first.payload(self.X.index)
        self.assertEqual(payload['ranked_classes'], [['class_1', 'class_0'], None])
        self.assertEqual(payload['class_scores'], [{'class_0': 70.5, 'class_1': 80}, {'class_0': None, 'class_1': 60}])
        self.assertEqual(first.records[0]['ranked_classes'], payload['ranked_classes'][0])
        self.assertEqual(first.records[1]['class_scores'], {'class_0': None, 'class_1': 60})
        self.assertEqual(resumed.payload(self.X.index), payload)

    def test_multiclass_and_typed_labels(self):
        for labels in ([1, '1', 'other'], ['a', 'b', 'c']):
            processor = LLMClassifier(self.backend, cache_dir=self.tmp.name)
            X = pd.DataFrame({'signal': [1, 2, 3]})
            processor.fit(X, pd.Series(labels))
            self.assertEqual(processor.parse({'choice': 'class_1'}), labels[1])
            self.assertEqual(list(processor.classes_), labels)

    def test_few_shot_examples_come_from_fit_and_precede_test_features(self):
        processor = LLMClassifier(self.backend, few_shot_examples=2).fit(self.X, self.y)
        contexts = [json.loads(processor.request({'signal': i, 'missing': None})['messages'][1]['content'])
                    for i in (7, 8)]
        self.assertEqual(contexts[0]['examples'], [
            {'features': {'signal': 1, 'missing': None}, 'choice': 'class_0'},
            {'features': {'signal': 2, 'missing': None}, 'choice': 'class_1'},
        ])
        for context in contexts:
            self.assertEqual(list(context)[-2:], ['examples', 'features'])
        self.assertEqual(contexts[0]['examples'], contexts[1]['examples'])

        X = pd.DataFrame({'signal': range(9)})
        y = ['majority'] * 7 + ['rare'] + ['majority']
        classifier = LLMClassifier(self.backend, few_shot_examples=2).fit(X, (label for label in y))
        self.assertEqual({example['choice'] for example in classifier.examples_}, {'class_0', 'class_1'})
        regressor = LLMRegressor(self.backend, few_shot_examples=3).fit(X, list(range(9)))
        self.assertCountEqual([example['value'] // 3 for example in regressor.examples_], [0, 1, 2])

    def test_balanced_shots_water_fill_and_interleave(self):
        X = pd.DataFrame({'signal': range(55)}, index=range(100, 155))
        y = pd.Series(['a'] * 40 + ['b'] * 10 + ['c'] * 5, index=X.index)
        examples, labels = sample_few_shot_examples(X, y, 12, 'multiclass', seed=21)
        self.assertEqual(Counter(labels), {'a': 4, 'b': 4, 'c': 4})
        self.assertEqual(list(labels), list(labels.iloc[:3]) * 4)
        self.assertEqual(len(set(examples.index)), 12)
        pd.testing.assert_series_equal(labels, y.loc[examples.index])
        again, _ = sample_few_shot_examples(X, y, 12, 'multiclass', seed=21)
        pd.testing.assert_frame_equal(examples, again)
        different, _ = sample_few_shot_examples(X, y, 12, 'multiclass', seed=22)
        self.assertNotEqual(list(examples.index), list(different.index))
        _, labels = sample_few_shot_examples(X, y, 24, 'multiclass', seed=21)
        self.assertEqual(sorted(Counter(labels).values()), [5, 9, 10])
        _, labels = sample_few_shot_examples(X, y, 1, 'multiclass', seed=21)
        self.assertEqual(len(labels), 1)
        all_examples, _ = sample_few_shot_examples(X, y, 100, 'multiclass', seed=21)
        self.assertCountEqual(all_examples.index, X.index)
        empty, labels = sample_few_shot_examples(X, y, 0, 'multiclass')
        self.assertTrue(empty.empty and labels.empty)
        _, labels = sample_few_shot_examples(X, y, 12, 'multiclass', strategy='stratified-v1')
        self.assertEqual(Counter(labels), {'a': 9, 'b': 2, 'c': 1})
        self.assertCountEqual(labels.iloc[:3], ['a', 'b', 'c'])

    def test_regression_quantile_shots_with_duplicate_indices(self):
        targets = pd.Series([n ** 3 for n in reversed(range(100))])
        X = pd.DataFrame({'signal': range(100)}, index=[8] * 100)
        processor = LLMRegressor(self.backend, few_shot_examples=24, few_shot_seed=5).fit(X, iter(targets))
        self.assertEqual(processor.example_metadata_, {'example_indices': [8] * 24})
        positions = [item['features']['signal'] for item in processor.examples_]
        bins = [(99 - position) // 10 for position in positions]
        self.assertEqual(sorted(Counter(bins).values()), [2] * 6 + [3] * 4)
        self.assertEqual(bins[:10], bins[10:20])
        self.assertCountEqual(bins[:10], range(10))
        self.assertEqual([item['value'] for item in processor.examples_], targets.iloc[positions].tolist())

    def test_few_shot_counts_use_prompt_class_identifiers(self):
        X = pd.DataFrame({'signal': range(4)})
        for label in ['a', pd.Timestamp('2026-01-01')]:
            with self.subTest(label=label):
                model = LLMClassifier(self.backend, few_shot_examples=1, few_shot_seed=3).fit(X, [0, label, label, label])
                self.assertEqual(model.examples_[0]['choice'], 'class_1')
                self.assertEqual([item['count'] for item in model.example_metadata_['example_class_counts']], [0, 1])

    def test_identical_few_shot_prompts_share_cache(self):
        X = pd.DataFrame({'signal': [1] * 6})
        y = ['a'] * 3 + ['b'] * 3
        settings = {'few_shot_examples': 2}

        def predict(**options):
            model = LLMClassifier(self.backend, cache_dir=self.tmp.name, concurrency=1,
                                  **(settings | options)).fit(X, y)
            result = model.predict_result(X.iloc[:1])
            return model.request(X.iloc[0]), result.statistics['cache_hits']

        original, cached = predict()
        self.assertEqual(cached, 0)
        self.assertEqual(predict(), (original, 1))
        self.assertEqual(predict(few_shot_strategy='stratified-v1'), (original, 1))
        self.assertEqual(predict(few_shot_seed=1), (original, 1))
        zero_shot, cached = predict(few_shot_examples=0)
        self.assertNotEqual(zero_shot, original)
        self.assertEqual(cached, 0)

    def test_few_shot_runner_persists_examples_and_isolates_resume(self):
        config = Config(model_type='llm', max_rows=2, concurrency=1,
                        cache_dir=self.tmp.name + '/cache', output_dir=self.tmp.name + '/zero')
        jobs = discover(Selection(problem_types=['binary'], max_datasets=1, splits=['r0f0']),
                        fixture_collection())
        train = pd.DataFrame({'signal': range(7)}, index=[10, 11, 12, 13, 14, 15, 16])
        labels = pd.Series(['a'] * 5 + ['b'] * 2, index=train.index)
        test = pd.DataFrame({'signal': range(10, 20)}, index=range(50, 60))
        targets = pd.Series(['a'] * 9 + ['b'], index=test.index)
        task = NS(problem_type='binary', eval_metric='log_loss',
                  get_train_test_split=lambda **kw: (train, labels, test, targets),
                  get_validation_metadata=lambda: NS(get_target_name=lambda: 'target'))
        self.backend.identity['few_shot_examples'] = 0
        zero, _ = run(config, jobs, self.backend, task_loader=lambda job: task)
        few_config = replace(config, few_shot_examples=4, output_dir=self.tmp.name + '/few')
        few, summary = run(few_config, jobs, self.backend, task_loader=lambda job: task)
        self.assertEqual(summary['status'], 'complete')
        self.assertEqual(next(zero.rglob('predictions.json')).read_bytes(),
                         next(few.rglob('predictions.json')).read_bytes())
        result = json.loads(next(few.rglob('result.json')).read_text())
        body = json.loads(self.backend.calls[-1]['messages'][1]['content'])
        self.assertEqual(result['example_indices'], [10 + example['features']['signal'] for example in body['examples']])
        self.assertEqual(result['example_class_counts'], [{'choice': 'class_0', 'label': 'a', 'count': 2},
                                                          {'choice': 'class_1', 'label': 'b', 'count': 2}])
        self.assertEqual(len(prepare_resume(few_config, jobs, [few])), 1)
        for overrides in ({'few_shot_strategy': 'stratified-v1'}, {'few_shot_seed': 7},
                          {'few_shot_examples': 0}):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(RunError, 'processing signature differs'):
                prepare_resume(replace(few_config, **overrides), jobs, [few])
        zero_variant = replace(config, few_shot_strategy='stratified-v1', few_shot_seed=7)
        self.assertEqual(processing_signature(zero_variant), {
            'preprocessing': 'raw-table-v1', 'processing': 'llm-structured-v3',
            'protocol': 'chat_completions', 'deployment': 'api', 'revision': '',
            'response_format': 'json_schema', 'options': {}, 'truncation_retry_tokens': None,
            'few_shot_examples': 0,
        })
        self.assertEqual(len(prepare_resume(zero_variant, jobs, [zero])), 1)
        baseline = LLMClassifier(self.backend).fit(train, labels)
        variant = LLMClassifier(self.backend, **zero_variant.few_shot_options).fit(train, labels)
        self.assertEqual(variant.request(test.iloc[0]), baseline.request(test.iloc[0]))
        metadata_path = few / 'metadata.json'
        metadata = json.loads(metadata_path.read_text())
        self.assertEqual(metadata['protocol'], 'few-shot-v2')
        self.assertNotIn('few_shot_examples', metadata['model_identity'])
        self.assertEqual(self.backend.identity['few_shot_examples'], 0)
        self.assertEqual(metadata['processing_signature'], processing_signature(few_config))
        metadata['processing_signature'].pop('few_shot_strategy')
        metadata['processing_signature'].pop('few_shot_seed')
        metadata_path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(RunError, 'processing signature differs'):
            prepare_resume(few_config, jobs, [few])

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
                        model='test-alias'), cache_dir=self.tmp.name + '/cache',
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
            from jev_tabular.cli import main
            with (patch('jev_tabular.cli.load_config', return_value=config),
                  patch('jev_tabular.tasks.discover', return_value=jobs),
                  patch('jev_tabular.backends.create_backend', side_effect=AssertionError('Resolved cached run'))):
                self.assertEqual(main(['run', '--resume']), 0)
        metadata = json.loads((Path(config.output_dir) / 'metadata.json').read_text())
        self.assertEqual(metadata['configuration']['api']['model'], 'test-alias')
        self.assertEqual(metadata['configuration']['api']['protocol'], 'chat_completions')
        self.assertEqual(metadata['model_identity']['model'], 'model-v1')
        import csv
        with (Path(config.output_dir) / 'results.csv').open() as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual((row['macro_f1'], row['input_tokens']), ('0.3333333333333333', '2'))
        self.assertEqual(row['metric'], 'mcc')
        self.assertIn('macro_mrr', row)
        self.assertIn('ranking_valid_rate', row)
        self.assertIn('interval_coverage', row)
        self.assertIn('interval_valid_rate', row)
        config.max_rows = 1
        with self.assertRaisesRegex(RunError, 'row cap differs'):
            prepare_resume(config, jobs, [config.output_dir])
        config.max_rows = None
        with (patch('jev_tabular.runs.processing_signature', return_value={'processing': 'changed'}),
              self.assertRaises(RunError)):
            prepare_resume(config, jobs, [config.output_dir])
        config.api.options['reasoning_effort'] = 'high'
        with self.assertRaisesRegex(RunError, 'processing signature differs'):
            prepare_resume(config, jobs, [config.output_dir])
        config.model_type = 'jev'
        with self.assertRaises(RunError):
            prepare_resume(config, jobs, [config.output_dir])
        self.assertEqual(processing_signature(config)['preprocessing'], 'raw-table-v1')

    def test_capped_run_saves_stratified_indices_and_checks_resume_sampling(self):
        config = Config(model_type='llm', max_rows=2, concurrency=1, cache_dir=self.tmp.name + '/cache',
                        output_dir=self.tmp.name + '/run')
        jobs = discover(Selection(problem_types=['binary'], max_datasets=1, splits=['r0f0']),
                        fixture_collection())
        X = pd.DataFrame({'signal': range(10)}, index=range(50, 60))
        y = pd.Series([0] * 9 + [1], index=X.index)
        task = NS(problem_type='binary', eval_metric='log_loss',
                  get_train_test_split=lambda **kw: (X, y, X, y),
                  get_validation_metadata=lambda: NS(get_target_name=lambda: 'target'))
        with patch.dict('sys.modules', {'autogluon.core.metrics': NS(get_metric=lambda *a, **kw: None)}):
            root, summary = run(config, jobs, self.backend, task_loader=lambda job: task)
        self.assertEqual(summary['status'], 'complete')
        predictions = json.loads(next(root.rglob('predictions.json')).read_text())
        self.assertEqual(len(predictions['index']), 2)
        self.assertIn(59, predictions['index'])
        metadata_path = root / 'metadata.json'
        metadata = json.loads(metadata_path.read_text())
        self.assertEqual(metadata.pop('row_sampling'), {'method': 'stratified-v1', 'seed': 0})
        metadata_path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(RunError, 'row sampling differs'):
            prepare_resume(config, jobs, [root])

    def test_failure_limit_leaves_unsubmitted_rows_and_resumes_with_cache(self):
        progress = []
        config = Config(model_type='llm', concurrency=1, cache_dir=self.tmp.name + '/cache',
                        output_dir=self.tmp.name + '/run', row_progress_seconds=0.01,
                        max_consecutive_row_failures=2)
        jobs = discover(Selection(problem_types=['binary'], splits=['r0f0']), fixture_collection())
        X = pd.DataFrame({'signal': range(5)})
        y = pd.Series([0, 0, 0, 0, 1])
        task = NS(problem_type='binary', eval_metric='log_loss',
                  get_train_test_split=lambda **kw: (X, y, X, y),
                  get_validation_metadata=lambda: NS(get_target_name=lambda: 'target'))

        def predict(request):
            signal = json.loads(request['messages'][1]['content'])['features']['signal']
            if signal == 0:
                time.sleep(0.03)
            return {'choice': 'class_0' if signal == 0 else 'invalid'}

        with patch.object(self.backend, 'predict', side_effect=predict) as pending:
            root, summary = run(config, jobs, self.backend, task_loader=lambda job: task,
                                progress=lambda i, total, job, state: progress.append(state))
        self.assertEqual(pending.call_count, 3)
        self.assertEqual(summary['status'], 'incomplete')
        incomplete = summary['incomplete'][0]
        self.assertEqual((incomplete['successful_rows'], incomplete['failed_rows'], incomplete['unattempted_rows']),
                         (1, 2, 2))
        self.assertTrue(any('rows ' in state and 'cache hits' in state and 'ETA' in state for state in progress))
        self.assertEqual(list(root.rglob('result.json')), [])
        _, resumed = run(config, jobs, self.backend, task_loader=lambda job: task, resume=True)
        self.assertEqual(resumed['status'], 'complete')
        self.assertEqual(len(self.backend.calls), 4)


class LLMTransportTests(unittest.TestCase):
    @unittest.skipUnless(installed('openai'), 'Install the llm extra for SDK transport checks')
    def test_backend_identity_uses_transport_settings_only(self):
        from jev_tabular.backends import create_backend

        config = Config(model_type='llm', api=APIConfig(deployment='local', endpoint='http://127.0.0.1:8000/v1'),
                        few_shot_examples=16, few_shot_seed=75, few_shot_strategy='stratified-v1')
        backend = create_backend(config)
        self.addCleanup(backend.close)
        zero = replace(config, few_shot_examples=0)
        zero_backend = create_backend(zero)
        self.addCleanup(zero_backend.close)
        self.assertEqual(backend.identity, zero_backend.identity)
        signature = processing_signature(config)
        self.assertEqual({name: signature[name] for name in config.few_shot_options}, config.few_shot_options)

    def test_truncation_retry_and_failed_row_diagnostics(self):
        try:
            import httpx
            from openai import OpenAI
        except ImportError:
            self.skipTest('Install the llm extra for SDK transport checks')
        seen = []

        def transport(request):
            body = json.loads(request.content)
            cap = body['max_completion_tokens']
            signal = json.loads(body['messages'][1]['content'])['features']['signal']
            seen.append((signal, cap))
            reason = 'length' if signal == 2 and cap == 32 else 'stop'
            message = {'role': 'assistant', 'content': '{"choice":"class_0"}'}
            if signal == 3:
                message = {'role': 'assistant', 'content': None, 'refusal': 'Refused. Key: super-secret'}
            return httpx.Response(200, headers={'x-request-id': f'req-{len(seen)}'}, json={
                'id': 'chat-id', 'object': 'chat.completion', 'created': 0, 'model': 'snapshot',
                'choices': [{'index': 0, 'message': message, 'finish_reason': reason}],
                'usage': {'prompt_tokens': 4, 'completion_tokens': 3, 'total_tokens': 7,
                          'completion_tokens_details': {'reasoning_tokens': 3}}})

        settings = APIConfig(endpoint='https://example.test/v1', model='alias',
                             options={'max_completion_tokens': 32}, truncation_retry_tokens=128)
        with patch.dict(os.environ, {'CUSTOM_LLM_KEY': 'super-secret'}):
            backend = LLMBackend(settings, 'CUSTOM_LLM_KEY')
        backend.client.close()
        backend.client = OpenAI(base_url=settings.endpoint, api_key='super-secret',
                                http_client=httpx.Client(transport=httpx.MockTransport(transport)))
        self.addCleanup(backend.close)
        backend.resolve()
        X = pd.DataFrame({'signal': [2, 3]})
        with tempfile.TemporaryDirectory() as tmp:
            model = LLMClassifier(backend, cache_dir=tmp, concurrency=1).fit(X, ['a', 'b'])
            result = model.predict_result(X)
            self.assertEqual(seen, [(0, 32), (2, 32), (2, 128), (3, 32)])
            self.assertEqual(result.predictions, ['a', None])
            self.assertEqual(result.statistics['prediction_requests'], 3)
            self.assertEqual(result.statistics['tokens']['reasoning_tokens'], 9)
            self.assertEqual(result.records[0]['attempts'][0]['finish_reason'], 'length')
            failed = result.failures[0]['response']
            self.assertEqual((failed['request_id'], failed['finish_reason']), ('req-4', 'stop'))
            self.assertEqual(failed['usage']['reasoning_tokens'], 3)
            self.assertEqual(failed['refusal'], 'Refused. Key: [REDACTED]')
            self.assertEqual(model.predict_result(X).statistics['prediction_requests'], 1)

    def test_responses_wire_fields_and_local_json_mode(self):
        try:
            import httpx
            from openai import OpenAI
        except ImportError:
            self.skipTest('Install the llm extra for SDK transport checks')
        from jev_tabular.backends import create_backend

        def transport(request):
            body = json.loads(request.content)
            self.assertEqual(request.url.path, '/v1/responses')
            self.assertEqual(body['reasoning'], {'effort': 'low'})
            self.assertEqual(body['max_output_tokens'], 128)
            self.assertEqual(body['text']['format'], {'type': 'json_object'})
            self.assertFalse(body['store'])
            return httpx.Response(200, json={'id': 'resp-test', 'model': 'local-model', 'status': 'completed',
                'output': [{'type': 'message', 'role': 'assistant', 'content': [
                    {'type': 'output_text', 'text': '{"choice":"class_1"}'}]}],
                'usage': {'input_tokens': 4, 'output_tokens': 1, 'total_tokens': 5,
                          'input_tokens_details': {'cached_tokens': 2},
                          'output_tokens_details': {'reasoning_tokens': 0}}})

        with patch.dict(os.environ, {}, clear=True):
            config = Config(model_type='llm', api=APIConfig(
                endpoint='http://127.0.0.1:8000/v1', deployment='local', protocol='responses',
                model='local-model', response_format='json_object',
                options={'reasoning_effort': 'low', 'max_completion_tokens': 128}))
            self.assertEqual(config.credential_env, 'LOCAL_LLM_API_KEY')
            backend = create_backend(config)
        backend.client.close()
        backend.client = OpenAI(base_url=config.api.endpoint, api_key='local',
                                http_client=httpx.Client(transport=httpx.MockTransport(transport)))
        self.addCleanup(backend.close)
        self.assertEqual(backend.check()['usage']['cached_input_tokens'], 2)
        X = pd.DataFrame({'signal': ['界' * 128, 'x']})
        model = LLMClassifier(backend).fit(X, ['a', 'b'])
        request = model.request(X.iloc[0])
        utf8_bytes = len(json.dumps(request, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
        backend.max_input_tokens = math.ceil(utf8_bytes / 4)
        self.assertEqual(backend.predict(request)['choice'], 'class_1')
        backend.max_input_tokens -= 1
        with self.assertRaisesRegex(ValueError, 'exceeds max_input_tokens'):
            backend.predict(request)

    def test_real_sdk_retry_parsing_and_safe_errors(self):
        try:
            import httpx
            from openai import OpenAI
        except ImportError:
            self.skipTest('Install the llm extra for SDK transport checks')
        attempts = []
        returned_model = 'concrete-returned-model'

        def transport(request):
            attempts.append(json.loads(request.content))
            if len(attempts) == 1:
                return httpx.Response(429, json={'error': {'message': 'retry'}})
            return httpx.Response(200, json={
                'id': 'test-request', 'object': 'chat.completion', 'created': 0,
                'model': returned_model,
                'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': json.dumps({
                    'choice': 'class_1', 'ranked_classes': ['class_1', 'class_0'],
                    'class_scores': {'class_0': 118, 'class_1': 91}})}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 4, 'completion_tokens': 2, 'total_tokens': 6,
                          'completion_tokens_details': {'reasoning_tokens': 1},
                          'prompt_tokens_details': {'cached_tokens': 2}}})

        options = {'reasoning_effort': 'low', 'max_completion_tokens': 2048, 'service_tier': 'default'}
        with patch.dict(os.environ, {'CUSTOM_LLM_KEY': 'super-secret'}):
            backend = LLMBackend(APIConfig(endpoint='https://example.test/v1',
                                           model='alias', retries=1, options=options), 'CUSTOM_LLM_KEY')
        self.assertEqual(backend.client.max_retries, 1)
        backend.client.close()
        backend.client = OpenAI(base_url='https://example.test/v1', api_key='super-secret',
                                max_retries=1,
                                http_client=httpx.Client(transport=httpx.MockTransport(transport)))
        self.addCleanup(backend.close)
        response = backend.check()
        self.assertEqual(response['choice'], 'class_1')
        self.assertEqual(response['ranked_classes'], ['class_1', 'class_0'])
        self.assertEqual(response['class_scores'], {'class_0': None, 'class_1': 91})
        self.assertEqual(response['usage'], {'input_tokens': 4, 'output_tokens': 2,
                                             'reasoning_tokens': 1, 'cached_input_tokens': 2})
        self.assertEqual(backend.resolve(), response)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(backend.identity['requested_model'], 'alias')
        self.assertEqual(backend.identity['model'], 'concrete-returned-model')
        self.assertEqual({key: attempts[0][key] for key in options}, options)
        self.assertTrue(attempts[0]['response_format']['json_schema']['strict'])
        for key in ('temperature', 'top_p', 'logprobs', 'top_logprobs'):
            self.assertNotIn(key, attempts[0])
        cache = PredictionCache('unused')
        low = cache.path(attempts[0], backend.identity)
        backend.settings.options = {**options, 'reasoning_effort': 'high'}
        self.assertNotEqual(low, cache.path(attempts[0], backend.identity))

        with tempfile.TemporaryDirectory() as tmp:
            X = pd.DataFrame({'signal': [0, 1]})
            processor = LLMClassifier(backend, cache_dir=tmp).fit(X, ['off', 'on'])
            result = processor.predict_result(X)
            cached = PredictionCache(tmp).get(processor.request(X.iloc[0]), backend.identity)
            self.assertEqual(cached['raw_auxiliary']['class_scores']['class_0'], 118)
            self.assertNotIn('raw_auxiliary', result.records[0])
            self.assertEqual([item['model'] for item in attempts], ['alias'] * 2 + [returned_model] * 2)
            self.assertEqual(result.statistics['tokens']['reasoning_tokens'], 2)
            self.assertEqual(result.statistics['tokens']['cached_input_tokens'], 4)
            returned_model = 'changed-model'
            with self.assertRaisesRegex(BackendError, 'model changed') as caught:
                backend.predict(processor.request(X.iloc[0]))
            self.assertTrue(blocks_run(caught.exception))

        backend.client.close()
        for status in (400, 401, 404):
            with self.subTest(status=status):
                backend.resolution_record = None
                with OpenAI(base_url='https://example.test/v1', api_key='super-secret', max_retries=0,
                            http_client=httpx.Client(transport=httpx.MockTransport(
                                lambda request, status=status: httpx.Response(status, json={'error': {
                                    'message': 'Unsupported setting from key super-secret',
                                    'code': 'unsupported_value', 'param': 'reasoning_effort',
                                    'raw_request': 'private payload'}})))) as client:
                    backend.client = client
                    with self.assertRaises(BackendError) as caught:
                        backend.check()
                    self.assertEqual(caught.exception.status, status)
                    self.assertTrue(blocks_run(caught.exception))
                    details = error_details(caught.exception)
                    self.assertEqual(details['code'], 'unsupported_value')
                    self.assertIn('Unsupported setting', details['message'])
                    self.assertNotIn('super-secret', json.dumps(details))
                    self.assertNotIn('private payload', json.dumps(details))

    @unittest.skipUnless(installed('openai'), 'Install the llm extra for SDK transport checks')
    def test_proxy_can_send_alias_and_still_check_the_snapshot(self):
        settings = APIConfig(endpoint='https://example.test/v1', model='proxy-alias', pin_model_snapshot=False)
        with patch.dict(os.environ, {'CUSTOM_LLM_KEY': 'fixture-key'}):
            backend = LLMBackend(settings, 'CUSTOM_LLM_KEY')
        self.addCleanup(backend.close)
        response = ({'model': 'resolved-snapshot'}, '{"choice":"class_0"}')
        with patch.object(backend, '_chat', return_value=response) as chat:
            backend.resolve(model='resolved-snapshot')
            X = pd.DataFrame({'signal': [0, 1]})
            processor = LLMClassifier(backend).fit(X, ['off', 'on'])
            request = processor.request(X.iloc[0])
            self.assertEqual(backend.predict(request)['choice'], 'class_0')
            self.assertEqual(backend.identity['model'], 'resolved-snapshot')
            self.assertEqual([call.args[0] for call in chat.call_args_list], ['proxy-alias'] * 2)
            chat.return_value = ({'model': 'different-snapshot'}, response[1])
            with self.assertRaisesRegex(BackendError, 'model changed'):
                backend.predict(request)

    def test_openai_astra_rejects_unsupported_reasoning_effort(self):
        api = APIConfig(endpoint='https://api.openai.com/v1', model='gpt-6.2-astra')
        for effort in ('none', 'minimal'):
            with self.subTest(effort=effort):
                settings = replace(api, options={'reasoning_effort': effort})
                with self.assertRaisesRegex(ValueError, 'low or higher'):
                    Config(model_type='llm', api=settings)
                Config(model_type='llm', api=replace(settings, endpoint='https://proxy.example.test/v1'))
        Config(model_type='llm', api=replace(api, options={'reasoning_effort': 'low'}))

    @unittest.skipUnless(installed('tabarena'), 'Install tabarena extra for pinned metadata')
    def test_core_roster_matches_pinned_metadata(self):
        from collections import Counter

        paths = sorted(Path('configs').glob('llm-*-subset-23.yaml'))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(path=str(path)):
                config = load_config(path)
                jobs = discover(config.selection)
                self.assertEqual(Counter(job.problem_type for job in jobs),
                                 {'binary': 10, 'multiclass': 6, 'regression': 7})
                self.assertEqual({job.split for job in jobs}, {'r0f0'})
                self.assertEqual(len(discover(replace(config.selection, splits=[]))), 396)

    def test_regression_schema_and_numeric_validation(self):
        X = pd.DataFrame({'signal': [0, 1]})
        processor = LLMRegressor(FakeLLM()).fit(X, [-2, 1])
        request = processor.request(X.iloc[0])
        schema = request['response_format']['json_schema']['schema']
        self.assertEqual(list(schema['properties']), ['value', 'lower_bound', 'upper_bound'])
        self.assertEqual(list(schema['properties'].values()), [{'type': 'number'}] * 3)
        context = json.loads(request['messages'][1]['content'])
        self.assertEqual(context['training_target_range'], [-2, 1])
        self.assertEqual(context['regression_policy']['version'], 'llm-regression-json-v3')
        self.assertEqual(context['regression_policy']['interval_level'], 0.8)
        self.assertNotIn('jev_mapping', context['regression_policy'])
        self.assertEqual(list(context)[-1], 'features')
        self.assertEqual(processor.parse({'value': 1000.5}), 1000.5)
        for value in (True, None, float('inf'), float('nan'), 10 ** 400, '1000.5'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                processor.parse({'value': value})

    def test_llm_dry_run_and_config_need_no_client_or_key(self):
        import contextlib
        import io

        from jev_tabular.cli import main
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / 'llm.yaml'
            config.write_text('model_type: llm\ncredential_env: CUSTOM_TEST_KEY\n'
                              'api: {endpoint: https://example.test/v1, model: test-model}\n')
            with (patch('jev_tabular.backends.create_backend', side_effect=AssertionError('Network')),
                  patch('jev_tabular.tasks.discover', return_value=discover(Selection(), fixture_collection())),
                  contextlib.redirect_stdout(io.StringIO()) as output):
                self.assertEqual(main(['run', '--config', str(config), '--dry-run', '--max-rows', '1']), 0)
            report = json.loads(output.getvalue())
            self.assertEqual(report['model_resolution_requests'], 1)
            self.assertEqual(report['prediction_rows_upper_bound'], len(report['jobs']))
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(['check-config', '--config', str(config), '--few-shot-examples', '16',
                                       '--few-shot-strategy', 'stratified-v1', '--few-shot-seed', '31']), 0)
            settings = json.loads(output.getvalue())['configuration']
            self.assertEqual((settings['few_shot_examples'], settings['few_shot_strategy'],
                              settings['few_shot_seed']), (16, 'stratified-v1', 31))

    def test_invalid_few_shot_settings(self):
        for name, value in [('few_shot_examples', -1), ('few_shot_examples', True),
                            ('few_shot_strategy', 'unknown'), ('few_shot_seed', -1), ('few_shot_seed', True)]:
            options = {name: value}
            with self.subTest(options=options):
                with self.assertRaisesRegex(ValueError, name):
                    Config(model_type='llm', **options)
                with self.assertRaisesRegex(ValueError, name):
                    LLMClassifier(FakeLLM(), **options)

    def test_fenced_json_responses_are_parsed_without_changing_requests(self):
        from jev_tabular.backends.llm import parse_json_object

        self.assertEqual(parse_json_object('{"choice":"class_0"}'), {'choice': 'class_0'})
        self.assertEqual(parse_json_object('```json\n{"choice":"class_1"}\n```'), {'choice': 'class_1'})
        self.assertEqual(parse_json_object('Result:\n```json\n{"value": 42}\n```'), {'value': 42.0})
        self.assertIsNone(parse_json_object('```json\n{"a":1}\n```\n```json\n{"b":2}\n```'))
        self.assertIsNone(parse_json_object('plain prose'))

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
