"""Regression contracts, real SDK transport, scoring, and harness recovery."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from typing import ClassVar
from unittest.mock import patch

import numpy as np
import pandas as pd
from test_config_tasks import fixture_collection
from test_installed_integrations import installed

from jev_tabular.backends.jev.regressor import JevRegressor
from jev_tabular.backends.llm import LLMSystemModel
from jev_tabular.config import Config, Selection
from jev_tabular.data import sample_test_rows
from jev_tabular.evaluation import evaluate, regression_metrics
from jev_tabular.regression import parse_numeric
from jev_tabular.runner import run
from jev_tabular.tasks import Job, discover


class RegressionBackend:
    identity: ClassVar[dict] = {'model': 'jev-2026-10-01', 'endpoint': 'https://api.typesafe.ai'}

    def __init__(self, llm=False):
        self.calls = []
        self.llm = llm
        self.broken = False
        self.interrupt = False

    def predict(self, request):
        self.calls.append(request)
        if self.interrupt and len(self.calls) == 2:
            raise KeyboardInterrupt()
        if self.broken and len(self.calls) == 1:
            return {**self.identity, 'choice': 'prose', 'score': True}
        if self.llm and 'numeric target' in request['messages'][0]['content']:
            return {**self.identity, 'value': 2.5}
        return {**self.identity, 'choice': 'class_0',
                'score': 5.625, 'probabilities': {'class_0': 0.8, 'class_1': 0.2}}

    def predict_batch(self, requests):
        return {'answers': [self.predict(r) for r in requests], 'usage': {'input_tokens': 10}}


class RegressionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.X = pd.DataFrame({'original feature': [1, 2]}, index=[8, 3])

    def processor(self, cls=JevRegressor, backend=None, **kwargs):
        return cls(backend or RegressionBackend(), cache_dir=self.tmp.name,
                   target_name='price', concurrency=1, **kwargs).fit(self.X, [-10., 10.])

    def test_selection(self):
        tasks = fixture_collection()
        self.assertEqual({j.problem_type for j in discover(Selection(), tasks)},
                         {'binary', 'multiclass', 'regression'})
        self.assertEqual({j.dataset for j in discover(Selection(problem_types=['regression']), tasks)}, {'c'})
        self.assertEqual({j.dataset for j in discover(Selection(datasets=['c']), tasks)}, {'c'})
        self.assertEqual({j.dataset for j in discover(Selection(max_datasets=1), tasks)}, {'c'})
        with self.assertRaises(ValueError):
            Selection(problem_types=['unknown'])

    def test_anchors_fractional_mapping_and_validation(self):
        processor = self.processor()
        request = processor.request(self.X.iloc[0])
        self.assertEqual(request['question']['criteria'],
                         [{'target_value': float(v)} for v in np.linspace(-10, 10, 10)])
        self.assertEqual(request['state']['features'], {'original feature': 1})
        for score, expected in [(0, -10), (9, 10), (5.625, 2.5)]:
            self.assertEqual(processor._validate({'model': processor.backend.identity['model'], 'score': score}), expected)
        for score in [True, None, '3', -1, 9.01, 10, 20, 21, float('nan'), float('inf')]:
            with self.subTest(score=score), self.assertRaises(ValueError):
                processor._validate({'model': processor.backend.identity['model'], 'score': score})
        for targets in [[True, False], ['1', '2'], [1, None], [1, np.nan], [1, np.inf]]:
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                processor.fit(self.X, targets)

    def test_numeric_parser(self):
        for text, value in [(' -3.2e+2 ', -320), ('.5', .5), ('+2', 2), ('1.', 1)]:
            self.assertEqual(parse_numeric(text), value)
        for text in ['true', True, 1, 'NaN', 'Infinity', '-inf', '1e999', 'value: 2', '2 units', '1 2', '', '0x12']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_numeric(text)

    def test_median_normalized_mae_and_interval_diagnostics(self):
        y = np.array([0., 2., 20.])
        metrics = regression_metrics(y, np.full(3, np.median(y)),
                                     {'lower_bound': [-1, 3, None], 'upper_bound': [0, 5, 22]})
        self.assertAlmostEqual(metrics['nmae'], 1)
        self.assertAlmostEqual(regression_metrics(y, np.full(3, y.mean()))['nrmse'], 1)
        self.assertEqual(metrics['interval_coverage'], 0.5)
        self.assertAlmostEqual(metrics['normalized_interval_width'], 1.5 / y.std())
        self.assertAlmostEqual(metrics['interval_valid_rate'], 2 / 3)
        metrics = regression_metrics(y, y, {'lower_bound': [2, 3, 21], 'upper_bound': [1, 2, 20]})
        self.assertIsNone(metrics['interval_coverage'])
        self.assertIsNone(metrics['normalized_interval_width'])
        self.assertEqual(metrics['interval_valid_rate'], 0.0)

    def test_regression_cap_spans_quantile_strata(self):
        y = pd.Series(np.arange(99, -1, -1), index=range(500, 600))
        X = pd.DataFrame({'value': y.to_numpy()}, index=y.index)
        sample, targets = sample_test_rows(X, y, 10, 'regression')
        self.assertEqual(sorted(targets // 10), list(range(10)))
        pd.testing.assert_index_equal(sample.index, targets.index)

    def test_constant_and_numeric_artifacts(self):
        backend = RegressionBackend()
        processor = self.processor(backend=backend).fit(self.X, [7, 7])
        result = processor.predict_result(self.X)
        self.assertEqual(result.predictions, [7, 7])
        self.assertEqual(backend.calls, [])
        self.assertEqual(result.statistics['prediction_requests'], 0)
        payload = result.payload(self.X.index)
        self.assertEqual(payload['classes'], [])
        self.assertEqual(payload['option_to_label'], {})
        self.assertIsNone(payload['probabilities'])

    def test_partial_rows_and_validated_cache_both_layouts(self):
        for batch in [1, 50]:
            with self.subTest(batch=batch), tempfile.TemporaryDirectory() as cache:
                backend = RegressionBackend()
                backend.broken = True
                processor = JevRegressor(backend, batch_size=batch, cache_dir=cache,
                                         concurrency=1, target_name='price').fit(self.X, [-10, 10])
                result = processor.predict_result(self.X)
                self.assertEqual(result.predictions, [None, 2.5])
                self.assertEqual(len(result.failures), 1)
                backend.broken = False
                result = JevRegressor(backend, batch_size=batch, cache_dir=cache,
                                      concurrency=1, target_name='price').fit(self.X, [-10, 10]).predict_result(self.X)
                self.assertEqual(result.predictions, [2.5, 2.5])
                self.assertEqual(len(backend.calls), 3)
                self.assertEqual(result.statistics['cache_hits'], 1)

    @unittest.skipUnless(installed("autogluon"), "Install tabarena extra for official metrics")
    def test_official_metrics(self):
        from autogluon.core.metrics import get_metric

        from jev_tabular.prediction import PredictionResult
        y = pd.Series([-3., 7.])
        predictions = [-2., 5.]
        for metric in ['root_mean_squared_error', 'mean_absolute_error', 'r2']:
            scorer = get_metric(metric, problem_type='regression')
            result = evaluate(NS(problem_type='regression', eval_metric=metric), y,
                              PredictionResult([], {}, predictions))
            self.assertEqual(result['metric'], metric)
            self.assertEqual(result['score'], scorer(y, np.array(predictions)))
            self.assertEqual(result['error'], scorer.error(y, np.array(predictions)))
            self.assertAlmostEqual(result['nrmse'], np.sqrt(2.5) / 5)
            self.assertAlmostEqual(result['nmae'], 0.3)
            self.assertAlmostEqual(result['spearman_rho'], 1)
            self.assertNotIn('accuracy', result)

    def test_real_sdk_score_single_and_batch(self):
        import httpx2
        from typesafe_sdk import TypeSafeClient

        from jev_tabular.backends.jev.api import SDKBackend
        from jev_tabular.config import APIConfig
        sent = []
        def handler(request):
            data = json.loads(request.content)
            sent.append(data)
            # Reproduce the live service limit, which the SDK does not enforce.
            if any(len(question['criteria']) > 10 for question in data['questions'].values()):
                return httpx2.Response(422, json={'detail': 'Score criteria must have at most 10 items'})
            return httpx2.Response(200, headers={'x-typesafe-request-id': 'offline'}, json={'model': RegressionBackend.identity['model'],
                'usage': {'input_tokens': 5, 'output_tokens': 1},
                'answers': {key: {'type': 'score', 'score': 5.625, 'confidence': .9,
                    'legend': {str(i): c for i, c in enumerate(question['criteria'])},
                    'probabilities': {'5': .375, '6': .625}}
                    for key, question in data['questions'].items()}})
        client = TypeSafeClient(api_key='offline', transport=httpx2.MockTransport(handler), compression=False)
        with patch('typesafe_sdk.TypeSafeClient', return_value=client):
            backend = SDKBackend(APIConfig())
        self.addCleanup(backend.close)
        processor = self.processor(backend=backend)
        requests = [processor.request(row) for _, row in self.X.iterrows()]
        self.assertEqual(backend.predict(requests[0])['score'], 5.625)
        self.assertEqual([r['score'] for r in backend.predict_batch(requests)['answers']], [5.625, 5.625])
        self.assertEqual(sent[0]['questions']['target']['type'], 'score')
        self.assertEqual(len(sent[0]['questions']['target']['criteria']), 10)
        self.assertEqual(sent[1]['questions']['row_1']['instructions']['features'], {'original feature': 2})

    @unittest.skipUnless(installed("tabarena") and installed("autogluon"), "Install tabarena extra for harness integration")
    def test_harness_mixed_resume_and_interruption_both_backends(self):
        from tabarena.benchmark.task.metadata import ValidationMetadata

        from jev_tabular.backends.jev.adapter import JevSystemModel
        from jev_tabular.runs import RunError
        for kind, factory in [('jev', JevSystemModel), ('llm', LLMSystemModel)]:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                backend = RegressionBackend(llm=kind == 'llm')
                config = Config(model_type=kind, batch_size=1, concurrency=1,
                                cache_dir=directory+'/cache', output_dir=directory+'/first')
                jobs = [Job('classify', '1', 'r0f0', 0, 0, 2, 'binary', 'accuracy', None),
                        Job('regress', '2', 'r0f0', 0, 0, 2, 'regression', 'root_mean_squared_error', None)]
                def loader(job):
                    y = pd.Series([-10., 10.] if job.problem_type == 'regression' else ['a', 'b'], index=self.X.index)
                    return NS(problem_type=job.problem_type, eval_metric=job.metric,
                        get_train_test_split=lambda **kw: (self.X, y, self.X, y),
                        get_validation_metadata=lambda: ValidationMetadata(target_name='price'))
                kwargs = {'model_factory': factory, 'task_loader': loader}
                # Simulate a legacy completed classification source.
                source, summary = run(config, jobs[:1], backend, **kwargs)
                self.assertEqual(summary['status'], 'complete')
                metadata = json.loads((source/'metadata.json').read_text())
                metadata.pop('regression_policy')
                if kind == 'jev':
                    metadata.pop('processing_signature')
                (source/'metadata.json').write_text(json.dumps(metadata))
                config.output_dir = directory+'/mixed'
                backend.calls.clear()
                backend.interrupt = True
                with self.assertRaises(KeyboardInterrupt):
                    run(config, jobs, backend, resume_paths=[source], **kwargs)
                backend.interrupt = False
                _, summary = run(config, jobs, backend, resume=True, **kwargs)
                self.assertEqual(summary['status'], 'complete')
                self.assertEqual(len(backend.calls), 3)
                rows = list(csv.DictReader((Path(config.output_dir)/'results.csv').read_text().splitlines()))
                self.assertEqual(rows[1]['accuracy'], '')
                calls = len(backend.calls)
                config.output_dir = directory+'/external'
                _, summary = run(config, jobs, backend, resume_paths=[directory+'/mixed'], **kwargs)
                self.assertEqual(len(summary['reused']), 2)
                self.assertEqual(len(backend.calls), calls)
                metadata = json.loads((Path(directory)/'mixed/metadata.json').read_text())
                metadata['regression_policy'] = {'version': 'incompatible'}
                (Path(directory)/'mixed/metadata.json').write_text(json.dumps(metadata))
                with self.assertRaises(RunError):
                    run(config, jobs, backend, resume=True, **kwargs)

    def test_llm_numeric_failures_are_retried_and_predictions_are_unbounded(self):
        from jev_tabular.backends.llm import LLMRegressor
        backend = RegressionBackend(llm=True)
        backend.broken = True
        processor = self.processor(cls=LLMRegressor, backend=backend)
        result = processor.predict_result(self.X)
        self.assertEqual(result.predictions, [None, 2.5])
        self.assertEqual(len(result.failures), 1)
        backend.broken = False
        result = self.processor(cls=LLMRegressor, backend=backend).predict_result(self.X)
        self.assertEqual(result.predictions, [2.5, 2.5])
        self.assertEqual(len(backend.calls), 3)
        self.assertEqual(processor.parse({'value': 1000}), 1000)

    def test_llm_interval_fields_survive_cache_without_validating_the_point_against_them(self):
        from jev_tabular.backends.llm import LLMRegressor

        backend = RegressionBackend(llm=True)
        replies = [{'value': 1000, 'lower_bound': 10, 'upper_bound': 20},
                   {'value': 0, 'lower_bound': float('inf'), 'upper_bound': 5}]
        processor = self.processor(cls=LLMRegressor, backend=backend)
        with patch.object(backend, 'predict', side_effect=replies) as predict:
            result = processor.predict_result(self.X)
            cached = processor.predict_result(self.X)
        self.assertEqual(predict.call_count, 2)
        self.assertEqual(result.predictions, [1000, 0])
        self.assertEqual(result.failures, [])
        payload = result.payload(self.X.index)
        self.assertEqual(payload['lower_bound'], [10, None])
        self.assertEqual(payload['upper_bound'], [20, 5])
        self.assertEqual(result.records[1]['upper_bound'], 5)
        self.assertEqual(cached.payload(self.X.index), payload)

    def test_regression_batch_context_recovery_and_budgets(self):
        class ContextError(Exception):
            status = 400
            body: ClassVar[dict] = {"error": {"code": "max_tokens_exceeded"}}
        class SplittingBackend(RegressionBackend):
            def predict_batch(self, requests):
                if len(requests) > 1:
                    raise ContextError()
                return super().predict_batch(requests)
        backend = SplittingBackend()
        processor = self.processor(backend=backend, batch_size=50)
        result = processor.predict_result(self.X)
        self.assertEqual(result.predictions, [2.5, 2.5])
        self.assertEqual(result.statistics['prediction_requests'], 3)
        self.assertEqual([r['status'] for r in result.batch_records], ['split', 'received', 'received'])

    def test_previous_regression_policy_cache_is_not_reused(self):
        import copy

        processor = self.processor(batch_size=1)
        request = processor.request(self.X.iloc[0])
        previous = copy.deepcopy(request)
        previous['regression_policy'] = {
            'version': 'regression-v1', 'anchors': 21,
            'jev_mapping': 'expected_level_0_to_20_linear_training_range',
            'llm_parsing': 'complete_finite_decimal_v1'}
        # Even an otherwise identical request must have a distinct policy identity.
        processor.cache.put(previous, processor.backend.identity,
                            {'model': processor.backend.identity['model'], 'score': 0})
        self.assertEqual(request['regression_policy']['version'], 'regression-v2')
        self.assertIsNone(processor.cache.get(request, processor.backend.identity))
        result = processor.predict_result(self.X)
        self.assertEqual(result.predictions, [2.5, 2.5])
        self.assertEqual(result.statistics['cache_hits'], 0)
