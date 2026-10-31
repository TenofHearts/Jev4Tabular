import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import pandas as pd
from test_classifier import FakeBackend

from jev_tabular.backends.jev.benchmark import benchmark_batches
from jev_tabular.config import Config
from jev_tabular.tasks import Job


class BenchmarkTests(unittest.TestCase):
    def test_same_full_split_fresh_calls_and_only_complete_trials_select_winner(self):
        class Backend(FakeBackend):
            missing = False
            def resolve(self):
                return {}
            def predict_batch(self, requests):
                self.calls.append(requests)
                answers = [super(Backend, self).predict(request) for request in requests]
                if self.missing:
                    answers[0] = None
                return {'answers': answers, 'usage': {'input_tokens': 10, 'output_tokens': 2},
                        'request_id': 'batch-test', 'model': self.identity['model']}
        X = pd.DataFrame({'x': range(51)})
        y = pd.Series([0, 1] * 25 + [0])
        task = NS(get_train_test_split=lambda **kw: (X, y, X, y),
                  get_validation_metadata=lambda: NS(get_target_name=lambda: 'outcome'))
        job = Job('fixture', '1', 'r0f0', 0, 0, 51, 'binary', 'roc_auc', None)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            config = Config(output_dir=tmp, concurrency=2)
            backend = Backend()
            kwargs = {'task_loader': lambda _: task, 'scorer': lambda *args: {'score': 0.5}}
            root, report = benchmark_batches(config, job, backend, **kwargs)
            self.assertEqual(report['status'], 'complete')
            self.assertEqual(len(report['trials']), 6)
            self.assertEqual([t['http_calls'] for t in report['trials']], [6, 2, 2, 6, 6, 2])
            self.assertTrue(all(t['successful_rows'] == 51 for t in report['trials']))
            self.assertEqual(str(report['selected_batch_size']), min(report['median_seconds'], key=report['median_seconds'].get))
            self.assertEqual(len(list(root.glob('*responses.json'))), 6)
            saved = json.loads((root / 'trial-1-batch-10-responses.json').read_text())
            self.assertIn('probabilities', saved[0]['response']['answers'][0])
            backend.missing = True
            config.output_dir = str(Path(tmp) / 'incomplete')
            _, report = benchmark_batches(config, job, backend, **kwargs)
            self.assertEqual(report['status'], 'incomplete')
            self.assertIsNone(report['selected_batch_size'])
