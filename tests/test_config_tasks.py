import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from jev_tabular.cli import main
from jev_tabular.config import APIConfig, Config, Selection, load_config
from jev_tabular.tasks import discover


def fixture_collection():
    result = []
    for name, problem, n in [("a", "binary", 2), ("b", "multiclass", 3), ("c", "regression", 1)]:
        splits = {f"r0f{i}": NS(split_index=f"r0f{i}", fold=i, repeat=0, num_instances_test=n) for i in range(2)}
        result.append(NS(tabarena_task_name=name, problem_type=problem, task_id_str=name,
                         eval_metric="log_loss", splits_metadata=splits))
    return result


class ConfigTaskTests(unittest.TestCase):
    def test_jev_example_configs_load(self):
        for path in ("configs/smoke.yaml", "configs/full.yaml"):
            with self.subTest(path=path):
                load_config(path)

    def test_invalid_settings(self):
        for kwargs in ({"endpoint": "http://example.test"}, {"endpoint": "https://key@example.test"},
                       {"endpoint": "https://example.test?token=secret"}, {"timeout": 0},
                       {"retries": -1}, {"model": ""}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                APIConfig(**kwargs)
        for kwargs in ({"batch_size": 51}, {"max_input_tokens": 64001}, {"max_question_tokens": 32001},
                       {"max_input_tokens": True}, {"max_input_tokens": 100, "max_question_tokens": 101},
                       {"batch_size": 0}, {"batch_size": True}, {"concurrency": 0}, {"instructions": []}, {"label_descriptions": {"x": "bad"}}):
            with self.assertRaises(ValueError):
                Config(**kwargs)
        with self.assertRaises(ValueError):
            Selection(splits=["0"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            path.write_text("api: {api_key: secret}")
            with self.assertRaises(TypeError):
                load_config(path)

    def test_discovery_filters_and_all_splits(self):
        jobs = discover(Selection(), fixture_collection())
        self.assertEqual(len(jobs), 6)
        self.assertEqual({j.problem_type for j in jobs}, {"binary", "multiclass", "regression"})
        small = discover(Selection(splits=["r0f0"], max_datasets=1), fixture_collection())
        self.assertEqual([(j.dataset, j.split) for j in small], [("c", "r0f0")])
        chosen = discover(Selection(datasets=["b"]), fixture_collection())
        self.assertEqual(len(chosen), 2)
        with self.assertRaises(ValueError):
            discover(Selection(datasets=["c"], problem_types=["binary", "multiclass"]), fixture_collection())

    def test_local_preflight_and_dryrun_never_create_sdk_client(self):
        with patch("jev_tabular.tasks.discover", return_value=discover(Selection(), fixture_collection())), \
             patch.dict("os.environ", {"TYPESAFE_API_KEY": "TOP-SECRET"}), \
             contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["check-config"]), 0)
            self.assertEqual(main(["run", "--dry-run", "--output-dir", "/tmp/jev-test-dryrun-unused"]), 0)
            self.assertNotIn("TOP-SECRET", out.getvalue())
            self.assertIn('"prediction_rows_upper_bound": 12', out.getvalue())

    def test_cli_runtime_overrides_and_yaml_preservation(self):
        path = Path('configs/tfm/h2o-lightning-4b-gguf-8gb-local.yaml')
        original = path.read_text()
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = main(['check-config', '--config', str(path), '--batch-size', '8',
                         '--concurrency', '2', '--max-input-tokens', '3500',
                         '--max-question-tokens', '3000', '--timeout', '180',
                         '--retries', '0', '--cache-dir', 'cache/cli-test'])
        import json
        effective = json.loads(out.getvalue())['configuration']
        self.assertEqual(code, 0)
        self.assertEqual(effective['batch_size'], 8)
        self.assertEqual(effective['concurrency'], 2)
        self.assertEqual(effective['max_input_tokens'], 3500)
        self.assertEqual(effective['max_question_tokens'], 3000)
        self.assertEqual(effective['api']['timeout'], 180)
        self.assertEqual(effective['api']['retries'], 0)
        self.assertEqual(effective['cache_dir'], 'cache/cli-test')
        self.assertEqual(effective['api']['options'], load_config(path).api.options)
        self.assertEqual(path.read_text(), original)

    def test_cli_override_validation_before_network(self):
        for flags in (['--batch-size', '0'], ['--concurrency', '0'],
                      ['--max-input-tokens', '3500', '--max-question-tokens', '4000'],
                      ['--timeout', 'nan'], ['--retries', '-1'], ['--cache-dir', ''],
                      ['--batch-size', '8', '--config', 'configs/llm-smoke.yaml']):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), \
                 patch('jev_tabular.backends.create_backend') as backend:
                self.assertEqual(main(['run', *flags]), 2)
                backend.assert_not_called()

    def test_hl_agent(self):
        import json
        from dataclasses import replace

        from jev_tabular.backends import processing_signature
        from jev_tabular.storage import digest

        cfg = Config(model_type="hl-agent")
        self.assertEqual(cfg.experiment_protocol, "hl-agent-v1")
        self.assertEqual(cfg.agent.docker_image, "jev-hl-agent:v1")
        self.assertEqual(cfg.agent.max_turns, 32)
        self.assertEqual(cfg.agent.max_wall_seconds, 900)
        self.assertEqual(cfg.agent.tool_timeout_seconds, 180)
        self.assertEqual(cfg.agent.hl_candidate_concurrency, 2)
        self.assertEqual(cfg.agent.memory, "6g")
        neon_cfg = load_config("configs/hl-agent-gemini-4-neon-subset-23.yaml")
        self.assertEqual(neon_cfg.agent.max_wall_seconds, 1800)
        replace(cfg, agent=replace(cfg.agent, hl_rounds=0, cv_folds=3))
        for field, value in (("hl_rounds", -1), ("hl_candidates_per_round", 0), ("hl_candidate_concurrency", 0)):
            with self.assertRaises(ValueError):
                replace(cfg, agent=replace(cfg.agent, **{field: value}))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            for kind in ("tree-agent", "rule-agent"):
                path.write_text(f"model_type: {kind}\nagent: {{hl_rounds: 1}}")
                with self.assertRaisesRegex(ValueError, "require model_type"):
                    load_config(path)
        with tempfile.TemporaryDirectory() as tmp:
            for path in Path("configs").glob("hl-agent*.yaml"):
                with patch("jev_tabular.tasks.discover", return_value=[]), \
                     contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(
                        main(["run", "--dry-run", "--config", str(path), "--output-dir", str(Path(tmp) / path.stem)]),
                        0,
                    )
                    self.assertEqual(json.loads(out.getvalue())["episodes_per_job"], 3 if "smoke" in path.name else 9)
        # Canonical hashes from the pre-HL smoke configurations and signatures.
        with patch("jev_tabular.backends.tree_agent.docker_sandbox.image_id", return_value="fixed"):
            hl_c2 = processing_signature(replace(cfg, agent=replace(cfg.agent, hl_candidate_concurrency=2)))
            hl_c4 = processing_signature(replace(cfg, agent=replace(cfg.agent, hl_candidate_concurrency=4)))
            self.assertEqual(hl_c2, hl_c4)
            self.assertNotIn("hl_candidate_concurrency", hl_c2["agent"])
            for name, expected in {
                "tree": "fae5997b45d676cb79b6c312c90042740af65b3c860ab0c1ce910fa4751d6c7b",
                "rule": "5589f4145f5650a302f5acc57de38c2ae0e600206501d3b9ed9c851c4de0a50f",
            }.items():
                cfg = load_config(f"configs/{name}-agent-smoke.yaml")
                self.assertEqual(digest(processing_signature(cfg)), expected)
