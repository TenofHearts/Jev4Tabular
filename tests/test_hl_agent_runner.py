import json
import os
from types import SimpleNamespace

import pandas as pd
import pytest

from jev_tabular.config import load_config
from jev_tabular.runner import run
from jev_tabular.runs import job_directory
from jev_tabular.tasks import Job, discover

POLICY = """import numpy as np
class Model:
    def fit(self,X,y):
        self.mean=y.mean() if y.dtype.kind=='f' else 0
        self.classes_,counts=np.unique(y,return_counts=True)
        self.p=counts/counts.sum()
    def predict(self,X):
        return np.full(len(X),self.mean)
    def predict_proba(self,X):
        return np.tile(self.p,(len(X),1))
make=Model
"""


class Script:
    identity = {"model": "gpt-6-astra"}  # noqa: RUF012
    max_input_tokens = 60000
    settings = SimpleNamespace(protocol="chat_completions")

    def turn(self, history, tools, timeout):
        i = sum(m.get("role") == "tool" for m in history)
        if i:
            last = json.loads(history[-1]["content"])
            assert last["success"], last
            if i == 1:
                assert json.loads(last["result"]) == {"done": True}
        code = f"""from pathlib import Path
assert not Path('/test_data').exists()
assert sorted(p.name for p in Path('/data').iterdir())==['X_train.parquet','task_meta.json','y_train.parquet']
Path('policy.py').write_text({POLICY!r})
Path('ideas.md').write_text('prior')
"""
        name, args = [
            ("run_python", {"code": code}),
            ("evaluate_policy", {"name": "prior", "factory": "policy:make"}),
            (
                "submit_model",
                {"trial": "starter" if "/start/" in history[1]["content"] else "t_001"},
            ),
        ][i]
        return [(str(i), name, json.dumps(args))], {"usage": {"input_tokens": 3}}


@pytest.mark.skipif(not os.getenv("JEV_DOCKER_TEST"), reason="requires Docker and TabArena")
def test_diabetes(tmp_path):
    config = load_config("configs/hl-agent-smoke.yaml")
    config.output_dir = str(tmp_path)
    jobs = discover(config.selection)

    class FailExtended(Script):
        def turn(self, history, tools, timeout):
            if "Before spending half" in history[1]["content"]:
                raise TimeoutError
            return super().turn(history, tools, timeout)

    _, summary = run(config, jobs, FailExtended())
    assert summary["status"] == "complete", summary["failed"]
    root = job_directory(tmp_path, jobs[0])
    audit = json.loads((root / "container_audit.json").read_text())
    assert [a["inputs"] for a in audit] == [
        ["/data"],
        ["/data", "/start"],
        ["/data", "/start"],
        ["/test_data", "/submission"],
    ]
    assert all(a["removed"] for a in audit)
    result = json.loads((root / "result.json").read_text())
    assert result["tournament"]["winner"] == "round_1/cand_0"
    before = result["tournament"]["stages"][1]["candidates"]
    assert "error" in before[1]
    # A completed job remains final even when a sibling candidate failed.
    marker = root / "result.json"
    saved = marker.read_bytes()
    for _ in range(2):
        _, summary = run(config, jobs, None, resume=True)
        assert len(summary["reused"]) == 1
        assert marker.read_bytes() == saved

    # Simulate interruption before the job completion marker was written.
    marker.unlink()
    _, summary = run(config, jobs, Script(), resume=True)
    assert summary["status"] == "complete" and not summary["reused"]
    result = json.loads((root / "result.json").read_text())
    after = result["tournament"]["stages"][1]["candidates"]
    assert before[0] == after[0]
    assert "error" not in after[1] and before[1]["attempt"] != after[1]["attempt"]
    assert result["tokens"]["input_tokens"] == 27
    assert pd.read_csv(tmp_path / "results.csv").metric.tolist() == ["roc_auc"]
    assert len(run(config, jobs, None, resume=True)[1]["reused"]) == 1


@pytest.mark.skipif(not os.getenv("JEV_DOCKER_TEST"), reason="requires Docker")
@pytest.mark.parametrize(
    ("problem", "metric"), [("multiclass", "log_loss"), ("regression", "rmse")]
)
def test_seed_only(tmp_path, problem, metric):
    config = load_config("configs/hl-agent-smoke.yaml")
    config.agent.hl_rounds = 0
    config.agent.cv_folds = 3
    config.output_dir = str(tmp_path)
    X = pd.DataFrame({"value": range(36), "cat": ["x", "y", None] * 12})
    y = pd.Series(
        ["a", "b", "c"] * 12 if problem == "multiclass" else [float(i) for i in range(36)]
    )
    task = SimpleNamespace(
        problem_type=problem,
        eval_metric=metric,
        get_validation_metadata=dict,
        get_train_test_split=lambda **kw: (X[:30], y[:30], X[30:], y[30:]),
    )
    job = Job("synthetic", "123", "r0f0", 0, 0, 6, problem, metric, None)
    _, summary = run(config, [job], Script(), task_loader=lambda j: task)
    assert summary["status"] == "complete", summary["failed"]
    result = json.loads((job_directory(tmp_path, job) / "result.json").read_text())
    assert result["metrics"]["metric"] == metric
    assert result["evaluated_rows"] == 6
    assert result["tournament"]["winner"] == "seed/seed"
