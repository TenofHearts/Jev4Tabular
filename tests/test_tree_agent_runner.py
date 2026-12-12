import json
import os
from types import SimpleNamespace

import pandas as pd
import pytest

from jev_tabular.config import load_config
from jev_tabular.runner import run
from jev_tabular.runs import job_directory
from jev_tabular.tasks import Job


class Script:
    identity = {"model": "gpt-6-astra"}  # noqa: RUF012
    max_input_tokens = 60000
    settings = SimpleNamespace(protocol="chat_completions")

    def turn(self, history, tools, timeout):
        for token in ("secret_dataset", "837391"):
            assert token not in json.dumps(history)
        i = sum(m.get("role") == "tool" for m in history)
        if i:
            last = json.loads(history[-1]["content"])
            assert last["success"], last
        name, args = [
            ("inspect_dataset", {}),
            ("train_tree_model", {"family": "dt", "params": {"max_depth": 2}}),
            ("export_to_editable_tree", {"handle": "m_001"}),
            (
                "edit_tree_weights",
                {"handle": "e_001", "edits": [{"op": "set_tree_weights", "temperature": 1.1}]},
            ),
            (
                "run_python",
                {
                    "code": """from pathlib import Path
assert not Path("marker").exists()
Path("marker").touch()
assert sorted(p.name for p in Path("/data").iterdir())==["X_train.parquet","task_meta.json","y_train.parquet"]
assert not Path("/test_data").exists()
"""
                },
            ),
            ("submit_model", {"handle": "e_002"}),
        ][i]
        return [(str(i), name, json.dumps(args))], {"usage": {"input_tokens": 3}}


@pytest.mark.skipif(not os.getenv("JEV_DOCKER_TEST"), reason="opt-in Docker test")
def test_separate_containers_and_resume(tmp_path):
    config = load_config("configs/tree-agent-smoke.yaml")
    config.output_dir = str(tmp_path)
    jobs = [
        Job(f"secret_dataset{i}", str(837391 + i), "r0f0", 0, 0, 4, "binary", "roc_auc", None)
        for i in range(2)
    ]
    X = pd.DataFrame({"a": [1, 2, 3, 4] * 10, "b": ["a", "b", None, "a"] * 10})
    y = pd.Series(["off", "on"] * 20, name="outcome")
    task = SimpleNamespace(
        problem_type="binary",
        eval_metric="roc_auc",
        get_validation_metadata=dict,
        get_train_test_split=lambda **kw: (X, y, X.iloc[:4], y.iloc[:4]),
    )
    _, summary = run(config, jobs, Script(), task_loader=lambda j: task)
    assert summary["status"] == "complete", summary["failed"]
    names = set()
    for job in jobs:
        d = job_directory(tmp_path, job)
        audit = json.loads((d / "container_audit.json").read_text())
        assert [a["inputs"] for a in audit] == [["/data"], ["/test_data", "/submission"]]
        assert all(a["removed"] for a in audit)
        names.update(a["name"] for a in audit)
        assert (d / "submission/model.py").exists()
        assert len(json.loads((d / "agent_trace.json").read_text())) == 6
        assert len(json.loads((d / "predictions.json").read_text())["predictions"]) == 4
    assert len(names) == 4
    assert len(pd.read_csv(tmp_path / "results.csv")) == 2
    assert len(run(config, jobs, None, resume=True)[1]["reused"]) == 2


@pytest.mark.skipif(
    not os.getenv("JEV_DOCKER_TEST"), reason="requires local TabArena data and Docker"
)
def test_scripted_diabetes(tmp_path):
    from jev_tabular.tasks import discover

    config = load_config("configs/tree-agent-smoke.yaml")
    config.output_dir = str(tmp_path)
    jobs = discover(config.selection)
    _, summary = run(config, jobs, Script())
    assert summary["status"] == "complete", summary["failed"]
    results = pd.read_csv(tmp_path / "results.csv")
    assert results.metric.tolist() == ["roc_auc"]
    assert results.evaluated_rows.tolist() == [jobs[0].test_rows]


def test_budget_failure_records_trace(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    from jev_tabular.backends.tree_agent import docker_sandbox

    config = load_config("configs/tree-agent-smoke.yaml")
    config.output_dir = str(tmp_path)
    config.agent.max_turns = 1
    job = Job("secret_dataset", "837391", "r0f0", 0, 0, 2, "binary", "roc_auc", None)
    monkeypatch.setattr(docker_sandbox, "image_id", lambda name: "sha256:fake")
    monkeypatch.setattr(docker_sandbox.TrainingSandbox, "__enter__", lambda self: self)
    monkeypatch.setattr(
        docker_sandbox.TrainingSandbox, "remove", lambda self: self.audit.update(removed=True)
    )

    def inspect(box, name, args, timeout):
        data = next(a for a in box.args if a.startswith("type=bind")).split(",")[1].split("=")[1]
        from pathlib import Path

        frame = pd.read_parquet(Path(data) / "X_train.parquet")
        assert list(frame.x.cat.categories) == ["a", "b"]
        assert not frame.attrs
        return True, "ok"

    monkeypatch.setattr(docker_sandbox.TrainingSandbox, "tool", inspect)
    X = pd.DataFrame({"x": pd.Categorical(["a", "b"], categories=["a", "b", "test_only"])})
    X.attrs["dataset"] = job.dataset
    y = pd.Series([0, 1])
    task = SimpleNamespace(
        problem_type="binary",
        eval_metric="roc_auc",
        get_validation_metadata=dict,
        get_train_test_split=lambda **kw: (X, y, X, y),
    )
    _, summary = run(config, [job], Script(), task_loader=lambda j: task)
    d = job_directory(tmp_path, job)
    assert "turn budget" in summary["failed"][0]["message"]
    assert json.loads((d / "container_audit.json").read_text())[0]["removed"]
    assert len(json.loads((d / "agent_trace.json").read_text())) == 1
    assert not (d / "result.json").exists()


def test_resume_ignores_nested_submission_results(tmp_path):
    from jev_tabular.runs import completed_results

    root = tmp_path / "run"
    job = root / "jobs/example/r0f0"
    nested = job / "submission/jobs/other/r0f0"
    nested.mkdir(parents=True)
    (root / "metadata.json").write_text("{}")
    (job / "submission/result.json").write_text("invalid JSON")
    (job / "submission/metadata.json").write_text("{}")
    for directory, dataset in [(job, "example"), (nested, "other")]:
        result = {"status": "complete", "job": {"dataset": dataset, "task_id": 1, "split": "r0f0"}}
        (directory / "result.json").write_text(json.dumps(result))
        (directory / "predictions.json").write_text("{}")
        (directory / "requests.json").write_text("[]")
    for source in (root, tmp_path):
        assert list(completed_results([source])) == [("1", "example", "r0f0")]
