import json
import os
import time
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pandas as pd
import pytest
from test_classifier import FakeBackend

from jev_tabular.backends.jev.api import SDKBackend
from jev_tabular.backends.jev.classifier import JevClassifier
from jev_tabular.backends.jev.regressor import JevRegressor
from jev_tabular.backends.jev.token_limits import estimated_state_tokens
from jev_tabular.backends.rule_agent import runner
from jev_tabular.backends.rule_agent.orchestrator import run_agent
from jev_tabular.backends.rule_agent.tools import dispatch, schemas
from jev_tabular.backends.tree_agent import docker_sandbox
from jev_tabular.config import AgentConfig, Config, load_config
from jev_tabular.errors import PredictionValidationError
from jev_tabular.rules import preflight, rules_digest
from jev_tabular.runner import run
from jev_tabular.runs import RunError, job_directory, prepare_resume
from jev_tabular.storage import atomic_json
from jev_tabular.tasks import Job

JOB = Job("private_dataset", "123456", "r0f0", 0, 0, 2, "binary", "roc_auc", None)
X = pd.DataFrame({"amount": [1, 2, 3, 4]})
Y = pd.Series(["yes", "no", "yes", "no"], name="outcome")
RULE = "Prefer yes if amount < 2."


class Script:
    identity = {"model": "proposer"}  # noqa: RUF012
    max_input_tokens = 60000
    settings = NS(protocol="chat_completions")

    def turn(self, history, tools, timeout):
        assert JOB.dataset not in str(history) and JOB.task_id not in str(history)
        assert "class_options" not in str(history[:2]) and "class_0" not in str(history[:2])
        i = sum(m["role"] == "tool" for m in history)
        if i:
            response = json.loads(history[-1]["content"])
            assert response["success"] == (i != 3), response
            if i == 3:
                assert "1001 chars" in response["result"]
        name, args = [
            ("inspect_dataset", {"offset": 0}),
            (
                "run_python",
                {
                    "code": """from pathlib import Path
assert sorted(p.name for p in Path('/data').iterdir()) == ['X_train.parquet','task_meta.json','y_train.parquet']
assert not Path('/test_data').exists()
assert len(X)==4 and meta['classes']==['yes','no'] and 'class_options' not in meta
print(y.value_counts())"""
                },
            ),
            ("submit_rules", {"rules": "x" * 1001}),
            ("submit_rules", {"rules": " " + RULE + " ", "notes": "private notes"}),
        ][i]
        return [(str(i), name, json.dumps(args))], {"usage": {"input_tokens": 2}}


class Box:
    def __init__(self, config, image, mounts, audit):
        self.config = config
        assert list(mounts) == ["/data"]
        meta = json.loads((mounts["/data"] / "task_meta.json").read_text())
        assert meta["classes"] == ["yes", "no"]
        assert "class_options" not in meta
        assert len(pd.read_parquet(mounts["/data"] / "X_train.parquet")) == 4
        self.audit = audit

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.audit.append({"removed": True})

    def tool(self, name, args, timeout):
        assert name in {"inspect_dataset", "run_python"}
        return True, "ok"


def training_task(job):
    def split(**kwargs):
        assert len(kwargs["test_indices"]) == 0 and list(kwargs["train_indices"]) == list(range(4))
        return X, Y

    return NS(
        get_split_indices=lambda **kwargs: (range(4), [4, 5]),
        get_train_test_split=split,
        get_validation_metadata=lambda: NS(get_target_name=lambda: "outcome"),
    )


@pytest.mark.parametrize(
    "docker",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                os.getenv("JEV_DOCKER_TEST") != "1", reason="opt-in Docker test"
            ),
        ),
    ],
)
def test_generate_and_predict(tmp_path, monkeypatch, docker):
    pytest.importorskip("pyarrow")
    if not docker:
        monkeypatch.setattr(docker_sandbox, "image_id", lambda image: "sha256:test")
        monkeypatch.setattr(runner, "TrainingSandbox", Box)
    config = load_config("configs/rule-agent-smoke.yaml")
    config.output_dir = str(tmp_path / "rules")
    root, summary = runner.generate_rules(
        config, [JOB], Script(), task_loader=training_task, resume=True
    )
    assert summary["status"] == "complete", summary
    directory = job_directory(root, JOB)
    path = directory / "rules.json"
    record = json.loads(path.read_text())
    assert record["rules"] == RULE and record["tokens"] == {"input_tokens": 8}
    assert json.loads((directory / "container_audit.json").read_text())[0]["removed"]
    assert len(pd.read_csv(root / "rules_summary.csv")) == 1
    assert not list(root.rglob(".pending-*"))
    assert runner.generate_rules(config, [JOB], None, resume=True)[1]["reused"]
    decision = Config(
        rules_dir=str(root),
        output_dir=str(tmp_path / "eval"),
        cache_dir=str(tmp_path / "cache"),
        batch_size=1,
    )
    backend = FakeBackend()
    import sys

    from test_adapter_runner import RawSystemFixture

    monkeypatch.setitem(sys.modules, "autogluon.core.metrics", NS(get_metric=lambda *a, **kw: None))

    monkeypatch.setitem(
        sys.modules, "tabarena.benchmark.exec_models", NS(ExternalSystemModel=RawSystemFixture)
    )
    monkeypatch.delitem(sys.modules, "jev_tabular.backends.jev.adapter", raising=False)
    from jev_tabular.backends.jev.adapter import JevSystemModel

    task = NS(
        problem_type="binary",
        eval_metric=JOB.metric,
        get_validation_metadata=lambda: NS(target_name="outcome"),
        get_train_test_split=lambda **kw: (X, Y, X.iloc[:2], Y.iloc[:2]),
    )
    output, summary = run(
        decision,
        [JOB],
        backend,
        model_factory=JevSystemModel,
        task_loader=lambda job: task,
        scorer=lambda *args: {"metric": JOB.metric, "score": 0.5, "error": 0.5},
    )
    sys.modules.pop("jev_tabular.backends.jev.adapter", None)
    assert summary["status"] == "complete", summary
    assert backend.calls[0]["state"]["dataset_rules"] == RULE
    assert "private notes" not in str(backend.calls)
    result = json.loads((job_directory(output, JOB) / "result.json").read_text())
    assert (
        result["rules_digest"] == record["rules_digest"]
        and result["rules_proposer_model"] == "proposer"
    )
    assert prepare_resume(decision, [JOB], [output])
    with pytest.raises(RunError, match="signature"):
        prepare_resume(replace(decision, rule_placement="instructions"), [JOB], [output])
    record["rules"] = "x" * len(RULE)
    atomic_json(path, record)
    with pytest.raises(RunError, match="digest"):
        preflight(decision, [JOB])
    record["rules_digest"] = rules_digest(record["rules"])
    atomic_json(path, record)
    with pytest.raises(RunError, match="rules_digest"):
        prepare_resume(decision, [JOB], [output])


def test_tools_and_limits():
    box = NS(config=AgentConfig(max_turns=1))
    tools = schemas()
    assert [t["name"] for t in tools] == ["inspect_dataset", "run_python", "submit_rules"]
    for value in (None, " ", "\ud800", 123):
        assert not dispatch(box, tools, "submit_rules", json.dumps({"rules": value}), 1)[0]
    assert not dispatch(box, tools, "submit_model", "{}", 1)[0]
    for seconds, message in [(-1, "wall-clock"), (10, "turn budget")]:
        with pytest.raises(PredictionValidationError, match=message):
            run_agent(
                Script(),
                NS(config=box.config, tool=lambda *args: (True, "ok")),
                {},
                [],
                time.monotonic() + seconds,
            )


@pytest.mark.parametrize("kind", ["llm", "tree-agent", "rule-agent"])
def test_config(kind):
    with pytest.raises(ValueError, match="rules_dir"):
        Config(model_type=kind, rules_dir="rules")


@pytest.mark.parametrize("processor", [JevClassifier, JevRegressor])
@pytest.mark.parametrize("placement", ["state", "instructions"])
@pytest.mark.parametrize("batch", [1, 2])
def test_sdk_wire(monkeypatch, processor, placement, batch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "dummy")
    client = MagicMock()
    monkeypatch.setattr("typesafe_sdk.TypeSafeClient", lambda **kw: client)
    backend = SDKBackend(Config().api)
    client.system_one.return_value.model = "snapshot"
    model = processor(backend, dataset_rules=RULE, rule_placement=placement, batch_size=batch).fit(
        X, [1, 2, 1, 2]
    )
    requests = [model.request(row) for _, row in X.iloc[:batch].iterrows()]
    if batch == 1:
        backend.predict(requests[0])
    else:
        backend.predict_batch(requests)
        requests[1]["state"]["extra"] = 1
        with pytest.raises(ValueError, match="shared state"):
            backend.predict_batch(requests)
    body = client.system_one.call_args.kwargs
    assert ("features" in body["state"]) == (batch == 1)
    assert (body["state"].get("dataset_rules") == RULE) == (placement == "state")
    for q in body["questions"].values():
        assert (RULE in str(q.instructions)) == (placement == "instructions")


def test_budget_and_cache(tmp_path):
    assert (
        estimated_state_tokens({"target_name": "y", "dataset_rules": "x" * 1000})
        > estimated_state_tokens({"target_name": "y"}) + 1000
    )
    backend = FakeBackend()
    for rules in ["", RULE, "other", RULE, ""]:
        model = JevClassifier(backend, batch_size=1, cache_dir=tmp_path, dataset_rules=rules).fit(
            X, Y
        )
        model.predict(X.iloc[:1])
    assert len(backend.calls) == 3
    assert backend.calls[0]["state"] == {"target_name": "target", "features": {"amount": 1}}


def test_regression_meta():
    task = training_task(JOB)
    task.get_train_test_split = lambda **kw: (X, pd.Series([10, 13, 15, 19]))
    config = Config(model_type="rule-agent")
    _, _, meta = runner.training_data(
        task, replace(JOB, problem_type="regression", metric="rmse"), config
    )
    assert meta["classes"] == []
    assert meta["training_target_range"] == [10, 19]
    assert meta["score_anchors"] == list(range(10, 20))


def test_cli_preflight(monkeypatch, tmp_path, capsys):
    from jev_tabular.cli import main

    monkeypatch.setattr("jev_tabular.tasks.discover", lambda selection: [JOB])
    args = [
        "run",
        "--dry-run",
        "--rules-dir",
        str(tmp_path),
        "--output-dir",
        str(tmp_path / "empty"),
    ]
    assert main(args) == 2
    assert "metadata.json" in capsys.readouterr().err
    assert (
        main(
            [
                "generate-rules",
                "--config",
                "configs/rule-agent-smoke.yaml",
                "--dry-run",
                "--resume",
                "--output-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["pending_jobs"] == 1


def test_batched_cache_keys(tmp_path):
    from test_batching import BatchBackend

    backend = BatchBackend()
    frame = X.rename(columns={"amount": "x"})
    for rules, placement in [
        ("", "state"),
        (RULE, "state"),
        ("other", "state"),
        (RULE, "instructions"),
        (RULE, "state"),
    ]:
        model = JevClassifier(
            backend, batch_size=4, cache_dir=tmp_path, dataset_rules=rules, rule_placement=placement
        ).fit(frame, Y)
        model.predict_proba(frame)
    assert len(backend.calls) == 4
    legacy = {
        "state": {"target_name": "target"},
        "question": {
            "instructions": {
                "task": "Predict target from this row. Select exactly one available class. ",
                "features": {"x": 1},
            },
            "criteria": {
                "class_0": {"label": "yes", "meaning": None},
                "class_1": {"label": "no", "meaning": None},
            },
        },
    }
    assert model.cache.get(legacy, backend.identity) is not None


def test_failed_generation_retry(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    monkeypatch.setattr(docker_sandbox, "image_id", lambda image: "sha256:test")
    monkeypatch.setattr(runner, "TrainingSandbox", Box)
    config = Config(model_type="rule-agent", output_dir=str(tmp_path))

    class RetryScript(Script):
        def turn(self, *args):
            raise PredictionValidationError("no submission")

    root, summary = runner.generate_rules(config, [JOB], RetryScript(), task_loader=training_task)
    directory = job_directory(root, JOB)
    assert summary["failed"] and not (directory / "rules.json").exists()
    assert (directory / "agent_trace.json").exists()
    assert runner.generate_rules(config, [JOB], Script(), task_loader=training_task, resume=True)[
        1
    ]["completed"]


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("with_rules", [False, True])
def test_wrong_output_protocol_before_backend(monkeypatch, tmp_path, capsys, dry_run, with_rules):
    from jev_tabular.cli import main

    monkeypatch.setattr("jev_tabular.tasks.discover", lambda selection: [JOB])
    factory = MagicMock()
    monkeypatch.setattr("jev_tabular.backends.create_backend", factory)
    atomic_json(
        tmp_path / "metadata.json", {"protocol": "zero-shot-v1" if with_rules else "llm-rules-v1"}
    )
    args = ["run", "--resume", "--output-dir", str(tmp_path)]
    if with_rules:
        args.extend(["--rules-dir", str(tmp_path / "rules")])
    if dry_run:
        args.append("--dry-run")
    assert main(args) == 2
    assert "another protocol" in capsys.readouterr().err
    factory.assert_not_called()


def test_placement_and_benchmark_config(tmp_path, capsys):
    from jev_tabular.cli import main

    with pytest.raises(ValueError, match="requires rules_dir"):
        Config(rule_placement="instructions")
    assert main(["run", "--rule-placement", "instructions"]) == 2
    assert "requires rules_dir" in capsys.readouterr().err
    path = tmp_path / "config.yaml"
    path.write_text("rule_placement: instructions\n")
    with pytest.raises(ValueError, match="requires rules_dir"):
        load_config(path)
    assert main(["check-config", "--config", str(path), "--rules-dir", "rules"]) == 0
    assert json.loads(capsys.readouterr().out)["configuration"]["rule_placement"] == "instructions"
    path.write_text("rules_dir: rules\n")
    assert main(["benchmark-batches", "--config", str(path)]) == 2
    assert "without rules_dir" in capsys.readouterr().err
    path.write_text("model_type: tree-agent\nagent: {max_rule_chars: 7}\n")
    with pytest.raises(ValueError, match="max_rule_chars"):
        load_config(path)


def test_expand_generation_with_snapshot_and_new_descriptions(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    from jev_tabular.backends import processing_signature

    monkeypatch.setattr(docker_sandbox, "image_id", lambda image: "sha256:test")
    monkeypatch.setattr(runner, "TrainingSandbox", Box)
    config = load_config("configs/rule-agent-smoke.yaml")
    config.output_dir = str(tmp_path)
    config.label_descriptions = {JOB.dataset: {"yes": "positive"}}
    backend = Script()
    backend.identity = {"model": "snapshot", "requested_model": config.api.model}

    def array_task(job):
        task = training_task(job)
        task.get_train_test_split = lambda **kw: (X, Y.to_numpy())
        return task

    _, summary = runner.generate_rules(config, [JOB], backend, task_loader=array_task)
    assert summary["status"] == "complete", summary
    decision = Config(rules_dir=str(tmp_path))
    signature = processing_signature(decision)
    new_job = replace(JOB, dataset="second", task_id="987654")
    snapshot = replace(
        config,
        api=replace(config.api, model="snapshot"),
        agent=replace(config.agent, cv_folds=3, eval_timeout_seconds=99, max_bundle_mb=32),
        label_descriptions={**config.label_descriptions, "second": {"yes": "new"}},
    )
    backend.identity = {"model": "snapshot", "requested_model": "snapshot"}
    _, summary = runner.generate_rules(
        snapshot, [JOB, new_job], backend, task_loader=array_task, resume=True
    )
    assert summary["reused"] == [JOB.public()]
    assert len(summary["completed"]) == 2
    assert processing_signature(decision) == signature
    assert runner.prepare_generation(config, [JOB])
    subset = replace(snapshot, label_descriptions={"second": {"yes": "new"}})
    runner.generate_rules(subset, [new_job], None, resume=True)
    with pytest.raises(RunError, match="label_descriptions"):
        runner.prepare_generation(subset, [JOB])
    with pytest.raises(RunError, match="settings"):
        runner.prepare_generation(
            replace(config, api=replace(config.api, model="different")), [JOB]
        )
    with pytest.raises(RunError, match="settings"):
        runner.prepare_generation(replace(config, agent=replace(config.agent, max_turns=2)), [JOB])
    backend.identity = {"model": "different", "requested_model": "snapshot"}
    with pytest.raises(RunError, match="Resolved proposer"):
        runner.generate_rules(snapshot, [JOB], backend, resume=True)


@pytest.mark.parametrize("status", [401, 402, 403])
def test_generation_stop_reason(tmp_path, monkeypatch, status):
    from jev_tabular.errors import BackendError

    monkeypatch.setattr(docker_sandbox, "image_id", lambda image: "sha256:test")
    config = Config(model_type="rule-agent", output_dir=str(tmp_path))

    def blocked(job):
        raise BackendError(status=status)

    _, summary = runner.generate_rules(
        config, [JOB, replace(JOB, dataset="other")], Script(), task_loader=blocked
    )
    assert len(summary["failed"]) == 1
    assert summary["stop_reason"] == summary["failed"][0]
    assert (
        json.loads((tmp_path / "summary.json").read_text())["stop_reason"]["http_status"] == status
    )


def test_disjoint_resume_protects_output_signature(tmp_path, monkeypatch, capsys):
    pytest.importorskip("pyarrow")
    from jev_tabular.backends import processing_signature
    from jev_tabular.cli import main

    monkeypatch.setattr(docker_sandbox, "image_id", lambda image: "sha256:test")
    monkeypatch.setattr(runner, "TrainingSandbox", Box)
    other = replace(JOB, split="r0f1", fold=1)
    rules = tmp_path / "rules"
    config = Config(model_type="rule-agent", output_dir=str(rules))
    _, summary = runner.generate_rules(config, [JOB, other], Script(), task_loader=training_task)
    assert summary["status"] == "complete"
    output = tmp_path / "decisions"
    decision = Config(rules_dir=str(rules), output_dir=str(output))
    metadata = output / "metadata.json"
    atomic_json(
        metadata,
        {
            "protocol": decision.experiment_protocol,
            "processing_signature": processing_signature(decision),
        },
    )
    original = metadata.read_bytes()
    first = job_directory(output, JOB)
    atomic_json(first / "result.json", {"status": "complete", "job": JOB.public()})
    for name in ("predictions.json", "requests.json"):
        atomic_json(first / name, [])
    monkeypatch.setattr("jev_tabular.tasks.discover", lambda selection: [other])
    factory = MagicMock()
    monkeypatch.setattr("jev_tabular.backends.create_backend", factory)
    args = ["run", "--resume", "--output-dir", str(output), "--rules-dir", str(rules)]
    assert main([*args, "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["pending_jobs"] == 1
    for flags in ([], ["--dry-run"]):
        assert main([*args, "--rule-placement", "instructions", *flags]) == 2
        assert "processing signature" in capsys.readouterr().err
    factory.assert_not_called()
    with pytest.raises(RunError, match="processing signature"):
        run(
            replace(decision, rule_placement="instructions"),
            [other],
            FakeBackend(),
            resume=True,
            model_factory=MagicMock(),
        )
    assert metadata.read_bytes() == original
    assert not job_directory(output, other).exists()


@pytest.mark.parametrize("resume", [False, True])
def test_orphaned_rules_block_generation(tmp_path, monkeypatch, capsys, resume):
    from jev_tabular.cli import main

    orphan = job_directory(tmp_path, replace(JOB, dataset="unselected")) / "rules.json"
    atomic_json(orphan, {"rules": "old proposer"})
    original = orphan.read_bytes()
    monkeypatch.setattr("jev_tabular.tasks.discover", lambda selection: [JOB])
    factory = MagicMock()
    monkeypatch.setattr("jev_tabular.backends.create_backend", factory)
    args = [
        "generate-rules",
        "--config",
        "configs/rule-agent-smoke.yaml",
        "--output-dir",
        str(tmp_path),
    ]
    if resume:
        args.append("--resume")
    for flags in ([], ["--dry-run"]):
        assert main([*args, *flags]) == 2
        assert "metadata.json" in capsys.readouterr().err
    factory.assert_not_called()
    config = Config(model_type="rule-agent", output_dir=str(tmp_path))
    with pytest.raises(RunError, match="metadata.json"):
        runner.generate_rules(config, [JOB], Script(), resume=resume)
    assert orphan.read_bytes() == original
    assert not (tmp_path / "metadata.json").exists()
    assert not job_directory(tmp_path, JOB).exists()
