import json
import shutil
from threading import Barrier
from types import SimpleNamespace

import pytest

from jev_tabular.backends.hl_agent import orchestrator
from jev_tabular.config import Config


def test_tournament(tmp_path, monkeypatch):
    messages = []
    cfg = Config(model_type="hl-agent").agent
    cfg.hl_candidate_concurrency = 4
    model = SimpleNamespace(
        progress=messages.append,
        job=tmp_path,
        signature=["v1"],
        config=cfg,
        trace=[],
        audit=[],
        resume=False,
        persist=lambda: None,
    )
    calls = []
    barrier = Barrier(4, timeout=5)

    def session(model, meta, mounts, root, number, variant, trace, audit, progress, stop):
        progress("turn")
        calls.append((number, root.parent.name))
        trace.append({"request": {"usage": {"input_tokens": 3}}})
        if number and not model.resume:
            barrier.wait()
        if number == 2 and not model.resume:
            assert "/seed" in mounts
            raise ValueError("All fail")
        if number and root.parent.name == "cand_3" and not model.resume:
            raise ValueError("Partial failure")
        (root / "submission").mkdir(parents=True)
        (root / "submission/manifest.json").write_text("{}")
        (root / "handoff").mkdir()
        (root / "handoff/oof.npz").touch()
        return {
            "cv_score": 1 if not number else 0.7,
            "bundle_bytes": 10 if root.parent.name == "cand_0" else 8,
        }

    monkeypatch.setattr(orchestrator, "run_session", session)
    data = tmp_path / "data"
    data.mkdir()
    meta = {"cv_metric": "roc_auc"}
    path, summary = orchestrator.run_tournament(model, data, meta)
    assert len(calls) == 9
    # Round-only selection allows a lower score. Round two falls back only on total failure.
    assert "round_1/cand_2 turn" in messages
    assert path.parent.parent.name == "cand_1"
    assert summary["winner"] == "round_1/cand_1"
    assert [c["variant"] for s in summary["stages"] for c in s["candidates"]] == [
        "seed",
        "base",
        "base",
        "extended",
        "extended",
        "base",
        "base",
        "revised",
        "revised",
    ]
    assert summary["stages"][1]["tokens"] == {"input_tokens": 12}
    model.resume = True
    model.trace.clear()
    (tmp_path / "tournament/round_1/cand_0/bundle/submission/manifest.json").unlink()
    _, summary = orchestrator.run_tournament(model, data, meta)
    assert summary["winner"] == "round_2/cand_1"
    assert sorted(calls[9:]) == [
        (1, "cand_0"),
        (1, "cand_3"),
        *((2, f"cand_{i}") for i in range(4)),
    ]
    assert len(model.trace) == 9
    calls.clear()
    orchestrator.run_tournament(model, data, meta)
    assert not calls
    # Recreating a starter under the same candidate name invalidates its descendants.
    (path / "manifest.json").unlink()
    orchestrator.run_tournament(model, data, meta)
    assert sorted(calls) == [(1, "cand_1"), *((2, f"cand_{i}") for i in range(4))]


def test_interrupted_stage(tmp_path, monkeypatch):
    cfg = Config(model_type="hl-agent").agent
    cfg.hl_candidates_per_round = 2
    model = SimpleNamespace(
        job=tmp_path,
        config=cfg,
        trace=[],
        audit=[],
        resume=False,
        progress=None,
        persist=lambda: None,
    )
    barrier = Barrier(2, timeout=3)

    def session(model, meta, mounts, root, number, variant, trace, audit, progress, stop):
        trace.append({"turn": 1})
        audit.append({"removed": False})
        try:
            barrier.wait()
            if root.parent.name == "cand_0":
                raise KeyboardInterrupt
            stop.result(timeout=3)
            raise RuntimeError("cancelled")
        finally:
            audit[0]["removed"] = True

    monkeypatch.setattr(orchestrator, "run_session", session)
    with pytest.raises(KeyboardInterrupt):
        orchestrator.run_stage(model, {}, {}, 1, None, "signature", {})
    assert len(model.trace) == len(model.audit) == 2
    assert all(item["removed"] for item in model.audit)
    assert not list(tmp_path.rglob("checkpoint.json"))


@pytest.mark.parametrize("change", ["add", "delete", "edit", "manifest"])
def test_starter(tmp_path, change):
    starter = tmp_path / "start"
    starter.mkdir()
    (starter / "manifest.json").write_text('{"cv_score":1}')
    (starter / "artifact").write_bytes(b"1")
    new = tmp_path / "submission"
    shutil.copytree(starter, new)
    assert orchestrator.verify_starter(starter, new)["cv_score"] == 1
    if change == "add":
        (new / "extra").touch()
    if change == "delete":
        (new / "artifact").unlink()
    if change == "edit":
        (new / "artifact").write_bytes(b"2")
    if change == "manifest":
        (new / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="Starter"):
        orchestrator.verify_starter(starter, new)


def test_dispatch():
    from jev_tabular.backends.hl_agent.tools import dispatch, schemas

    requests = []
    response = {
        "trial": "t_001",
        "factory": "policy:make",
        "cv_score": 0.5,
        "source_digest": "0" * 64,
        "oof_digest": "f" * 64,
    }

    def tool(name, args, timeout):
        requests.append(args)
        return True, json.dumps(response)

    box = SimpleNamespace(starter=False, records={}, tool=tool)

    def send(name, **args):
        return dispatch(box, schemas(), name, json.dumps(args), 10)[0]

    assert not send("submit_model", trial="t_001")
    assert not send("inspect_dataset", _records={})
    assert not send("evaluate_policy", name_bad="trial")
    assert send("run_python", code="pass") and requests[-1] == {"code": "pass"}
    assert send("inspect_dataset") and requests[-1] == {}
    args = json.dumps({"factory": "policy:make", "name": "trial"})

    def evaluate():
        return dispatch(box, schemas(), "evaluate_policy", args, 10)[0]

    response["oof_digest"] = "bad"
    assert not evaluate() and not box.records
    response["oof_digest"] = "f" * 64
    assert evaluate() and not evaluate()
    assert send("list_trials") and requests[-1]["_records"] == box.records
    assert send("submit_model", trial="t_001") and box.selected == "t_001"


def test_prepare_resume_ignores_legacy_hl_concurrency(tmp_path, monkeypatch):
    from dataclasses import replace

    from jev_tabular.backends import processing_signature
    from jev_tabular.backends.tree_agent import docker_sandbox
    from jev_tabular.runs import job_directory, prepare_resume
    from jev_tabular.tasks import TABARENA_REVISION, Job

    monkeypatch.setattr(docker_sandbox, "image_id", lambda _: "sha256:fixed")
    cfg = Config(model_type="hl-agent")
    cfg = replace(cfg, agent=replace(cfg.agent, hl_candidate_concurrency=4))
    job = Job("diabetes", "363629", "r0f0", 0, 0, 256, "binary", "roc_auc", None)
    sig = processing_signature(cfg)
    legacy_sig = {**sig, "agent": {**sig["agent"], "hl_candidate_concurrency": 2}}
    (tmp_path / "metadata.json").write_text(
        json.dumps(
            {
                "configuration": cfg.redacted(),
                "model_identity": {"model": cfg.api.model},
                "tabarena_revision": TABARENA_REVISION,
                "protocol": cfg.experiment_protocol,
                "processing_signature": legacy_sig,
            }
        )
    )
    jdir = job_directory(tmp_path, job)
    jdir.mkdir(parents=True)
    (jdir / "predictions.json").write_text("{}")
    (jdir / "requests.json").write_text("[]")
    (jdir / "result.json").write_text(json.dumps({"status": "complete", "job": job.public()}))
    reused = prepare_resume(cfg, [job], [tmp_path])
    assert list(reused) == [(str(job.task_id), job.dataset, job.split)]


def test_run_tournament_migrates_legacy_concurrency_checkpoint(tmp_path, monkeypatch):
    from jev_tabular.storage import digest

    cfg = Config(model_type="hl-agent").agent
    cfg.hl_rounds = 0
    new_sig = [{"agent": {"max_turns": cfg.max_turns}}]
    legacy_sig = [{"agent": {"max_turns": cfg.max_turns, "hl_candidate_concurrency": 2}}]
    seed_dir = tmp_path / "tournament/seed/seed"
    (seed_dir / "bundle/submission").mkdir(parents=True)
    (seed_dir / "bundle/submission/manifest.json").write_text("{}")
    (seed_dir / "bundle/handoff").mkdir(parents=True)
    (seed_dir / "bundle/handoff/oof.npz").touch()
    (seed_dir / "trace.json").write_text("[]")
    (seed_dir / "audit.json").write_text("[]")
    marker = seed_dir / "checkpoint.json"
    marker.write_text(
        json.dumps(
            {
                "id": "seed",
                "key": "seed/seed",
                "variant": "seed",
                "starter": None,
                "signature": digest(legacy_sig),
                "parents": {},
                "attempt": "a1",
                "cv_score": 0.85,
                "bundle_bytes": 100,
            }
        )
    )
    calls = []
    monkeypatch.setattr(orchestrator, "run_session", lambda *a, **kw: calls.append(a))
    model = SimpleNamespace(
        job=tmp_path,
        signature=new_sig,
        legacy_concurrency=2,
        config=cfg,
        trace=[],
        audit=[],
        resume=True,
        progress=None,
        persist=lambda: None,
    )
    data = tmp_path / "data"
    data.mkdir()
    _, summary = orchestrator.run_tournament(model, data, {"cv_metric": "roc_auc"})
    assert not calls and summary["winner"] == "seed/seed"
    assert json.loads(marker.read_text())["signature"] == digest(new_sig)
    # Subsequent resume works even without legacy_concurrency.
    model.legacy_concurrency = None
    _, summary2 = orchestrator.run_tournament(model, data, {"cv_metric": "roc_auc"})
    assert not calls and summary2["winner"] == "seed/seed"
