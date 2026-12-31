import json
from pathlib import Path

import pytest

from jev_harbor import cli_ml
from jev_harbor.cli_common import run


def test_anytime_submit(harbor_split, capfd):
    pytest.importorskip("sklearn")
    import joblib

    root = harbor_split.work / "submission"

    def call(*args, expected=0):
        status = run(cli_ml.parser(), cli_ml.dispatch, args)
        output = capfd.readouterr()
        assert status == expected, output
        assert cli_ml.cli.ROOT == root
        assert not list(root.parent.glob(".submission_*"))
        return json.loads(output.out)

    def contents():
        return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    assert call("train", "--family", "dt")["handle"] == "m_001"
    assert call("train", "--family", "et", "--params", '{"n_estimators":2}')["handle"] == "m_002"
    assert call("submit", "--handle", "m_001", "--notes", "first")["submitted"]
    first = contents()
    # A readable joblib passes the handle lookup, then fails the staged prediction probe.
    Path("m_003.json").write_bytes(Path("m_001.json").read_bytes())
    joblib.dump({}, "m_003.joblib")
    assert "error" in call("submit", "--handle", "m_003", expected=1)
    assert contents() == first
    assert call("verify")["verified"]

    (root / "old.txt").write_text("belongs only to the first model")
    assert call("submit", "--handle", "m_002", "--notes", "second")["submitted"]
    assert not (root / "old.txt").exists()
    assert json.loads((root / "manifest.json").read_text())["notes"] == "second"
    assert (root / "artifacts/model.joblib").read_bytes() == Path("m_002.joblib").read_bytes()
    second = contents()
    assert call("submit")["submitted"]
    assert contents() == second
    assert call("verify")["verified"]


def test_train_edit_and_submit(harbor_split, capfd):
    pytest.importorskip("sklearn")

    def call(*args):
        status = run(cli_ml.parser(), cli_ml.dispatch, args)
        out = capfd.readouterr().out
        assert status == 0, out
        assert len(out) <= harbor_split.meta["max_tool_output_chars"]
        return json.loads(out)

    assert call("inspect")["shape"] == [40, 2]
    h = call("train", "--family", "dt", "--params", '{"max_depth":2}')["handle"]
    assert call("eval-cv", "--handle", h)["cv_score"] == 1
    assert call("list-models")["models"][0]["handle"] == h
    e = call("export-editable", "--handle", h)["handle"]
    assert call("inspect-trees", "--handle", e, "--row", "0")
    edited = call(
        "edit-trees",
        "--handle",
        e,
        "--edits",
        '[{"op":"set_tree_weights","temperature":1.1}]',
        "--cv",
    )
    assert edited["cv_score"] == 1
    blend = call("ensemble", "--handles", f"{h},{e}", "--weights", "0.8,0.2")["handle"]
    assert call("submit", "--handle", blend)["submitted"]
    assert (harbor_split.work / "submission/model.py").exists()
    assert call("verify")["verified"]


def test_bad_cli(capfd):
    assert run(cli_ml.parser(), cli_ml.dispatch, ["eval-cv"]) == 1
    assert "error" in json.loads(capfd.readouterr().out)
    args = cli_ml.parser().parse_args(
        ["tune", "--family", "rf", "--space", '{"max_depth":[1,2]}', "--timeout", "30"]
    )
    assert args.timeout_seconds == 30


def test_tune_default_grid_and_fractional_timeout(harbor_split, monkeypatch, capfd):
    pytest.importorskip("sklearn")
    from jev_tabular.agent_runtime import models

    calls = []

    def tune(recipe, X, y, meta, **options):
        calls.append(options)
        return []

    monkeypatch.setattr(models, "tune", tune)
    result = run(cli_ml.parser(), cli_ml.dispatch, ["tune", "--family", "dt", "--timeout", "4.5"])
    assert result == 0 and json.loads(capfd.readouterr().out)["handle"]
    assert calls == [{"timeout_seconds": 4.5}]
