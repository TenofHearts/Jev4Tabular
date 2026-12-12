import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from jev_tabular.agent_runtime import submission


@pytest.mark.parametrize("values", [[1.0], [[0.1, 0.1]], [[np.nan, 1]], [[1.2, -0.2]]])
def test_bad_probability(values):
    with pytest.raises(ValueError):
        submission.validate(values, 1, [0, 1])


def test_classes_and_probes(tmp_path, monkeypatch):
    X = pd.DataFrame({"x": ["a", "b"]})
    model = SimpleNamespace(
        classes_=[False, True], predict_proba=lambda X: np.tile([0.6, 0.4], (len(X), 1))
    )
    with pytest.raises(ValueError, match="classes_"):
        submission.predict(model, X, [0, 1])
    meta = {
        "classes": [False, True],
        "feature_names": ["x"],
        "problem_type": "binary",
        "target_name": "y",
        "cv_metric": "roc_auc",
        "max_bundle_mb": 1,
        "seed": 0,
    }
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                **meta,
                **submission.CONTRACT,
                "cv_score": None,
                "notes": "",
                "model_family": "custom_hybrid",
            }
        )
    )
    monkeypatch.setattr(submission, "load", lambda path: model)
    submission.verify(tmp_path, meta, X)
    model.predict_proba = lambda X: np.array(
        [[np.nan, 1.0] if pd.isna(x) else [0.6, 0.4] for x in X.x]
    )
    with pytest.raises(ValueError, match="finite"):
        submission.verify(tmp_path, meta, X)


def test_tune_and_blend(tmp_path, monkeypatch):
    pytest.importorskip("optuna")
    from jev_tabular.agent_runtime.cli import dispatch

    monkeypatch.chdir(tmp_path)
    X = pd.DataFrame({"x": [1, 2, 3, 4] * 20})
    y = pd.Series([0, 1, 0, 1] * 20)
    meta = {"classes": [0, 1], "seed": 1, "cv_folds": 3, "cv_metric": "roc_auc"}

    def tool(name, **args):
        return dispatch(name, args, meta, X, y)

    a = tool("tune_tree_model", family="dt", n_trials=2)
    b = tool("train_tree_model", family="et", params={"n_estimators": 3})
    assert len(a["leaderboard"]) == 2
    for method in ["average", "rank", "logit", "stack"]:
        assert (
            tool("build_ensemble", handles=[a["handle"], b["handle"]], method=method)["cv_score"]
            >= 0.5
        )


@pytest.mark.parametrize("family", ["dt", "xgboost", "catboost", "lightgbm"])
def test_missing_fold_class_and_seed(family):
    pytest.importorskip("sklearn" if family == "dt" else family)
    from jev_tabular.agent_runtime.models import TreeModel, make_editable

    meta = {"classes": ["a", "b", "c"], "seed": 0}
    X = pd.DataFrame({"x": range(40)})
    y = pd.Series(["a", "c"] * 20)
    params = {"dt": {}, "catboost": {"random_seed": 9, "iterations": 2}}.get(
        family, {"n_estimators": 2}
    )
    model = TreeModel(X, y, meta, family, params)
    p = model.predict_proba(X)
    assert p.shape == (40, 3) and not p[:, 1].any()
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-6)
    make_editable(model, [])
    np.testing.assert_allclose(model.predict_proba(X), p, atol=1e-6)


def test_missing_categories_and_rank_invariance():
    pytest.importorskip("sklearn")
    from jev_tabular.agent_runtime.ensemble import Blend
    from jev_tabular.agent_runtime.models import TreeModel

    X = pd.DataFrame({"x": ["None", "nan", "a", "b"] * 10})
    y = pd.Series([0, 0, 0, 1] * 10)
    meta = {"seed": 0, "classes": [0, 1]}
    model = TreeModel(X, y, meta, "hgb", {"max_iter": 1})
    v = model.transform(pd.DataFrame({"x": [None, np.nan, "nan", "None", "new"]}))[:, 0]
    assert np.isnan(v[:2]).all() and (v[2:4] >= 0).all() and v[4] == -1
    blend = Blend({"method": "rank", "members": [{"family": "dt"}]}, X, y, meta)
    p = blend.predict_proba(X)
    np.testing.assert_allclose(p, blend.models[0].predict_proba(X))
    np.testing.assert_allclose(p[:1], blend.predict_proba(X.iloc[:1]))


def test_edited_blend_uses_fitted_nodes(tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    from jev_tabular.agent_runtime.cli import dispatch
    from jev_tabular.agent_runtime.models import read

    monkeypatch.chdir(tmp_path)
    X = pd.DataFrame({"x": [1, 2] * 10})
    y = pd.Series([0, 1] * 10)
    meta = {"classes": [0, 1], "seed": 0, "cv_folds": 2, "cv_metric": "roc_auc"}

    def call(name, **kwargs):
        return dispatch(name, kwargs, meta, X, y)

    handle = call("train_tree_model", family="dt")["handle"]
    with pytest.raises(ValueError, match="export_to_editable_tree"):
        call("inspect_trees", handle=handle)
    editable = call("export_to_editable_tree", handle=handle)["handle"]
    edited = call(
        "edit_tree_weights", handle=editable, edits=[{"op": "prune_node", "value": [0.3, 0.7]}]
    )["handle"]
    blend = call("build_ensemble", handles=[edited])
    assert blend["cv_score"] is None
    np.testing.assert_allclose(read(blend["handle"])[0].predict_proba(X)[:, 1], 0.7)
    with pytest.raises(ValueError, match="Node edits"):
        call("evaluate_cv", handle=blend["handle"])


def test_wide_inspection():
    from jev_tabular.agent_runtime.eda import inspect_dataset

    X = pd.DataFrame(np.ones((8, 170)), columns=[f"feature_{i}" for i in range(170)])
    offset = 0
    seen = []
    while offset is not None:
        page = inspect_dataset(
            X, pd.Series(range(8)), {"classes": [], "max_tool_output_chars": 12000}, offset
        )
        assert len(json.dumps(page)) <= 12000
        assert page["sample"] and page["summary"]
        seen.extend(page["features"])
        offset = page["next_offset"]
    assert seen == list(X.columns)


def test_submodule_factory_bundle(tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    from jev_tabular.agent_runtime import cli, models

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "ROOT", tmp_path / "submission")
    monkeypatch.setattr(cli.subprocess, "run", lambda *args, **kwargs: None)
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "mod.py").write_text("def factory(): return 1")
    handle = models.save(1, {"factory": "pkg.mod:factory"}, {})["handle"]
    cli.submit(handle, "", dict.fromkeys(submission.FIELDS))
    assert (cli.ROOT / "pkg/mod.py").read_text() == (package / "mod.py").read_text()
    assert (cli.ROOT / "pkg/__init__.py").exists()


def test_reserved_factory_module():
    pytest.importorskip("sklearn")
    from jev_tabular.agent_runtime.models import fit

    with pytest.raises(ValueError, match="reserved for the submission loader"):
        fit({"factory": "model:make"}, None, None, {})


@pytest.mark.parametrize("minority", [1, 2, 3])
def test_rare_binary_auc_cv_and_tuning(minority, tmp_path, monkeypatch):
    pytest.importorskip("optuna")
    from jev_tabular.agent_runtime.cli import dispatch

    monkeypatch.chdir(tmp_path)
    X = pd.DataFrame({"x": range(20)})
    y = pd.Series([0] * (20 - minority) + [1] * minority)
    meta = {"classes": [0, 1], "seed": 0, "cv_folds": 5, "cv_metric": "roc_auc"}
    record = dispatch("tune_tree_model", {"family": "dt", "n_trials": 2}, meta, X, y)
    json.dumps(record, allow_nan=False)
    if minority == 1:
        assert record["cv_score"] is None and record["leaderboard"] == []
    else:
        assert len(record["fold_scores"]) == minority
        assert np.isfinite(record["cv_score"]) and len(record["leaderboard"]) == 2
    assert (tmp_path / (record["handle"] + ".joblib")).exists()
