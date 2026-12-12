import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")


@pytest.mark.parametrize(
    "family", ["dt", "rf", "et", "gb", "hgb", "lightgbm", "catboost", "xgboost"]
)
@pytest.mark.parametrize("k", [0, 2, 3])
def test_equivalence(family, k, tmp_path, monkeypatch):
    from jev_tabular.agent_runtime.editable_tree import EditableTreeEnsemble
    from jev_tabular.agent_runtime.models import TreeModel, make_editable

    if family in ("lightgbm", "catboost", "xgboost"):
        pytest.importorskip(family)
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(17)
    X = pd.DataFrame(rng.normal(size=(130, 4)), columns=list("abcd"))
    X["cat"] = pd.Categorical(rng.choice(["a", "b", None], len(X)))
    X.loc[::5, "a"] = np.nan
    y = pd.Series(rng.integers(0, k, len(X)) if k else rng.normal(size=len(X)))
    params = {"dt": {}, "catboost": {"iterations": 4}, "hgb": {"max_iter": 4}}.get(
        family, {"n_estimators": 4}
    )
    model = TreeModel(X, y, {"seed": 2, "classes": list(range(k))}, family, params)
    predict = model.predict_proba if k else model.predict
    expected = predict(X)
    make_editable(model, [])
    model.model = EditableTreeEnsemble(**json.loads(model.model.to_json()))
    np.testing.assert_allclose(predict(X), expected, atol=1e-6)


def test_edit():
    from jev_tabular.agent_runtime.editable_tree import EditableTreeEnsemble

    m = EditableTreeEnsemble("regression", [], ["x"], "identity")
    m.edit(
        "add_custom_tree",
        nodes=[
            {
                "is_leaf": False,
                "feature": "x",
                "threshold": 1,
                "default_left": True,
                "left": 1,
                "right": 2,
                "split_type": "numeric_le",
            },
            {"is_leaf": True, "value": 1},
            {"is_leaf": True, "value": 2},
        ],
    )
    m.edit("set_leaf_values", node=1, mode="add", value=4)
    m.edit("set_split", threshold=2)
    m.edit("set_tree_weights", tree_weights=[2])
    assert m.predict([[2], [3]]).tolist() == [10, 4]
    m.edit("prune_node", value=3)
    assert m.predict([[2], [3]]).tolist() == [6, 6]


def test_xgb_vector_base_and_output_groups():
    from jev_tabular.agent_runtime.editable_tree import convert

    class XGBFixture:
        def get_booster(self):
            return self

        def save_raw(self, raw_format):
            return json.dumps(
                {
                    "learner": {
                        "learner_model_param": {"base_score": "[1E-1,2E-1,3E-1]"},
                        "gradient_booster": {
                            "model": {
                                "tree_info": [2, 0, 1],
                                "trees": [
                                    {"left_children": [-1], "split_conditions": [v]}
                                    for v in (1, 2, 3)
                                ],
                            }
                        },
                    }
                }
            )

    ir = convert(XGBFixture(), ["x"], [0, 1, 2])
    np.testing.assert_allclose(ir.raw([[0]]), [[2.1, 3.2, 1.3]])


def test_temperature_and_paths():
    from jev_tabular.agent_runtime.editable_tree import EditableTreeEnsemble, leaf

    ir = EditableTreeEnsemble("binary", [0, 1], ["x"], "weighted_proba", temperature=2)
    assert ir.inspect()["count"] == 0
    ir.add_custom_tree([leaf(0, [0.8, 0.2])])
    ir.add_custom_tree([leaf(0, [0.8, 0.2])])
    paths = []
    ir.raw([[0]], paths)
    assert paths == [[0], [0]]
    np.testing.assert_allclose(ir.predict_proba([[0]]), [[2 / 3, 1 / 3]])
    regression = EditableTreeEnsemble(
        "regression", [], ["x"], "identity", base_score=4.0, temperature=2
    )
    assert regression.predict([[0]])[0] == 4


@pytest.mark.parametrize("sign", [-1, 1])
def test_lightgbm_missing_only_at_inference(sign):
    lgb = pytest.importorskip("lightgbm")
    from jev_tabular.agent_runtime.editable_tree import convert

    X = pd.DataFrame({"x": sign * np.repeat([1.0, 2.0], 40)})
    model = lgb.LGBMRegressor(n_estimators=1, num_leaves=2, verbosity=-1, n_jobs=1).fit(X, X.x)
    root = model.booster_.dump_model()["tree_info"][0]["tree_structure"]
    assert root["missing_type"] == "None"
    probe = pd.DataFrame({"x": [np.nan, 0.0, -2.0, 2.0]})
    np.testing.assert_allclose(convert(model, ["x"], []).predict(probe), model.predict(probe))
