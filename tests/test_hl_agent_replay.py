import numpy as np
import pandas as pd
import pytest

from jev_tabular.hl_runtime.replay import contrast, folds, replay, score


def test_folds_and_scores():
    y = np.array([0, 1] * 10)
    for classes in ([0, 1], []):
        meta = {"classes": classes, "seed": 4, "cv_folds": 5}
        splits = list(folds(y, meta))
        assert len(splits) == 5
        assert sorted(np.concatenate([v for _, v in splits])) == list(range(len(y)))
        for (t, v), (_, second) in zip(splits, folds(y, meta), strict=True):
            assert not set(t) & set(v)
            assert np.array_equal(v, second)
            if classes:
                assert y[v].sum() == 2
    p = np.eye(2)[y]
    assert score("roc_auc", y, p) == 1
    assert score("roc_auc", y, p * 0 + 0.5) == 0.5
    assert score("log_loss", y, p * 0.6 + 0.2) == pytest.approx(-np.log(0.8))
    assert score("rmse", y, y + 2) == 2


def test_replay_and_contrast(tmp_path):
    y = np.array([0, 1, 1, 0])
    p = np.eye(2)[[0, 0, 0, 0]]
    old = np.eye(2)[[1, 1, 0, 0]]
    for X in [pd.DataFrame({"x": [1, 2, 8, 9]}), pd.DataFrame({"c": list("aabb")})]:
        result = replay(X, y, p)
        assert sorted((t["failure"], t["success"]) for t in result["pairs"]) == [(1, 0), (2, 3)]
        assert result["confusion"] == [[2, 0], [2, 0]]
    result = contrast(y, p, old, 0.1, tmp_path / "diff.npz")
    assert result["fixed"] == [0] and result["regressed"] == [1]
    assert result["fixed_count"] == result["regressed_count"] == result["both_wrong_count"] == 1
    assert replay(X, y, y + 1)["residual_quantiles"] == [-1] * 5


@pytest.mark.parametrize("labels", [pd.Categorical(["0", "1"]), [0, None], [0, 2]])
def test_invalid_labels(labels):
    from jev_tabular.hl_runtime.replay import targets

    with pytest.raises(ValueError, match="Unknown or missing class label"):
        targets(pd.Series(labels), [0, 1])


def test_factory_paths(tmp_path, monkeypatch):
    from jev_tabular.hl_runtime.replay import freeze_factory

    monkeypatch.chdir(tmp_path)
    (tmp_path / "namespace").mkdir()
    (tmp_path / "namespace/sub.py").touch()
    (tmp_path / "link.py").symlink_to(tmp_path / "namespace/sub.py")
    for factory in ("random:fn", "inspect:fn", "namespace:fn", "link:fn"):
        with pytest.raises(ValueError):
            freeze_factory(tmp_path / "frozen", factory)


def test_trial_lifecycle(tmp_path, monkeypatch):
    import json
    import shutil
    import sys
    from unittest.mock import patch
    from zipfile import ZIP_DEFLATED, ZipFile

    pytest.importorskip("joblib")
    from jev_tabular.backends.hl_agent.orchestrator import verify_export
    from jev_tabular.hl_runtime import replay as runtime
    from jev_tabular.hl_runtime import submission

    monkeypatch.chdir(tmp_path)
    package = tmp_path / "policy"
    package.mkdir()
    (package / "__init__.py").write_text("from .impl import Model as make")
    (package / "impl.py").write_text("""import numpy as np
fitted = False
class Model:
    def fit(self,X,y):
        global fitted
        if fitted: raise RuntimeError("fold state leaked")
        fitted = True
        self.value = float(y.mean())
    def predict(self,X):
        return np.full(len(X),self.value)
""")
    for name in ("scratch", "inspect", "random"):
        (tmp_path / f"{name}.py").write_text("invalid !!")
    (package / "bad.py").symlink_to(tmp_path / "scratch.py")
    (package / "nested").symlink_to(tmp_path, target_is_directory=True)
    X = pd.DataFrame({"x": range(18)})
    y = pd.Series(np.arange(18, dtype=float))
    meta = {
        "classes": [],
        "problem_type": "regression",
        "cv_metric": "rmse",
        "cv_folds": 3,
        "seed": 1,
        "max_bundle_mb": 1,
        "feature_names": ["x"],
        "target_name": "y",
    }
    records = {}
    original = sys.path.copy()
    for i in range(3):
        result = runtime.evaluate_policy(X, y, meta, records, "policy:make", str(i))
        assert len(result["fold_scores"]) == 3
        records[result["trial"]] = json.loads(
            (tmp_path / "trials" / result["trial"] / "trial.json").read_text()
        )
        assert sys.path == original and "policy.impl" not in sys.modules
    (package / "impl.py").write_text("invalid !!")

    # Use the installed package in place of the Docker module path for the verification step.
    def verify(*args, **kwargs):
        with patch.dict(sys.modules), patch.object(sys, "path", sys.path.copy()):
            submission.verify(meta, X)

    monkeypatch.setattr(submission.subprocess, "run", verify)
    manifest = submission.submit_model(X, y, meta, records, "t_002")
    assert sys.path == original
    assert manifest["missing_artifacts"] == ["ideas.md", "freeze.md", "report.md"]
    assert sorted(
        str(p.relative_to(tmp_path / "submission")) for p in (tmp_path / "submission").rglob("*.py")
    ) == ["model.py", "policy/__init__.py", "policy/impl.py"]
    contrasts = list((tmp_path / "handoff").glob("contrast*"))
    assert len(contrasts) == 1 and contrasts[0].name.startswith("contrast_t_002_")
    with ZipFile(contrasts[0]) as archive:
        assert all(z.compress_type == ZIP_DEFLATED for z in archive.infolist())
    record = records["t_002"]
    assert verify_export(tmp_path, meta, y, record)["cv_score"] == pytest.approx(record["cv_score"])
    start = tmp_path / "start"
    for name in ("submission", "handoff"):
        shutil.copytree(tmp_path / name, start / name)
    monkeypatch.setattr(submission, "START", start / "handoff")
    submission.submit_model(X, y, meta, records, "starter")
    assert not list((tmp_path / "handoff").glob("contrast*"))
    fake = {**record, "cv_score": 0.0}
    (tmp_path / "submission/manifest.json").write_text(json.dumps({**manifest, "cv_score": 0.0}))
    with pytest.raises(ValueError, match="Trial mismatch"):
        verify_export(tmp_path, meta, y, record)
    with pytest.raises(ValueError, match="Unverified CV score"):
        verify_export(tmp_path, meta, y, fake)
    (tmp_path / "handoff/oof.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="OOF changed"):
        verify_export(tmp_path, meta, y, fake)


@pytest.mark.parametrize("infinite", [np.inf, -np.inf])
def test_replay_preserves_finite_distances(infinite):
    X = pd.DataFrame({"x": [0.0, 9.0, 10.0, infinite]})
    truth = np.array([0, 1, 0, 0])
    predictions = np.eye(2)[[0, 0, 0, 0]]
    pair = replay(X, truth, predictions)["pairs"][0]
    assert (pair["failure"], pair["success"]) == (1, 2)
