import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from jev_harbor.export_results import export
from jev_harbor.verifier import metrics, verify
from jev_tabular.agent_runtime import submission
from jev_tabular.evaluation import classification_metrics, score_predictions
from jev_tabular.runs import completed_results


@pytest.mark.parametrize(
    ("problem", "metric", "classes", "y", "p"),
    [
        (
            "binary",
            "roc_auc",
            ["a", "b"],
            ["a", "b", "a", "b"],
            [[0.8, 0.2], [0.1, 0.9], [0.5, 0.5], [0.5, 0.5]],
        ),
        (
            "multiclass",
            "log_loss",
            [0, 1, 2],
            [0, 1, 2],
            [[0.5, 0.4, 0.1], [0.2, 0.3, 0.5], [0.1, 0.1, 0.8]],
        ),
        ("regression", "rmse", [], [1.0, 2.0, 3.0], [2.0, 3.0, 2.0]),
    ],
)
def test_official_scores(problem, metric, classes, y, p):
    y, p = pd.Series(y), np.array(p)
    result = metrics({"cv_metric": metric, "classes": classes, "train_mean": 1.0}, y, p)
    if classes:
        p = pd.DataFrame(p, columns=classes)
        assert result["mcc"] == classification_metrics(y, p.idxmax(axis=1))["mcc"]
    else:
        assert result["rmse_ratio"] == pytest.approx(1 / np.sqrt(5 / 3))
        assert result["nrmse"] != result["rmse_ratio"]
    pytest.importorskip("autogluon.core")
    task = SimpleNamespace(problem_type=problem, eval_metric=metric)
    assert result["reward"] == pytest.approx(score_predictions(task, y, p)["score"], abs=1e-9)


def test_verification_and_export(harbor_split, tmp_path):
    c = harbor_split
    trial = tmp_path / "job/trial"
    out = trial / "verifier"
    root = c.work / "submission"
    assert verify("ml", root, c.tests, out, c.data) == {"valid": 0, "reward": -1e9}
    assert (out / "error.txt").exists()
    root.mkdir()
    (root / "manifest.json").write_text(
        json.dumps(
            {
                **c.meta,
                **submission.CONTRACT,
                "cv_score": None,
                "notes": "",
                "model_family": "example",
            }
        )
    )
    (c.work / "outside.py").write_text("answer = 1")
    loader = root / "model.py"
    loader.write_text("import outside")
    assert not verify("ml", root, c.tests, out, c.data)["valid"]
    assert "outside" in (out / "error.txt").read_text()
    loader.write_text("""
import numpy as np
class Model:
    classes_ = [0,1]
    def predict_proba(self,X):
        return np.tile([0.5,0.5], (len(X),1))
def load_model(bundle_dir):
    return Model()
""")
    result = verify("ml", root, c.tests, out, c.data)
    assert result["reward"] == 0.5 and result["loc"] == 7
    assert json.loads((out / "reward.json").read_text()) == result
    info = {
        "agent_info": {"model_info": {"name": "test"}},
        "task_id": {"path": str(c.task)},
        "started_at": "2026-01-01T00:00:00",
        "finished_at": "2026-01-01T00:00:06",
        "agent_result": {"n_input_tokens": 50, "metadata": {"turns": 2}},
    }
    (trial / "result.json").write_text(json.dumps(info))
    (trial.parent / "result.json").write_text(
        json.dumps({"n_total_trials": 1, "stats": {"n_completed_trials": 1}})
    )
    dest = tmp_path / "export"
    export(trial.parent, dest)
    marker, record, _ = next(iter(completed_results([dest]).values()))
    assert record["metrics"]["score"] == 0.5 and record["total_seconds"] == 6
    assert json.loads(marker.with_name("predictions.json").read_text())["index"] == list(
        range(40, 50)
    )
    assert pd.read_csv(dest / "results.csv").iloc[0].input_tokens == 50
    other = tmp_path / "other"
    other.mkdir()
    (other / "metadata.json").write_text("old")
    with pytest.raises(ValueError, match="fresh export"):
        export(trial.parent, other)
    assert (other / "metadata.json").read_text() == "old"
    assert not (other / "results.csv").exists()
    pytest.importorskip("autogluon.core")
    export(trial.parent, tmp_path / "checked", check=True)
    (out / "reward.json").write_text(json.dumps({**result, "reward": 0.51}))
    with pytest.raises(ValueError, match="official score"):
        export(trial.parent, tmp_path / "wrong", check=True)


def test_no_verifier_output_follows_links(harbor_split, tmp_path):
    c = harbor_split
    out = tmp_path / "verifier"
    out.mkdir()
    victim = tmp_path / "victim"
    victim.write_text("intact")
    for name in ("summary.json", "reward.txt", "reward.json", "predictions.npz", "error.txt"):
        (out / name).symlink_to(victim)
    assert not verify("ml", c.work / "submission", c.tests, out, c.data)["valid"]
    assert victim.read_text() == "intact"
    assert all(not path.is_symlink() for path in out.iterdir())
    link = tmp_path / "redirect"
    link.symlink_to(out, target_is_directory=True)
    with pytest.raises(ValueError, match="output directory"):
        verify("ml", c.work / "submission", c.tests, link, c.data)


def test_export_checks_plan_and_destination_even_for_failures(tmp_path):
    job = tmp_path / "job"
    dest = tmp_path / "export"
    (job / "trial").mkdir(parents=True)
    (job / "trial/result.json").write_text('{"exception_info": "failed"}')
    with pytest.raises(ValueError, match="Missing Harbor job"):
        export(job, dest)
    plan = job / "result.json"
    for total, stats in [(23, {}), (1, {"n_running_trials": 1}), (1, {"n_pending_trials": 1})]:
        plan.write_text(json.dumps({"n_total_trials": total, "stats": stats}))
        with pytest.raises(ValueError, match="Incomplete Harbor job"):
            export(job, dest)
        assert not dest.exists()
    plan.write_text(json.dumps({"n_total_trials": 1, "stats": {"n_completed_trials": 1}}))
    dest.mkdir()
    (dest / ".existing").touch()
    with pytest.raises(ValueError, match="fresh export"):
        export(job, dest)
    assert list(dest.iterdir()) == [dest / ".existing"]
    summary = export(job, tmp_path / "new")
    assert summary["status"] == "failed" and summary["planned_jobs"] == 1


def test_snapshot_ignores_restrictive_umask(tmp_path):
    import os

    from jev_harbor.isolation import snapshot

    source = tmp_path / "source"
    dest = tmp_path / "dest"
    (source / "nested").mkdir(parents=True)
    (source / "nested/file").write_text("artifact")
    old = os.umask(0o077)
    try:
        snapshot(source, dest, 1024)
    finally:
        os.umask(old)
    for directory in (dest, dest / "nested"):
        assert directory.stat().st_mode & 0o777 == 0o755
    assert (dest / "nested/file").stat().st_mode & 0o777 == 0o644


def test_landlock_allows_proc_self_maps_for_threadpoolctl(harbor_split, tmp_path):
    c = harbor_split
    root = c.work / "submission"
    root.mkdir()
    (root / "manifest.json").write_text(
        json.dumps(
            {
                **c.meta,
                **submission.CONTRACT,
                "cv_score": None,
                "notes": "",
                "model_family": "example",
            }
        )
    )
    (root / "model.py").write_text("""
import numpy as np
class Model:
    classes_ = [0, 1]
    def predict_proba(self, X):
        assert open("/proc/self/maps", "rb").read(1)
        try:
            open("/proc/self/environ", "rb").close()
        except PermissionError:
            pass
        else:
            raise AssertionError("/proc/self/environ should be blocked")
        return np.tile([0.5, 0.5], (len(X), 1))
def load_model(bundle_dir):
    return Model()
""")
    result = verify("ml", root, c.tests, tmp_path / "verifier", c.data)
    assert result["valid"] == 1 and result["reward"] == 0.5
