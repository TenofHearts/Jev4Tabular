import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from jev_harbor import atomic, cli_hl
from jev_harbor.cli_common import run
from jev_harbor.reverify import publish, reverify
from jev_harbor.verifier import verify
from jev_tabular.hl_runtime.audit import fingerprint

POLICY = """
import numpy as np
class Model:
    classes_ = [0,1]
    def fit(self, X, y):
        self.q = y.mean()
    def predict_proba(self, X):
        return np.tile([1-self.q, self.q], (len(X), 1))
def make():
    return Model()
"""


@pytest.fixture
def candidate(harbor_split, capfd):
    pytest.importorskip("joblib")

    def call(*args):
        code = run(cli_hl.parser(), cli_hl.dispatch, args)
        output = capfd.readouterr().out
        assert code == 0, output
        return json.loads(output)

    Path("policy.py").write_text(POLICY)
    assert call("inspect")["shape"] == [40, 2]
    assert call("eval-policy", "--factory", "policy:make", "--name", "constant")["trial"] == "t_001"
    assert call("list-trials")[0]["cv_score"] == 0.5
    assert "contrast" in call(
        "eval-policy", "--factory", "policy:make", "--name", "again", "--baseline", "t_001"
    )
    Path("ideas.md").write_text("prior")
    assert call("submit", "--trial", "t_001")["present_artifacts"] == ["ideas.md"]
    return harbor_split


def test_anytime_submit(candidate, capfd, tmp_path, monkeypatch):
    c = candidate

    def call(*args, expected=0):
        status = run(cli_hl.parser(), cli_hl.dispatch, args)
        output = capfd.readouterr()
        assert status == expected, output
        assert cli_hl.submission.ROOT == Path("submission")
        assert cli_hl.submission.HANDOFF == Path("handoff")
        assert not list(c.work.glob(".hl_submit_*"))
        return json.loads(output.out)

    def contents():
        return {
            p: p.read_bytes()
            for name in ("submission", "handoff")
            for p in Path(name).rglob("*")
            if p.is_file()
        }

    first = contents()
    Path("policy.py").write_text(
        POLICY.replace("[1-self.q, self.q]", "[0., 1.] if len(X)==1 else [1., 0.]")
    )
    Path("ideas.md").write_text("revised")
    Path("report.md").write_text("new report")
    broken = call("eval-policy", "--factory", "policy:make", "--name", "batch-dependent")
    assert broken["trial"] == "t_003"
    assert "error" in call("submit", "--trial", "t_003", expected=1)
    assert contents() == first
    starter = tmp_path / "first"
    assert reverify(c.meta, c.data, c.work, verified_dir=starter)["cv_score"] == 0.5

    (starter / "submission/artifacts/model.joblib").write_bytes(b"invalid")
    monkeypatch.setattr(cli_hl.submission, "START", starter / "handoff")
    assert "error" in call("submit", "--trial", "starter", expected=1)
    assert cli_hl.submission.START == starter / "handoff"
    assert contents() == first

    assert call("submit", "--trial", "t_002")["trial"] == "t_002"
    assert json.loads(Path("submission/manifest.json").read_text())["trial"] == "t_002"
    assert Path("handoff/ideas.md").read_text() == "revised"
    assert Path("handoff/report.md").read_text() == "new report"
    assert Path("handoff/policy.py").read_text() == POLICY
    assert reverify(c.meta, c.data, c.work, verified_dir=tmp_path / "second")["cv_score"] == 0.5


def test_rollback_when_second_exchange_fails(tmp_path, monkeypatch):
    stage, work = tmp_path / "stage", tmp_path / "work"
    for base in (stage, work):
        for name in ("submission", "handoff"):
            (base / name).mkdir(parents=True)
            (base / name / "version").write_text(base.name)
    swap = atomic.swap

    def fail_submission(new, current):
        if current == work / "submission":
            raise OSError("exchange failed")
        swap(new, current)

    monkeypatch.setattr(atomic, "swap", fail_submission)
    with pytest.raises(OSError, match="exchange failed"):
        atomic.publish_pair(stage, work)
    for name in ("submission", "handoff"):
        assert (work / name / "version").read_text() == "work"


def test_independent_replay_and_starter(candidate, tmp_path):
    c = candidate
    path = Path("submission/manifest.json")
    manifest = json.loads(path.read_text())
    manifest.update(cv_score=1, oof_digest="forged")
    path.write_text(json.dumps(manifest))
    Path("trials/ledger.json").write_text("corrupt")
    Path("handoff/oof.npz").write_bytes(b"forged")
    frozen = tmp_path / "verified"
    checked = reverify(c.meta, c.data, c.work, verified_dir=frozen)
    assert checked["cv_score"] == 0.5
    oof = frozen / "handoff/oof.npz"
    assert checked["oof_digest"] == hashlib.sha256(oof.read_bytes()).hexdigest()
    with np.load(oof) as arrays:
        assert np.allclose(arrays["predictions"], 0.5)
    assert verify("hl", frozen / "submission", c.tests, tmp_path / "logs", c.data)["reward"] == 0.5
    path.write_bytes((frozen / "submission/manifest.json").read_bytes())
    assert checked["submission_source"] == "explicit"
    retained = reverify(c.meta, c.data, c.work, frozen, tmp_path / "second")
    assert retained == {**checked, "submission_source": "starter", "selected_trial": "starter"}
    Path("submission/artifacts/model.joblib").write_bytes(b"forged")
    with pytest.raises(ValueError, match="Starter modified"):
        reverify(c.meta, c.data, c.work, frozen, tmp_path / "third")


def test_refit_replaces_stale_model_and_isolates_worker_inputs(candidate, tmp_path):
    c = candidate
    root = c.work / "submission"
    # The existing pickle contains q=0.5. The new factory fits q=1.0 and the
    # old pickle would invert every prediction on this deterministic split.
    private = [c.data / "y_train.parquet", c.data / "X_train.parquet", c.tests / "y_test.parquet"]
    (root / "policy.py").write_text(f"""
import numpy as np
for path in {list(map(str, private))!r}:
    try:
        open(path, 'rb').close()
    except PermissionError:
        continue
    raise AssertionError("Unrestricted data access")
class Model:
    classes_ = [0, 1]
    def fit(self, X, y):
        assert len(X) == len(y) and len(y) in (32, 40)
        self.q = 1.0
    def predict_proba(self, X):
        x = np.nan_to_num(X["x"].to_numpy())
        p = x if self.q == 1.0 else 1.0 - x
        return np.column_stack([1-p, p])
def make():
    return Model()
""")
    path = root / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["source_digest"] = fingerprint(root, "policy:make")
    path.write_text(json.dumps(manifest))
    frozen = tmp_path / "verified"
    result = reverify(c.meta, c.data, c.work, verified_dir=frozen)
    assert result["cv_score"] == 1
    artifact = "artifacts/model.joblib"
    assert (frozen / "submission" / artifact).read_bytes() != (root / artifact).read_bytes()
    assert verify("hl", frozen / "submission", c.tests, tmp_path / "logs", c.data)["reward"] == 1


def test_publish_replaces_entire_incumbent(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    for stage in ("seed", "round_1"):
        verified = tmp_path / stage
        for name in ("submission", "handoff"):
            (verified / name).mkdir(parents=True)
            (verified / name / stage).write_text(stage)
        publish(verified, work)
        for name in ("submission", "handoff"):
            assert list((work / name).iterdir()) == [work / name / stage]
            assert (work / name).stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("import sklearn", "Disallowed import"),
        ("from scipy.optimize import minimize\nminimize(lambda x:x,0)", "derivative-free"),
        ("# changed", "Frozen factory changed"),
    ],
)
def test_audit(candidate, change, error, tmp_path):
    Path("submission/policy.py").write_text(POLICY + change)
    with pytest.raises(ValueError, match=error):
        reverify(candidate.meta, candidate.data, candidate.work, verified_dir=tmp_path / "verified")


def test_batch_dependence(candidate, tmp_path):
    root = Path("submission")
    (root / "policy.py").write_text(
        POLICY.replace("[1-self.q, self.q]", "[0., 1.] if len(X)==1 else [1., 0.]")
    )
    path = root / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["source_digest"] = fingerprint(root, "policy:make")
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Batch-dependent"):
        reverify(candidate.meta, candidate.data, candidate.work, verified_dir=tmp_path / "verified")


def test_internal_command_denied(monkeypatch):
    monkeypatch.setattr(cli_hl.os, "geteuid", lambda: 10001)
    with pytest.raises(PermissionError):
        cli_hl.dispatch("_reverify-candidate", {}, {})


def test_eval_policy_validates_baseline_before_cv(harbor_split, capfd):
    Path("policy.py").write_text(POLICY)
    status = run(
        cli_hl.parser(),
        cli_hl.dispatch,
        ["eval-policy", "--factory", "policy:make", "--name", "seed", "--baseline", "starter"],
    )
    out = json.loads(capfd.readouterr().out)
    assert status == 1 and "omit --baseline" in out["error"]
    assert not Path("trials/t_001").exists()
    status = run(
        cli_hl.parser(),
        cli_hl.dispatch,
        ["eval-policy", "--factory", "policy:make", "--name", "seed", "--baseline", "t_999"],
    )
    out = json.loads(capfd.readouterr().out)
    assert status == 1 and "Unknown baseline trial" in out["error"]


def test_submit_read_only_starter(candidate, tmp_path, monkeypatch):
    starter = tmp_path / "starter"
    reverify(candidate.meta, candidate.data, candidate.work, verified_dir=starter)
    for file in starter.rglob("*"):
        if file.is_file():
            file.chmod(0o444)
    monkeypatch.setattr(cli_hl.submission, "START", starter / "handoff")
    Path("ideas.md").write_text("revised")
    cli_hl.dispatch("submit", {"trial": "starter"}, candidate.meta)
    assert Path("handoff/ideas.md").read_text() == "revised"
    assert (starter / "handoff/ideas.md").read_text() == "prior"
    assert (
        reverify(candidate.meta, candidate.data, candidate.work, starter, tmp_path / "again")[
            "cv_score"
        ]
        == 0.5
    )


PERFECT = POLICY.replace(
    "return np.tile([1-self.q, self.q], (len(X), 1))",
    'x = np.nan_to_num(X["x"].to_numpy())\n        return np.column_stack([1-x, x])',
)


def evaluate(meta, code):
    Path("policy.py").write_text(code)
    return cli_hl.dispatch("eval-policy", {"factory": "policy:make", "name": "test"}, meta)


def test_prefer_explicit_over_better_unsubmitted(candidate, tmp_path):
    c = candidate
    assert evaluate(c.meta, PERFECT)["cv_score"] == 1
    Path("report.md").write_text("Written after submission")
    frozen = tmp_path / "verified"
    result = reverify(c.meta, c.data, c.work, verified_dir=frozen)
    assert result["cv_score"] == 0.5
    assert result["selected_trial"] == "t_001"
    assert result["fallback_attempts"] == 0
    assert (frozen / "handoff/report.md").read_text() == "Written after submission"
    Path("submission/artifacts/model.joblib").unlink()
    with pytest.raises(FileNotFoundError):
        reverify(c.meta, c.data, c.work, verified_dir=tmp_path / "not-recovered")


@pytest.mark.parametrize("metric", ["roc_auc", "log_loss"])
def test_fallback_order_and_replay(harbor_split, tmp_path, metric):
    c = harbor_split
    meta = dict(c.meta, cv_metric=metric)
    evaluate(meta, POLICY)
    evaluate(meta, PERFECT)
    evaluate(meta, PERFECT)
    Path("policy.py").write_text("invalid")
    Path("trials/ledger.json").write_text("broken")
    for trial in ["t_001", "t_002", "t_003"]:
        path = Path("trials") / trial / "trial.json"
        record = json.loads(path.read_text())
        record["cv_score"] = 123
        path.write_text(json.dumps(record))
    Path("ideas.md").write_text("idea")
    Path("freeze.md").symlink_to("ideas.md")
    frozen = tmp_path / "verified"
    result = reverify(meta, c.data, c.work, verified_dir=frozen)
    assert result["submission_source"] == "fallback"
    assert result["selected_trial"] == "t_002"
    assert result["fallback_attempts"] == 1 and result["evaluated_trials"] == 3
    assert result["cv_score"] == pytest.approx(1 if metric == "roc_auc" else 0)
    assert result["present_artifacts"] == ["ideas.md"]
    assert (frozen / "handoff/policy.py").read_text() == PERFECT
    assert (frozen / "submission/artifacts/model.joblib").is_file()
    if metric == "roc_auc":
        assert (
            verify("hl", frozen / "submission", c.tests, tmp_path / "logs", c.data)["reward"] == 1
        )


def test_fallback_skips_pickle_and_probe_failures(harbor_split, tmp_path):
    c = harbor_split
    local = PERFECT.replace("return Model()", "class Local(Model): pass\n    return Local()")
    evaluate(c.meta, local)
    evaluate(c.meta, PERFECT.replace('np.nan_to_num(X["x"].to_numpy())', 'X["x"].to_numpy()'))
    evaluate(c.meta, POLICY)
    result = reverify(c.meta, c.data, c.work, verified_dir=tmp_path / "verified")
    assert result["selected_trial"] == "t_003" and result["fallback_attempts"] == 3
    assert [entry["trial"] for entry in result["fallback_rejections"]] == ["t_001", "t_002"]
    assert "PicklingError" in result["fallback_rejections"][0]["reason"]
    assert "finite predictions" in result["fallback_rejections"][1]["reason"]


def test_fallback_invalid_or_incomplete(harbor_split, tmp_path):
    c = harbor_split
    verified = tmp_path / "verified"
    assert reverify(c.meta, c.data, c.work, verified_dir=verified)["submission_source"] == "none"
    evaluate(c.meta, POLICY)
    evaluate(c.meta, POLICY)
    Path("trials/t_001/policy.py").write_text("changed")
    Path("trials/t_002/oof.npz").write_bytes(b"bad")
    Path("trials/t_003").mkdir()
    Path("trials/t_004").symlink_to("t_001")
    result = reverify(c.meta, c.data, c.work, verified_dir=verified)
    assert "error" in result and not verified.exists()
    assert result["fallback_attempts"] == 0 and result["evaluated_trials"] == 2
    assert len(result["fallback_rejections"]) == 2
    Path("submission").symlink_to("missing")
    with pytest.raises(ValueError, match="regular submission"):
        reverify(c.meta, c.data, c.work, verified_dir=verified)


def test_shared_fallback_deadline(harbor_split, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from jev_harbor import reverify as verifier

    c = harbor_split
    evaluate(c.meta, POLICY)
    evaluate(c.meta, POLICY)
    now = 0

    def fail(*args):
        nonlocal now
        now += 390
        raise ValueError("slow policy")

    monkeypatch.setattr(verifier, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(verifier, "replay_and_refit", fail)
    result = reverify(c.meta, c.data, c.work, verified_dir=tmp_path / "verified")
    assert result["fallback_attempts"] == 1
    assert "deadline" in result["error"]


def test_fallback_replays_even_with_matching_oof_digest(harbor_split, tmp_path):
    c = harbor_split
    evaluate(c.meta, POLICY)
    trial = c.work / "trials/t_001"
    x = c.split[0]["x"].to_numpy(dtype=float)
    np.savez(trial / "oof.npz", predictions=np.column_stack([1 - x, x]))
    record = json.loads((trial / "trial.json").read_text())
    record["oof_digest"] = hashlib.sha256((trial / "oof.npz").read_bytes()).hexdigest()
    (trial / "trial.json").write_text(json.dumps(record))
    frozen = tmp_path / "verified"
    result = reverify(c.meta, c.data, c.work, verified_dir=frozen)
    assert result["cv_score"] == 0.5
    assert result["oof_digest"] != record["oof_digest"]
    with np.load(frozen / "handoff/oof.npz", allow_pickle=False) as archive:
        assert np.allclose(archive["predictions"], 0.5)


def test_hl_protocol_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        cli_hl.parser().parse_args(["--protocol"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == "harbor-pi-hl-v2"


def test_fallback_skips_malformed_factory(harbor_split, tmp_path):
    c = harbor_split
    evaluate(c.meta, POLICY)
    evaluate(c.meta, PERFECT)
    path = Path("trials/t_002/trial.json")
    path.write_text(json.dumps({**json.loads(path.read_text()), "factory": None}))
    result = reverify(c.meta, c.data, c.work, verified_dir=tmp_path / "verified")
    assert result["selected_trial"] == "t_001"
    assert [r["trial"] for r in result["fallback_rejections"]] == ["t_002"]


def test_explicit_rerun_of_fallback_starter(harbor_split, tmp_path):
    c = harbor_split
    evaluate(c.meta, POLICY)
    starter = tmp_path / "starter"
    assert reverify(c.meta, c.data, c.work, verified_dir=starter)["submission_source"] == "fallback"

    # Same frozen trial ID, code and OOF, but explicitly submitted this time.
    cli_hl.dispatch("submit", {"trial": "t_001"}, c.meta)
    result = reverify(c.meta, c.data, c.work, starter, tmp_path / "rerun")
    assert result["submission_source"] == "explicit"
    assert result["selected_trial"] == "t_001"
