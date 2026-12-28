import json
import os

import pytest

from jev_tabular.agent_runtime.submission import files
from jev_tabular.backends.tree_agent.docker_sandbox import TrainingSandbox, extract_bundle, image_id
from jev_tabular.config import AgentConfig


def test_no_link_or_traversal(tmp_path):
    (tmp_path / "link").symlink_to("/etc/passwd")
    with pytest.raises(ValueError):
        files(tmp_path, 1024)
    header = json.dumps([["../outside", 0]]).encode()
    with pytest.raises(ValueError):
        extract_bundle(
            len(header).to_bytes(4, "big") + header, tmp_path / "bundle", {"max_bundle_mb": 1}
        )
    assert not (tmp_path / "outside").exists()


@pytest.mark.skipif(not os.getenv("JEV_DOCKER_TEST"), reason="opt-in Docker test")
def test_network_filesystem_limits_and_timeout(tmp_path):
    cfg = AgentConfig()
    audit = []
    code = """import os,socket,pathlib
assert 'OPENAI_API_KEY' not in os.environ
assert pathlib.Path('/sys/fs/cgroup/pids.max').read_text().strip()=='256'
assert not pathlib.Path('/test_data').exists()
for location in ['/data/probe','/opt/probe']:
    try: pathlib.Path(location).touch()
    except OSError: pass
    else: raise AssertionError(location)
for address in [('127.0.0.1',80),('192.0.2.1',80),('example.invalid',443)]:
    try: socket.create_connection(address,timeout=1)
    except OSError: pass
    else: raise AssertionError(address)
"""
    with (
        pytest.raises(TimeoutError),
        TrainingSandbox(cfg, image_id(cfg.docker_image), {"/data": tmp_path}, audit) as box,
    ):
        status, data = box.execute(["python", "-c", code], 10, 4096)
        assert status == 0, data
        box.execute(["sleep", "10"], 0.2, 128)
    assert audit[0]["removed"]


def test_large_duplex_and_early_exit(monkeypatch):
    import subprocess
    import sys

    popen = subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", lambda args, **kw: popen(args[4:], **kw))
    box = TrainingSandbox(AgentConfig(), "local", {}, [])
    request = b"x" * 500000
    script = "import sys; sys.stdout.buffer.write(b'y'*500000); sys.stdout.flush(); assert len(sys.stdin.buffer.read())==500000"
    assert box.execute([sys.executable, "-c", script], 5, 100, request) == (0, b"y" * 100)
    assert box.execute([sys.executable, "-c", "print('failed');exit(1)"], 5, 100, request) == (
        1,
        b"failed\n",
    )


def test_run_python_retains_tail(monkeypatch):
    import subprocess
    import sys

    popen = subprocess.Popen
    code = (
        "import os; os.write(2,b'x'*500000); print('final print'); raise ValueError('final error')"
    )
    monkeypatch.setattr(
        subprocess, "Popen", lambda args, **kw: popen([sys.executable, "-u", "-c", code], **kw)
    )
    box = TrainingSandbox(AgentConfig(max_tool_output_chars=512), "local", {}, [])
    ok, text = box.tool("run_python", {}, 5)
    assert not ok and len(text) == 512
    assert "final print" in text and text.endswith("ValueError: final error\n")


@pytest.mark.skipif(not os.getenv("JEV_DOCKER_TEST"), reason="opt-in Docker test")
def test_structured_tuning_in_sandbox(tmp_path):
    import pandas as pd

    cfg = AgentConfig(cpus=2)
    tmp_path.chmod(0o755)
    meta = {
        "classes": [0, 1],
        "seed": 1,
        "cv_folds": 5,
        "cv_metric": "roc_auc",
        "max_tool_output_chars": cfg.max_tool_output_chars,
    }
    (tmp_path / "task_meta.json").write_text(json.dumps(meta))
    pd.DataFrame({"x": range(100)}).to_parquet(tmp_path / "X_train.parquet")
    pd.DataFrame({"y": [0, 1] * 50}).to_parquet(tmp_path / "y_train.parquet")
    with TrainingSandbox(cfg, image_id(cfg.docker_image), {"/data": tmp_path}, []) as box:
        args = {
            "family": "xgboost",
            "params": {"use_label_encoder": False, "n_estimators": 2},
            "n_trials": 40,
        }
        ok, text = box.tool("tune_tree_model", args, 120)
        assert ok, text
        record = json.loads(text)
        assert record["n_trials_completed"] == 40 and len(record["leaderboard"]) == 10
        assert list(record)[:4] == ["handle", "cv_score", "train_score", "fold_scores"]
        ok, text = box.tool("list_models", {}, 30)
        assert ok, text
        summary = json.loads(text)["models"][0]
        assert summary["handle"] == record["handle"] and "leaderboard" not in summary
        code = "import os; os.write(2,b'x'*100000); print('last print'); raise ValueError('last error')"
        ok, text = box.tool("run_python", {"code": code}, 30)
        assert not ok and "last print" in text and text.endswith("ValueError: last error\n")


@pytest.mark.parametrize("status", [124, 137])
def test_tool_timeout_is_recoverable(monkeypatch, status):
    box = TrainingSandbox(AgentConfig(), "local", {}, [])

    def execute(argv, timeout, limit, request):
        assert argv[:4] == ["/usr/bin/timeout", "--signal=TERM", "--kill-after=5", "120"]
        assert timeout > 125
        return status, b"partial"

    monkeypatch.setattr(box, "execute", execute)
    assert box.tool("run_python", {}, 120) == (
        False, "Tool timed out after 120s; use faster parameters or submit an existing model."
    )


def test_wall_deadline_is_fatal(monkeypatch):
    import time

    from jev_tabular.errors import error_details

    box = TrainingSandbox(AgentConfig(), "local", {}, [])
    box.deadline = time.monotonic() + 2

    def execute(argv, timeout, limit, request):
        assert 0 < timeout <= 2
        box.deadline = 0
        return 124, b""

    monkeypatch.setattr(box, "execute", execute)
    with pytest.raises(TimeoutError) as exc:
        box.tool("run_python", {}, 120)
    assert error_details(exc.value)["message"] == "Agent wall-clock budget exhausted"


@pytest.mark.skipif(not os.getenv("JEV_DOCKER_TEST"), reason="opt-in Docker test")
def test_docker_tool_timeout_recovery(tmp_path):
    import pandas as pd

    cfg = AgentConfig()
    tmp_path.chmod(0o755)
    (tmp_path / "task_meta.json").write_text('{"classes":[0,1],"seed":1,"max_tool_output_chars":4096}')
    pd.DataFrame({"x": [1, 2]}).to_parquet(tmp_path / "X_train.parquet")
    pd.DataFrame({"y": [0, 1]}).to_parquet(tmp_path / "y_train.parquet")
    with TrainingSandbox(cfg, image_id(cfg.docker_image), {"/data": tmp_path}, []) as box:
        code = """import subprocess
child = subprocess.Popen(['sleep', '60'])
with open('/work/child', 'w') as f:
    f.write(str(child.pid))
child.wait()
"""
        ok, text = box.tool("run_python", {"code": code}, 5)
        assert not ok and "Tool timed out after 5s" in text
        check = """from pathlib import Path
pid = Path('/work/child').read_text()
stat = Path('/proc') / pid / 'stat'
assert not stat.exists() or stat.read_text().split()[2] == 'Z'
"""
        ok, text = box.tool("run_python", {"code": check}, 10)
        assert ok, text


def test_cancel_during_tool(monkeypatch):
    import subprocess
    from concurrent.futures import Future
    from unittest.mock import MagicMock

    from jev_tabular.errors import SandboxTimeoutError

    box = TrainingSandbox(AgentConfig(), "local", {}, [])
    box.stop = Future()
    box.stop.add_done_callback(box.interrupt)
    proc = MagicMock()
    proc.__enter__.return_value = proc
    proc.wait.return_value = -9
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: proc)

    def read(size):
        if not box.stop.done():
            box.stop.set_result(None)
        return b""

    proc.stdout.read.side_effect = read
    with pytest.raises(SandboxTimeoutError, match="Agent stopped"):
        box.tool("run_python", {}, 5)
    proc.kill.assert_called_once()
    assert box._active is None
