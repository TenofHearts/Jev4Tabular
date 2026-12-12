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
