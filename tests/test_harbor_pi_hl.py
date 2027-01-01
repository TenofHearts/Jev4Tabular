import asyncio
import json
import os
import shutil
import subprocess
from importlib.resources import files
from types import SimpleNamespace

import pytest


class FakeEnvironment:
    def __init__(self, metric, scores):
        self.metric, self.scores = metric, scores
        self.commands, self.sessions, self.stages = [], [], []
        self.active = self.peak = 0
        self.uploads = {}
        self.outcomes = {}
        self.fallbacks = set()
        self.protocol = "harbor-pi-hl-v2"
        self.verify_timeouts = []
        self.hosts = ["example.org", "api.openai.com", "api.anthropic.com"]
        self.network_policy = SimpleNamespace(network_mode="allowlist", allowed_hosts=self.hosts)

    async def upload_file(self, source, path):
        assert source.stat().st_mode & 0o777 == (
            0o600 if path.endswith("tournament.json") else 0o644
        )
        self.uploads[path] = source.read_text()
        if path.endswith("tournament.json"):
            self.stages.append(json.loads(self.uploads[path]))

    async def exec(self, command, user, env=None, cwd=None, timeout_sec=None):
        self.commands.append(command)
        out = ""
        if "jev-hl --protocol" in command:
            out = self.protocol
        if "cat /data/" in command:
            out = json.dumps(
                {"cv_metric": self.metric, "eval_timeout_seconds": 65, "allowed_hosts": self.hosts}
            )
        if "pi -p" in command:
            assert user is None and env["PI_OFFLINE"] == "1"
            self.sessions.append((cwd, env, command))
            self.active += 1
            self.peak = max(self.peak, self.active)
            await asyncio.sleep(0)
            self.active -= 1
            if cwd in self.outcomes:
                code, stderr = self.outcomes[cwd]
                return SimpleNamespace(
                    return_code=code, stdout=stderr if not code else "", stderr=stderr
                )
        if "_reverify-candidate" in command:
            assert user == "root"
            self.verify_timeouts.append(timeout_sec)
            key = command.split("/var/lib/jev/")[1].split()[0]
            if key not in self.scores:
                raise RuntimeError("bad bundle")
            score, size = self.scores[key]
            source = "fallback" if key in self.fallbacks else "explicit"
            out = json.dumps({"cv_score": score, "bundle_bytes": size, "submission_source": source})
        return SimpleNamespace(return_code=0, stdout=out, stderr="")


@pytest.fixture
def agents(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    for key in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    pytest.importorskip("harbor")
    from harbor.models.agent.context import AgentContext

    from jev_harbor.agents.pi_hl import PiHLAgent
    from jev_harbor.agents.pi_ml import PiMLAgent

    return PiMLAgent, PiHLAgent, AgentContext


@pytest.mark.parametrize(("metric", "winner"), [("roc_auc", "cand_1"), ("rmse", "cand_0")])
def test_portfolio_and_retention(agents, tmp_path, metric, winner):
    _, HL, Context = agents
    scores = {
        "seed/seed": (0.9, 1),
        "round_1/cand_0": (0.2, 1),
        "round_1/cand_1": (0.8, 1),
        "round_1/cand_2": (0.8, 1),
        "round_1/cand_3": (0.8, 2),
    }
    env = FakeEnvironment(metric, scores)
    agent = HL(
        logs_dir=tmp_path,
        model_name="custom/model",
        base_url="https://example.org/v1",
        api_key_env="EXAMPLE_KEY",
        extra_env={"EXAMPLE_KEY": "dummy"},
        candidate_concurrency=2,
    )
    asyncio.run(agent.run("test", env, Context()))
    assert env.peak == 2 and len(env.sessions) == 9 and len(env.stages) == 3
    assert env.stages[-1]["winner"] == f"round_1/{winner}"
    assert all("error" in r for r in env.stages[-1]["stages"][-1]["candidates"])
    assert [r["variant"] for r in env.stages[1]["stages"][1]["candidates"]] == [
        "base",
        "base",
        "extended",
        "extended",
    ]
    assert "revised" == env.stages[-1]["stages"][-1]["candidates"][-1]["variant"]
    assert [cmd.split()[-1] for cmd in env.commands if "-m jev_harbor.reverify " in cmd] == [
        "/var/lib/jev/seed/seed",
        f"/var/lib/jev/round_1/{winner}",
    ]
    assert sum(".jsonl.sealed" in cmd for cmd in env.commands) == 9
    for target in ["/start", "/seed"]:
        assert any(
            f"chmod -R u=rX,g=rX,o= {target}" in cmd and "root:agent" in cmd for cmd in env.commands
        )
    assert sum("--starter-dir /start" in cmd for cmd in env.commands) == 8
    registry = env.uploads["/opt/pi-agent/models.json"]
    assert "dummy" not in registry
    assert not json.loads(registry)["providers"]["custom"]["models"][0]["compat"]["supportsStore"]


def test_reject_old_image_before_session(agents, tmp_path):
    _, HL, Context = agents
    env = FakeEnvironment("roc_auc", {})
    env.protocol = "harbor-pi-hl-v1"
    agent = HL(logs_dir=tmp_path, model_name="openai/test")
    with pytest.raises(RuntimeError, match="Expected harbor-pi-hl-v2"):
        asyncio.run(agent.run("test", env, Context()))
    assert not env.sessions and not env.stages


def test_failed_seed(agents, tmp_path):
    _, HL, Context = agents
    agent = HL(logs_dir=tmp_path, model_name="openai/model", extra_env={"OPENAI_API_KEY": "dummy"})
    with pytest.raises(RuntimeError, match="Seed verification failed"):
        asyncio.run(agent.run("test", FakeEnvironment("log_loss", {}), Context()))


@pytest.mark.parametrize("stop", [None, "timeout", "turn_limit"])
def test_ml_and_context(agents, tmp_path, stop):
    from harbor.trial.trial import Trial

    ML, _, Context = agents
    agent = ML(
        logs_dir=tmp_path,
        model_name="anthropic/test",
        extra_env={"ANTHROPIC_API_KEY": "dummy"},
        reasoning_effort="low",
        max_turns=2,
    )
    env = FakeEnvironment("roc_auc", {})
    if stop:
        env.outcomes["/work"] = (124 if stop == "timeout" else 0, stop)
    context = Context()
    asyncio.run(agent.run("model", env, context))
    assert context.is_empty()
    [(cwd, settings, command)] = env.sessions
    assert cwd == "/work" and "pi_ml.jsonl" in command and "--thinking low" in command
    assert settings["ANTHROPIC_API_KEY"] == "dummy"
    events = [
        {"type": "message_end", "message": {"role": "user", "content": "hello"}},
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "done"}],
                "usage": {
                    "input": 4,
                    "cacheRead": 3,
                    "cacheWrite": 1,
                    "output": 5,
                    "cost": {"total": 0.1},
                },
            },
        },
    ]
    for name in ("seed_seed", "round_1_cand_0"):
        (tmp_path / f"{name}.jsonl").write_text("\n".join(map(json.dumps, events)))
    Trial._populate_agent_context(SimpleNamespace(agent=agent, user_agent=None), context)
    assert context.metadata.get("session_stop") == stop
    assert (context.n_input_tokens, context.n_output_tokens, context.n_cache_tokens) == (16, 10, 6)
    assert context.cost_usd == 0.2 and context.metadata["turns"] == 2
    assert len(json.loads((tmp_path / "trajectory.json").read_text())["steps"]) == 4


@pytest.mark.parametrize("provider", ["openai", "custom"])
def test_reject_automatic_inference_host(agents, tmp_path, provider, monkeypatch):
    ML, _, Context = agents
    monkeypatch.setenv("OPENAI_BASE_URL", "https://other.example.org/v1")
    agent = ML(
        logs_dir=tmp_path, model_name=f"{provider}/test", extra_env={"OPENAI_API_KEY": "dummy"}
    )
    env = FakeEnvironment("roc_auc", {})
    env.network_policy.allowed_hosts = [*env.hosts, "other.example.org"]
    with pytest.raises(ValueError, match="allowlist"):
        asyncio.run(agent.run("test", env, Context()))
    assert not env.sessions and not env.uploads
    env.network_policy.allowed_hosts = env.hosts
    with pytest.raises(ValueError, match="allowlist"):
        asyncio.run(agent.run("test", env, Context()))
    assert not env.sessions and not env.uploads


def test_native_credentials_stay_with_provider(agents, tmp_path, monkeypatch):
    ML, _, Context = agents
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.org/v1")
    agent = ML(
        logs_dir=tmp_path, model_name="anthropic/test", extra_env={"ANTHROPIC_API_KEY": "dummy"}
    )
    env = FakeEnvironment("roc_auc", {})
    asyncio.run(agent.run("test", env, Context()))
    assert "/opt/pi-agent/models.json" not in env.uploads
    assert "--provider anthropic" in env.sessions[0][2]
    assert "JEV_API_KEY" not in env.sessions[0][1]


def test_setup_locks_log_dirs_before_agent_command(agents, tmp_path):
    ML, _, _ = agents
    agent = ML(logs_dir=tmp_path, model_name="openai/test")
    env = FakeEnvironment("roc_auc", {})
    asyncio.run(agent.setup(env))
    protected = next(i for i, cmd in enumerate(env.commands) if "/logs/verifier" in cmd)
    lock = env.commands[protected]
    assert "/logs/agent" in lock and "chown root:root" in lock and "chmod 755" in lock
    assert any("jev_harbor.isolation --preflight" in cmd for cmd in env.commands)
    assert protected < next(i for i, cmd in enumerate(env.commands) if "pi --version" in cmd)


@pytest.mark.parametrize("effort", ["low", "xhigh", "max"])
def test_harbor_preflight_and_custom_endpoint(agents, tmp_path, effort):
    from harbor.agents.factory import AgentFactory
    from harbor.models.trial.config import AgentConfig

    ML, HL, _ = agents
    for cls in (ML, HL):
        config = AgentConfig(
            name=cls.import_path(),
            model_name="custom/test",
            kwargs={
                "api_key_env": "EXAMPLE_KEY",
                "base_url": "https://example.org/v1",
                "reasoning_effort": effort,
                "model_api": "openai-responses",
                "max_tokens": 2500,
            },
            env={"EXAMPLE_KEY": "dummy"},
        )
        AgentFactory.run_preflight(config)
        agent = AgentFactory.create_agent_from_config(config, logs_dir=tmp_path)
        assert agent.options.skip_install
        env = FakeEnvironment("roc_auc", {})
        old = os.umask(0o077)
        try:
            asyncio.run(agent.prepare(env))
        finally:
            os.umask(old)
        custom = json.loads(env.uploads["/opt/pi-agent/models.json"])["providers"]["custom"]
        assert custom["api"] == "openai-responses"
        assert custom["models"][0]["maxTokens"] == 2500
        expected = None if effort == "low" else {effort: effort}
        assert custom["models"][0].get("thinkingLevelMap") == expected
        assert custom["apiKey"] == "$JEV_API_KEY"


def test_timeout_after_submission(agents, tmp_path):
    ML, HL, Context = agents
    kwargs = {
        "logs_dir": tmp_path,
        "model_name": "openai/test",
        "extra_env": {"OPENAI_API_KEY": "dummy"},
    }
    env = FakeEnvironment("roc_auc", {"seed/seed": (0.5, 10), "round_1/cand_0": (0.8, 9)})
    env.outcomes = {"/work/tournament/round_1/cand_0": (124, "timeout"), "/work": (124, "timeout")}
    agent = HL(**kwargs, hl_rounds=1, hl_candidates_per_round=1)
    assert agent.options.max_turns is None and agent.options.session_timeout_sec == 900
    asyncio.run(agent.run("test", env, Context()))
    assert env.verify_timeouts == [160, 160]
    assert "/opt/pi-agent/max-turns.ts" not in env.uploads
    for _, settings, cmd in env.sessions:
        assert "--extension /opt/pi-agent/budget.ts" in cmd and "max-turns" not in cmd
        assert "900 seconds" in settings["JEV_PROMPT"]
    assert env.stages[-1]["protocol"] == "harbor-pi-hl-v2"
    assert env.stages[-1]["winner"] == "round_1/cand_0"
    assert env.stages[-1]["stages"][1]["candidates"][0]["session_stop"] == "timeout"
    agent = ML(**kwargs)
    assert agent.options.max_turns == 40
    context = Context()
    asyncio.run(agent.run("test", env, context))
    assert context.is_empty()
    agent.populate_context_post_run(context)
    assert context.metadata["session_stop"] == "timeout"


@pytest.mark.parametrize(
    ("message", "exception"),
    [
        ("429 rate limit exceeded", "ApiRateLimitError"),
        ("503 overloaded", "ApiOverloadedError"),
        ("API Error: 502 Bad Gateway", "UnknownApiError"),
        ("invalid_api_key", "AgentAuthenticationError"),
        ("insufficient_quota", "ApiUsageLimitError"),
        ("model_not_found", "ModelNotFoundError"),
    ],
)
def test_fatal_provider_failure_is_not_a_candidate_loss(agents, tmp_path, message, exception):
    from harbor.agents.installed import base

    _, HL, Context = agents
    env = FakeEnvironment("roc_auc", {"seed/seed": (0.5, 10)})
    env.outcomes["/work/tournament/round_1/cand_0"] = (1, message)
    agent = HL(logs_dir=tmp_path, model_name="openai/test", extra_env={"OPENAI_API_KEY": "dummy"})
    with pytest.raises(getattr(base, exception)):
        asyncio.run(agent.run("test", env, Context()))
    assert len(env.sessions) == 2 and len(env.stages) == 1
    assert len(env.verify_timeouts) == 1
    published = next(i for i, cmd in enumerate(env.commands) if "-m jev_harbor.reverify " in cmd)
    sealed = next(i for i, cmd in enumerate(env.commands) if "seed_seed.jsonl.sealed" in cmd)
    second = env.commands.index(env.sessions[1][2])
    assert sealed < published < second
    assert any("round_1_cand_0.jsonl.sealed" in cmd for cmd in env.commands[second:])


def test_exclusive_hl_prompts(agents):
    from jev_harbor.agents.pi_hl import prompt
    from jev_tabular.backends.hl_agent.prompts import ORIGINAL, REVISED

    skill = files("jev_harbor").joinpath("skills/hl-hypothesis/SKILL.md").read_text()
    assert "## ORIGINAL" not in skill and "## REVISED" not in skill
    assert "Minimal discriminating experiment" not in skill
    for number, variant in enumerate(["seed", "base", "extended", "revised"]):
        text = skill + prompt("training", number, variant)
        assert text.count(ORIGINAL) == int(variant != "revised")
        assert text.count(REVISED) == int(variant == "revised")


@pytest.mark.skipif(not shutil.which("node"), reason="Node is needed for the Pi stream filter")
def test_pi_pipeline(agents, tmp_path):
    from harbor.agents.installed.base import ApiRateLimitError, NonZeroAgentExitCodeError

    from jev_harbor.agents.pi_common import SessionTimeout, pi_command

    ML, _, _ = agents
    agent = ML(logs_dir=tmp_path, model_name="openai/test")
    log = tmp_path / "pi.jsonl"

    def run(script):
        command = pi_command(["bash", "-c", script], log)
        return subprocess.run(
            ["bash", "-o", "pipefail", "-c", command],
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "JEV_PROMPT": "hello"},
        )

    failure = json.dumps(
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "stopReason": "error",
                "errorMessage": "429 rate limit exceeded",
            },
        }
    )
    result = run(f"""echo '{{"type":"message_update"}}'
echo '{{"type":"tool_execution_update"}}'
echo '{failure}'
echo diagnostic >&2
head -c 12000 /dev/zero | tr '\\0' 'x'
echo""")
    assert result.returncode != 0 and len(result.stderr) == 8192
    assert "diagnostic" in log.read_text() and "update" not in log.read_text()
    failed = SimpleNamespace(
        return_code=result.returncode, stdout=result.stdout, stderr=result.stderr
    )
    assert isinstance(agent._classify_exec_error("pi -p", failed), ApiRateLimitError)
    assert (
        run(f"""echo '{failure}'
echo '{{"type":"message_end","message":{{"role":"assistant","stopReason":"stop"}}}}'""").returncode
        == 0
    )
    failed.stderr = json.dumps(
        {"type": "message_end", "message": {"role": "toolResult", "content": "invalid_api_key"}}
    )
    assert type(agent._classify_exec_error("pi -p", failed)) is NonZeroAgentExitCodeError
    assert run("exit 124").returncode == 124
    assert run("echo unexpected >&2; exit 7").returncode == 7
    marker = """echo '{"type":"jev_turn_limit"}' >&2"""
    result = run(f"{marker}; exit 1")
    assert result.returncode == 0 and result.stdout.strip() == "turn_limit"
    abort = failure.replace("429 rate limit exceeded", "This operation was aborted")
    result = run(f"{marker}; echo '{abort}'; exit 1")
    assert result.returncode == 0 and result.stdout.strip() == "turn_limit"
    assert run(f"echo '{abort}'").returncode == 1
    assert run(f"{marker}; echo '{failure}'").returncode == 1

    # Check the actual PIPESTATUS and diagnostic tail from GNU timeout.
    killed = run("""exec timeout --verbose -k 0.1 0.2 bash -c 'trap "" TERM; sleep 3'""")
    assert killed.returncode == 137
    failed.return_code = killed.returncode
    failed.stderr = killed.stderr
    assert isinstance(agent._classify_exec_error("pi -p", failed), SessionTimeout)
    failed.stderr = "Killed"
    assert type(agent._classify_exec_error("pi -p", failed)) is NonZeroAgentExitCodeError

    from harbor.agents.installed.base import ApiOverloadedError, ModelNotFoundError

    failed.return_code = 1
    failed.stderr = json.dumps(
        {
            "error": (
                'API Error: 503: {"code":"model_not_found",'
                '"message":"no distributor channel available"}'
            )
        }
    )
    assert isinstance(agent._classify_exec_error("pi -p", failed), ApiOverloadedError)
    failed.stderr = json.dumps({"error": 'API Error: 404: {"code":"model_not_found"}'})
    assert isinstance(agent._classify_exec_error("pi -p", failed), ModelNotFoundError)


@pytest.mark.skipif(not shutil.which("node"), reason="Node is needed for the Pi extension")
def test_live_budget(agents, tmp_path):
    from jev_harbor.agents.pi_common import budget_feedback

    if subprocess.run(
        ["node", "--experimental-strip-types", "-e", ""], capture_output=True, check=False
    ).returncode:
        pytest.skip("Host Node lacks --experimental-strip-types")
    path = tmp_path / "budget.mts"
    path.write_text(budget_feedback(900))
    script = """
import setup from "./budget.mts";
setup({on(name, fn) {
    if (name !== "tool_result") throw new Error(name);
    for (const seconds of [0, 100.1, 903]) {
        process.uptime = () => seconds;
        console.log(JSON.stringify(fn({content: [{type:"text", text:"preserved"}]})));
    }
    for (const event of [undefined, {}, {content: null}, {content: []}, {content: "error"}]) {
        const result = fn(event);
        if (result.content.length !== 1 || !result.content[0].text.includes("0 seconds remaining"))
            throw new Error("Missing or malformed budget feedback");
    }
}});
"""
    out = subprocess.check_output(
        ["node", "--experimental-strip-types", "--input-type=module", "-e", script],
        cwd=tmp_path,
        text=True,
    )
    for line, left in zip(out.splitlines(), [900, 799, 0], strict=True):
        content = json.loads(line)["content"]
        assert content[0]["text"] == "preserved"
        assert f"{left} seconds remaining" in content[1]["text"]


@pytest.mark.parametrize(("metric", "gain"), [("roc_auc", 0.1), ("rmse", -0.1), ("log_loss", -0.1)])
def test_fallback_requires_strict_verified_improvement(agents, tmp_path, metric, gain):
    _, HL, Context = agents
    scores = {"seed/seed": (0.5, 100)}
    scores.update({f"round_1/cand_{i}": (0.5 - gain, 1) for i in range(4)})
    scores["round_1/cand_1"] = (0.5, 1)  # A smaller tied fallback must not win.
    scores["round_2/cand_0"] = (0.5 + gain, 200)
    scores["round_2/cand_1"] = (0.5 - gain, 1)
    env = FakeEnvironment(metric, scores)
    env.fallbacks = set(scores)
    for key in env.fallbacks:
        env.outcomes[f"/work/tournament/{key}"] = (124, "timeout")
    agent = HL(logs_dir=tmp_path, model_name="openai/test", extra_env={"OPENAI_API_KEY": "dummy"})
    asyncio.run(agent.run("test", env, Context()))
    _, first, second = env.stages[-1]["stages"]
    assert first["winner"] == "seed/seed"
    assert all(r["retained_starter_key"] == "seed/seed" for r in first["candidates"])
    assert first["candidates"][0]["cv_score"] == 0.5 - gain
    assert second["winner"] == "round_2/cand_0"
    assert "retained_starter_key" not in second["candidates"][0]
    assert sum("cp -r /var/lib/jev/seed/seed /start" in cmd for cmd in env.commands) == 2
    assert not any("-m jev_harbor.reverify /var/lib/jev/round_1" in cmd for cmd in env.commands)


def test_budget_transcript_check(tmp_path):
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts/check_hl_budget.py"
    log = tmp_path / "seed_seed.jsonl"
    marker = "[Benchmark budget: 885 seconds remaining]"

    def message(role):
        return json.dumps(
            {
                "type": "message_end",
                "message": {"role": role, "content": [{"type": "text", "text": "\n" + marker}]},
            }
        )

    log.write_text(message("assistant") + "\n" + message("user") + "\n")
    cmd = [sys.executable, str(script), str(log)]
    assert subprocess.run(cmd, check=False).returncode != 0
    log.write_text("plain stderr\n" + message("toolResult") + "\n")
    assert marker in subprocess.check_output(cmd, text=True)
