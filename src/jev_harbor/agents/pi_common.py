"""Offline Pi sessions using Harbor's installed-agent lifecycle and ATIF converter."""

import json
import shlex
import tempfile
from pathlib import Path
from typing import ClassVar, Literal
from urllib.parse import urlsplit

from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import (
    AgentAuthenticationError,
    ApiOverloadedError,
    ApiRateLimitError,
    ApiUsageLimitError,
    ErrorPattern,
    ModelNotFoundError,
    NonZeroAgentExitCodeError,
    filter_jsonl_events,
)
from harbor.agents.installed.pi import Pi, PiOptions
from harbor.environments.base import ExecResult
from harbor.models.task.config import NetworkMode
from harbor.utils.path_safety import write_text_no_follow
from harbor.utils.trajectory_utils import format_trajectory_json
from pydantic import AliasChoices, Field

from ..models_config import models_config

# Pi 1.12 prints terminal provider errors as JSON even on exit 0. Keep Harbor's
# delta filtering, but surface only the last assistant failure after Pi retries.
_LOG_FILTER = r"""
const fs = require("node:fs");
const lines = require("node:readline").createInterface({input: process.stdin, crlfDelay: Infinity});
let failure, limited = false, timedOut = false;
lines.on("line", line => {
    let event;
    try { event = JSON.parse(line); } catch { /* plain stderr */ }
    if (event?.type === "message_update" || event?.type === "tool_execution_update") return;
    if (event?.type === "message_end" && event.message?.role === "assistant") {
        failure = event.message.stopReason === "error"
            ? event.message.errorMessage || "unknown provider failure" : null;
    }
    if (event?.type === "jev_turn_limit") limited = true;
    if (line.startsWith("timeout: sending signal TERM to command ")) timedOut = true;
    fs.writeFileSync(1, line + "\n");
});
lines.on("close", () => {
    // Pi can report an intentional abort as an assistant error.
    if ((limited || timedOut) && failure === "This operation was aborted") failure = null;
    if (failure) {
        // agent_end can be much larger than the diagnostic tail.
        fs.writeFileSync(1, JSON.stringify({error: "API Error: " + failure}) + "\n");
        process.exitCode = 1;
    } else if (limited) {
        process.exitCode = 42;
    }
});
""".strip()


def turn_guard(limit):
    # Mark our own abort explicitly. A generic exit 1 may be a provider failure.
    return f"""export default function (pi: any) {{
  let turns = 0;
  pi.on("turn_end", (event: any, ctx: any) => {{
    if (++turns >= {limit} && event?.message?.stopReason !== "error") {{
      process.stderr.write('{{"type":"jev_turn_limit"}}\\n');
      ctx.abort();
    }}
  }});
}}
"""


def budget_feedback(seconds):
    # A new Pi process starts under GNU timeout for every candidate. Its monotonic
    # uptime includes inference and tool latency, even before the first tool call.
    return f"""export default function (pi: any) {{
  pi.on("tool_result", (event: any) => {{
    const content = Array.isArray(event?.content) ? event.content : [];
    const left = Math.max(0, Math.floor({seconds} - process.uptime()));
    const text = "\\n[Benchmark budget: " + left + " seconds remaining]";
    return {{content: [...content, {{type: "text", text}}]}};
  }});
}}
"""


def pi_command(args, log):
    # Docker's Harbor adapter uses bash. Capture PIPESTATUS immediately, before
    # the successful log writer can mask the timeout or Pi exit status.
    return (
        'prompt="$JEV_PROMPT"; unset JEV_PROMPT; '
        f'printf "%s" "$prompt" | {shlex.join(args)} 2>&1 | '
        f"node -e {shlex.quote(_LOG_FILTER)} > {shlex.quote(str(log))}; "
        'codes=("${PIPESTATUS[@]}"); status=${codes[1]}; filter=${codes[2]}; '
        'if [ "$filter" = 42 ]; then echo turn_limit; exit 0; fi; '
        'if [ "$filter" != 0 ]; then status=$filter; fi; '
        f'if [ "$status" != 0 ]; then tail -c 8192 {shlex.quote(str(log))} >&2; fi; '
        'exit "$status"'
    )


class SessionTimeout(NonZeroAgentExitCodeError):
    """GNU timeout stopped Pi. The independent verifier decides bundle validity."""


class Options(PiOptions):
    max_turns: int | None = Field(default=40, ge=1)
    session_timeout_sec: int = Field(default=600, ge=1)
    api_key_env: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    model_api: Literal["openai-completions", "openai-responses"] | None = Field(
        default=None, validation_alias=AliasChoices("model_api", "api")
    )
    max_tokens: int = Field(default=8192, ge=1)
    supports_developer_role: bool = False
    supports_store: bool = False


async def upload(environment, path, text, *, private=False):
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / Path(path).name
        source.write_text(text)
        # The registry contains only variable references. Both it and the
        # extension must remain readable when the host has umask 0077.
        source.chmod(0o600 if private else 0o644)
        await environment.upload_file(source, str(path))


def validate_endpoint(endpoint, provider, policy, meta):
    # Harbor adds inferred model endpoints to the running network policy.
    # The generated task's original list must remain an upper bound.
    allowed = {host.lower() for host in meta.get("allowed_hosts", [])}
    active = {host.lower() for host in policy.allowed_hosts}
    if endpoint:
        url = urlsplit(endpoint)
        if (
            url.scheme not in ("https", "http")
            or url.username is not None
            or "\\" in endpoint
            or not url.hostname
        ):
            raise ValueError("Invalid inference endpoint")
        host = url.hostname
    else:
        host = {
            "openai": "api.openai.com",
            "anthropic": "api.anthropic.com",
            "google": "generativelanguage.googleapis.com",
        }.get(provider)
    if policy.network_mode != NetworkMode.ALLOWLIST or not active <= allowed or host not in active:
        raise ValueError("Inference endpoint or runtime network policy violates the task allowlist")


class InstalledPi(Pi):
    ERROR_PATTERNS: ClassVar[list[ErrorPattern]] = [
        *Pi.ERROR_PATTERNS,
        ErrorPattern(r"\binsufficient_quota\b|exceeded your current quota", ApiUsageLimitError),
        ErrorPattern(r"(?:^|HTTP |API Error: )429\b|rate_limit_exceeded", ApiRateLimitError),
        ErrorPattern(r"(?:^|HTTP |API Error: )401\b|no api key found", AgentAuthenticationError),
        ErrorPattern(r"model_not_found|model .{0,100} not found", ModelNotFoundError),
        ErrorPattern(r"(?m)(?:^|HTTP |API Error: )503\b.*", ApiOverloadedError),
    ]
    options_model = Options
    capabilities = AgentCapabilities(base_url=True, reasoning_effort=True, atif=True)
    NATIVE_NESTED_LOG_GLOBS = ()

    def __init__(self, *args, skip_install=True, api=None, **kwargs):
        if api is not None:
            kwargs["model_api"] = api
        super().__init__(*args, skip_install=skip_install, **kwargs)

    @classmethod
    def resolve_model_connection_config(cls, model_name, resolve_env, **options):
        kwargs = options.get("kwargs") or {}
        if kwargs.get("api_key_env") and not options.get("model_api_key_name"):
            options["model_api_key_name"] = kwargs["api_key_env"]
        # Pi requires an explicit protocol for a non-native endpoint.
        options["kwargs"] = {**kwargs, "model_api": kwargs.get("model_api") or "openai-completions"}
        return super().resolve_model_connection_config(model_name, resolve_env, **options)

    def _classify_exec_error(self, command, result):
        if "pi -p" in command:
            # Exit 137 alone could also mean an OOM kill. GNU timeout --verbose
            # reports its own SIGKILL immediately before the process group dies.
            forced_timeout = result.return_code == 137 and any(
                line.startswith("timeout: sending signal KILL to command ")
                for line in (result.stderr or "").splitlines()
            )
            if result.return_code == 124 or forced_timeout:
                return SessionTimeout("Pi reached its wall-clock limit")
            # Earlier tool output and user messages can quote provider errors.
            # Only classify diagnostics and the filter's terminal error record.
            result = ExecResult(
                return_code=result.return_code,
                stdout=result.stdout,
                stderr=filter_jsonl_events(result.stderr, lambda event: "error" in event),
            )
        return super()._classify_exec_error(command, result)

    def get_version_command(self):
        return "pi --version"

    async def install(self, environment):
        # Docker initializes writable log mounts. Lock both parents before the
        # first agent command so the agent cannot plant or replace log entries.
        logs = shlex.quote(str(self.environment_logs_dir))
        await self.exec_as_root(
            environment,
            f"set -e; for dir in /logs /logs/verifier {logs}; do "
            'test ! -L "$dir"; mkdir -p "$dir"; chown root:root "$dir"; chmod 755 "$dir"; done',
        )
        await self.exec_as_agent(
            environment,
            f"python -sP -m jev_harbor.isolation --preflight && pi --version && jev-{self.mode} --help",
        )

    async def configure(self, environment):
        if self._skip_install:
            await self.install(environment)

    async def prepare(self, environment):
        result = await self.exec_as_root(environment, "cat /data/task_meta.json")
        meta = json.loads(result.stdout)
        provider, _, model = (self.model_name or "").partition("/")
        if not model:
            raise ValueError("Use provider/model")
        self.model = model
        self.provider = "google" if provider == "gemini" else provider
        endpoint = self.options.base_url
        # Harbor also considers OPENAI_BASE_URL for native Anthropic and Google
        # models. Do not redirect their provider credentials to an OpenAI proxy.
        if not endpoint and provider in ("openai", "custom"):
            endpoint = self.model_connection.execution_base_url
        validate_endpoint(endpoint, self.provider, environment.network_policy, meta)
        native = {
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "google": "GEMINI_API_KEY",
        }
        key = (
            self.options.api_key_env
            or self._model_api_key_name
            or native.get(self.provider, "OPENAI_API_KEY")
        )
        secret = self._get_env(key)
        if not secret and self.provider == "google":
            secret = self._get_env("GOOGLE_API_KEY")
        if not secret:
            raise ValueError(f"Missing {key}")
        if endpoint:
            self.provider = "custom"
            self.credentials = {"JEV_API_KEY": secret}
            config = models_config(model, endpoint, "JEV_API_KEY", self.options)
            await upload(environment, "/opt/pi-agent/models.json", json.dumps(config))
        else:
            if self.provider not in native:
                raise ValueError("Custom providers require base_url or OPENAI_BASE_URL")
            self.credentials = {native[self.provider]: secret}
        if self.mode == "hl":
            await upload(
                environment,
                "/opt/pi-agent/budget.ts",
                budget_feedback(self.options.session_timeout_sec),
            )
        if self.options.max_turns:
            await upload(
                environment,
                "/opt/pi-agent/max-turns.ts",
                turn_guard(self.options.max_turns),
            )
        await self.exec_as_root(environment, "chmod -R a+rX /opt/pi-agent")
        return meta

    async def session(self, environment, prompt, cwd, name):
        timeout = self.options.session_timeout_sec
        log = self.environment_logs_dir / f"{name}.jsonl"
        await self.exec_as_root(environment, f"install -o agent -m 600 /dev/null {log}")
        args = [
            "timeout",
            "--verbose",
            "-k",
            "5",
            str(timeout),
            "pi",
            "-p",
            "--mode",
            "json",
            "--no-session",
            "--tools",
            "read,write,edit,bash",
            "--provider",
            self.provider,
            "--model",
            self.model,
        ]
        if self.options.reasoning_effort:
            args.extend(["--thinking", self.options.reasoning_effort])
        if self.mode == "hl":
            args.extend(["--extension", "/opt/pi-agent/budget.ts"])
        if self.options.max_turns:
            args.extend(["--extension", "/opt/pi-agent/max-turns.ts"])
            prompt += f"\nComplete the task within {self.options.max_turns} model turns."
        try:
            result = await self.exec_as_agent(
                environment,
                "mkdir -p .pi-agent && cp -r /opt/pi-agent/. .pi-agent/ || exit 1; "
                + pi_command(args, log),
                cwd=cwd,
                timeout_sec=timeout + 10,
                env={
                    **self.credentials,
                    "PI_OFFLINE": "1",
                    "HOME": cwd,
                    "PI_CODING_AGENT_DIR": f"{cwd}/.pi-agent",
                    "JEV_PROMPT": f"{prompt}\nSession budget: {timeout} seconds.",
                },
            )
        except SessionTimeout:
            return "timeout"
        finally:
            # Replace the inode so a lingering open descriptor cannot change
            # a completed transcript. Harbor restores host ownership on download.
            await self.exec_as_root(
                environment,
                f"install -o root -m 600 {log} {log}.sealed && mv -fT {log}.sealed {log}",
            )
        return "turn_limit" if (result.stdout or "").strip() == "turn_limit" else None

    def populate_context_post_run(self, context):
        # Convert completed messages only. Streaming deltas and agent_end
        # duplicate content and usage. Order by portfolio, independent of finish time.
        events = []
        turns = 0
        for path in sorted(
            self.logs_dir.glob("*.jsonl"), key=lambda p: (p.stem != "seed_seed", p.name)
        ):
            if path.is_symlink():
                continue
            for _, event in self._read_events(path):
                if event.get("type") == "message_end" and isinstance(event.get("message"), dict):
                    events.append((len(events) + 1, {**event, "type": "message"}))
                    turns += event["message"].get("role") == "assistant"
        context.metadata = {**(context.metadata or {}), "turns": turns}
        usage = self._accounting_metrics(events, 0)
        context.n_input_tokens = sum(m.prompt_tokens or 0 for m in usage)
        context.n_output_tokens = sum(m.completion_tokens or 0 for m in usage)
        context.n_cache_tokens = sum(m.cached_tokens or 0 for m in usage)
        context.cost_usd = sum(m.cost_usd or 0 for m in usage) or None
        trajectory = self._convert_session_events_to_trajectory(events)
        if trajectory:
            write_text_no_follow(
                self.logs_dir / "trajectory.json", format_trajectory_json(trajectory.to_json_dict())
            )
