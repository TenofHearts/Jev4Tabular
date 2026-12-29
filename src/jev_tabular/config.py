"""Strict local configuration, with credentials kept outside experiment metadata."""
import math
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from .data import validate_few_shot_options

LLM_BACKENDS = {"llm", "hl-agent", "tree-agent", "rule-agent"}
TREE_ONLY_SETTINGS = {"eval_timeout_seconds", "max_bundle_mb", "cv_folds"}
RULE_AGENT_DEFAULTS = {"max_turns": 15, "max_wall_seconds": 300}
HL_AGENT_DEFAULTS = {"docker_image": "jev-hl-agent:v1", "max_turns": 32, "max_wall_seconds": 900,
                     "tool_timeout_seconds": 180, "max_bundle_mb": 64, "memory": "6g",
                     "hl_candidate_concurrency": 2}
AGENT_DEFAULTS = {"rule-agent": RULE_AGENT_DEFAULTS, "hl-agent": HL_AGENT_DEFAULTS}
LLM_OPTIONS = {"reasoning_effort", "max_completion_tokens", "max_tokens", "service_tier",
               "temperature", "top_p", "seed"}
LLM_PROTOCOLS = {"chat_completions", "responses"}
SERVICE_TIERS = {"auto", "default", "flex", "scale", "priority", "fast"}


@dataclass
class APIConfig:
    endpoint: str = "https://api.typesafe.ai"
    model: str = "jev-latest"
    timeout: float = 60
    retries: int = 3
    deployment: str = "api"
    protocol: str = "systemone"
    revision: str = ""
    options: dict = field(default_factory=dict)
    truncation_retry_tokens: int | None = None
    response_format: str = "json_schema"
    pin_model_snapshot: bool = True

    def __post_init__(self):
        try:
            url = urlsplit(self.endpoint)
        except ValueError:
            raise ValueError("Invalid api.endpoint URL") from None
        if self.deployment not in {"api", "local"}:
            raise ValueError("api.deployment must be api or local")
        if self.protocol not in {"systemone", "decisions", *LLM_PROTOCOLS}:
            raise ValueError("api.protocol must be systemone, decisions, chat_completions or responses")
        if self.response_format not in {"json_schema", "json_object"}:
            raise ValueError("api.response_format must be json_schema or json_object")
        if type(self.pin_model_snapshot) is not bool:
            raise ValueError("api.pin_model_snapshot must be true or false")
        if not isinstance(self.revision, str):
            raise TypeError("api.revision must be a string")
        if not isinstance(self.options, dict) or set(self.options) - {
            "mode", "think_mode", "gate", "think_budget", "none_check", *LLM_OPTIONS
        }:
            raise ValueError("Unsupported api.options; credentials and headers are not accepted")
        for name, value in self.options.items():
            valid = True
            if name == "mode":
                valid = value in {"auto", "jevbench", "decision_index", "aa"}
            elif name == "think_mode":
                valid = value in {"auto", "never", "always"}
            elif name == "service_tier":
                valid = isinstance(value, str) and value in SERVICE_TIERS
            elif name == "reasoning_effort":
                valid = isinstance(value, str) and value in {
                    "none", "minimal", "low", "medium", "high", "xhigh", "max"
                }
            elif name in {"max_completion_tokens", "max_tokens"}:
                valid = type(value) is int and value > 0
            elif name == "temperature":
                valid = type(value) in (int, float) and 0 <= value <= 2
            elif name == "top_p":
                valid = type(value) in (int, float) and 0 <= value <= 1
            elif name == "seed":
                valid = type(value) is int
            elif name == "gate":
                valid = type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1
            elif name == "think_budget":
                valid = type(value) is int and 1 <= value <= 4096
            elif name == "none_check":
                valid = type(value) is bool
            if not valid:
                raise ValueError(f"Invalid api.options.{name}")
        local_http = (self.deployment == "local" and url.scheme == "http"
                      and url.hostname in {"localhost", "127.0.0.1", "::1"})
        if (not (url.scheme == "https" or local_http) or not url.hostname
                or url.username or url.password or url.query or url.fragment):
            raise ValueError("api.endpoint must be an HTTPS URL without credentials, query or fragment")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("api.model must be nonempty")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("api.timeout must be positive and finite")
        if type(self.retries) is not int or self.retries < 0:
            raise ValueError("api.retries must be a nonnegative integer")
        if self.truncation_retry_tokens is not None:
            initial = self.options.get("max_completion_tokens", self.options.get("max_tokens"))
            if (type(self.truncation_retry_tokens) is not int or initial is None
                    or self.truncation_retry_tokens <= initial):
                raise ValueError("api.truncation_retry_tokens must exceed the initial completion token limit")


@dataclass
class Selection:
    datasets: list[str] = field(default_factory=list)
    splits: list[str] = field(default_factory=list)
    max_datasets: int | None = None
    problem_types: list[str] = field(default_factory=lambda: ["binary", "multiclass", "regression"])

    def __post_init__(self):
        for name in ("datasets", "splits", "problem_types"):
            values = getattr(self, name)
            if not isinstance(values, list) or any(not isinstance(x, str) for x in values):
                raise ValueError(f"selection.{name} must be a list of strings")
        if not self.problem_types or set(self.problem_types) - {"binary", "multiclass", "regression"}:
            raise ValueError("Invalid selection.problem_types")
        if any(not re.fullmatch(r"r\d+f\d+", x) for x in self.splits):
            raise ValueError("splits must use r{repeat}f{fold} notation")
        if self.max_datasets is not None and (type(self.max_datasets) is not int or self.max_datasets < 1):
            raise ValueError("max_datasets must be positive or null")


@dataclass
class AgentConfig:
    docker_image: str = "jev-tree-agent:v1"
    hl_rounds: int = 2
    hl_candidates_per_round: int = 4
    hl_candidate_concurrency: int = 4
    max_rule_chars: int = 1000
    max_turns: int = 40
    max_wall_seconds: float = 600
    tool_timeout_seconds: float = 120
    eval_timeout_seconds: float = 180
    cpus: float = 4.0
    memory: str = "8g"
    pids_limit: int = 256
    max_tool_output_chars: int = 12000
    max_bundle_mb: int = 512
    cv_folds: int = 5
    seed: int = 0
    allow_python_tool: bool = True
    system_prompt_extra: str = ""

    def __post_init__(self):
        for name in ("max_rule_chars", "max_turns", "pids_limit", "max_tool_output_chars", "max_bundle_mb", "cv_folds"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"Invalid agent.{name}")
        for value in (self.max_wall_seconds, self.tool_timeout_seconds, self.eval_timeout_seconds, self.cpus):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("Agent time and CPU budgets must be finite and positive")
        if (self.cv_folds < 2 or type(self.seed) is not int or not 0 <= self.seed < 2**32
                or type(self.allow_python_tool) is not bool or not isinstance(self.system_prompt_extra, str)
                or not re.fullmatch(r"[1-9]\d*[kKmMgG]", self.memory)
                or not re.fullmatch(r"[\w][\w./:@-]*", self.docker_image)):
            raise ValueError("Invalid agent settings")


@dataclass
class Config:
    model_type: str = "jev"
    credential_env: str | None = None
    api: APIConfig = field(default_factory=APIConfig)
    concurrency: int = 24
    batch_size: int = 50
    max_input_tokens: int = 60000
    max_question_tokens: int = 30000
    selection: Selection = field(default_factory=Selection)
    cache_dir: str = "cache/predictions"
    output_dir: str = "outputs/smoke"
    instructions: dict[str, str] = field(default_factory=dict)
    label_descriptions: dict = field(default_factory=dict)
    max_rows: int | None = None
    few_shot_examples: int = 0
    row_progress_seconds: float | None = None
    max_consecutive_row_failures: int | None = None
    few_shot_strategy: str = "balanced-v1"
    few_shot_seed: int = 0
    agent: AgentConfig | None = None
    rules_dir: str | None = None
    rule_placement: str = "state"

    def __post_init__(self):
        from .backends.tfm import PROVIDERS
        if self.model_type not in {"jev", *LLM_BACKENDS, *PROVIDERS}:
            raise ValueError("Unknown model_type")
        if self.agent is None:
            self.agent = AgentConfig(**AGENT_DEFAULTS.get(self.model_type, {}))
        if self.model_type == "hl-agent":
            for name in ("hl_rounds", "hl_candidates_per_round", "hl_candidate_concurrency"):
                value = getattr(self.agent, name)
                minimum = 0 if name == "hl_rounds" else 1
                if type(value) is not int or value < minimum:
                    raise ValueError(f"Invalid agent.{name}")
            if not self.agent.allow_python_tool:
                raise ValueError("hl-agent requires allow_python_tool")
        if self.rule_placement not in ("state", "instructions"):
            raise ValueError("rule_placement must be state or instructions")
        if self.rules_dir is not None and (not isinstance(self.rules_dir, str) or not self.rules_dir.strip()):
            raise ValueError("rules_dir must be a nonempty path")
        if self.model_type not in {"jev", *PROVIDERS} and (self.rules_dir or self.rule_placement != "state"):
            raise ValueError("rules_dir and rule_placement require a decision model")
        if self.rule_placement == "instructions" and not self.rules_dir:
            raise ValueError("rule_placement=instructions requires rules_dir")
        if self.model_type == "openai-decisions" and self.api.deployment == "local":
            raise ValueError("OpenAI Decisions has no downloadable local model")
        if self.model_type == "jev" and (
            self.api.deployment != "api" or self.api.options or self.api.revision
            or self.api.protocol != "systemone"
        ):
            raise ValueError("TFM API settings apply only to TFM backends")
        if self.model_type in LLM_BACKENDS:
            if self.api.protocol not in {"systemone", *LLM_PROTOCOLS}:
                raise ValueError("LLM api.protocol must be chat_completions or responses")
            if self.api.protocol == "systemone":
                self.api = replace(self.api, protocol="chat_completions")
            options = self.api.options
            if set(options) - LLM_OPTIONS:
                raise ValueError("api.options are not supported by the LLM backend")
            if {'max_tokens', 'max_completion_tokens'} <= options.keys():
                raise ValueError("Use one completion token limit")
            if self.api.protocol == 'responses' and {'seed', 'max_tokens'} & options.keys():
                raise ValueError("Responses requires max_completion_tokens and does not accept seed")
            always_reasons = (urlsplit(self.api.endpoint).hostname == "api.openai.com"
                              and re.fullmatch(r"gpt-(?:6\.2-(?:astra|sol)|6-astra|6\.1-sol)(?:-\d{4}-\d{2}-\d{2})?",
                                               self.api.model))
            effort = options.get('reasoning_effort')
            if always_reasons and effort in {'none', 'minimal'}:
                raise ValueError(f"{self.api.model} requires api.options.reasoning_effort of low or higher")
            if ((always_reasons or effort not in {None, 'none'})
                    and {'temperature', 'top_p'} & options.keys()):
                raise ValueError("Temperature and top_p require inactive reasoning")
        elif self.api.truncation_retry_tokens is not None or self.api.response_format != 'json_schema':
            raise ValueError("Output format and truncation retry settings apply to the LLM backend")
        elif not self.api.pin_model_snapshot:
            raise ValueError("api.pin_model_snapshot applies to the LLM backend")
        if self.model_type in PROVIDERS:
            if self.api.protocol in LLM_PROTOCOLS:
                raise ValueError("TFM api.protocol must be systemone or decisions")
            allowed = ({"mode"} if self.model_type.startswith("h2o-lightning-") else
                       {"think_mode", "gate", "think_budget", "none_check"}
                       if self.model_type == "startlux-decision-v1.1" else
                       {"service_tier"} if self.model_type == "mammoth-1" else set())
            if set(self.api.options) - allowed:
                raise ValueError("api.options are not supported by the selected backend")
            if self.model_type == "mammoth-1" and self.api.options.get("service_tier", "default") not in {
                "default", "flex", "priority"
            }:
                raise ValueError("Invalid api.options.service_tier for Mammoth")
        if self.credential_env is None:
            self.credential_env = ('LOCAL_LLM_API_KEY' if self.model_type in LLM_BACKENDS and self.api.deployment == 'local'
                                   else 'OPENAI_API_KEY')
        if not isinstance(self.credential_env, str) or not self.credential_env.isidentifier():
            raise ValueError("credential_env must be an environment variable name")
        if self.model_type in LLM_BACKENDS:
            self.batch_size = 1
        if type(self.batch_size) is not int or not 1 <= self.batch_size <= 50:
            raise ValueError("batch_size must be between 1 and 50")
        for name, ceiling in (("max_input_tokens", 64000), ("max_question_tokens", 32000)):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
            if self.model_type not in LLM_BACKENDS and value > ceiling:
                raise ValueError(f"{name} must be between 1 and {ceiling}")
        if self.model_type not in LLM_BACKENDS and self.max_question_tokens > self.max_input_tokens:
            raise ValueError("max_question_tokens must not exceed max_input_tokens")
        if type(self.concurrency) is not int or self.concurrency < 1:
            raise ValueError("concurrency must be a positive integer")
        if self.max_rows is not None and (type(self.max_rows) is not int or self.max_rows < 1):
            raise ValueError("max_rows must be a positive integer or null")
        validate_few_shot_options(self.few_shot_examples, self.few_shot_strategy, self.few_shot_seed)
        if self.model_type != 'llm' and (
            self.few_shot_examples or self.few_shot_strategy != 'balanced-v1' or self.few_shot_seed
        ):
            raise ValueError("Few-shot options apply to the LLM backend")
        if self.row_progress_seconds is not None and (
            type(self.row_progress_seconds) not in (int, float)
            or not math.isfinite(self.row_progress_seconds) or self.row_progress_seconds <= 0
        ):
            raise ValueError("row_progress_seconds must be positive and finite")
        if self.max_consecutive_row_failures is not None and (
            type(self.max_consecutive_row_failures) is not int or self.max_consecutive_row_failures < 1
        ):
            raise ValueError("max_consecutive_row_failures must be a positive integer")
        if self.model_type != 'llm' and (
            self.row_progress_seconds is not None or self.max_consecutive_row_failures is not None
        ):
            raise ValueError("Row progress and the consecutive failure limit apply to the LLM backend")
        for key in ("cache_dir", "output_dir"):
            if not isinstance(getattr(self, key), str) or not getattr(self, key):
                raise ValueError(f"{key} must be a nonempty path")
        if not isinstance(self.instructions, dict) or any(not isinstance(v, str) for v in self.instructions.values()):
            raise ValueError("instructions must map datasets to strings")
        if not isinstance(self.label_descriptions, dict) or any(
            not isinstance(v, dict) or any(not isinstance(t, str) for t in v.values())
            for v in self.label_descriptions.values()
        ):
            raise ValueError("label_descriptions must map datasets to label/description mappings")

    def redacted(self):
        return asdict(self)  # No key or arbitrary headers are accepted in this schema.

    @property
    def few_shot_options(self):
        return {name: getattr(self, name) for name in (
            'few_shot_examples', 'few_shot_strategy', 'few_shot_seed',
        )}

    @property
    def experiment_protocol(self):
        if self.rules_dir:
            return "llm-rules-v1"
        if self.model_type == "rule-agent":
            return "rule-agent-v1"
        if self.model_type in ("tree-agent", "hl-agent"):
            return f"{self.model_type}-v1"
        return 'few-shot-v2' if self.few_shot_examples else 'zero-shot-v1'


def load_config(path, *, rules_dir=None, rule_placement=None):
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise TypeError("Configuration must be a YAML mapping")
    if rules_dir is not None:
        data["rules_dir"] = rules_dir
    if rule_placement is not None:
        data["rule_placement"] = rule_placement
    data["api"] = APIConfig(**data.get("api", {}))
    data["selection"] = Selection(**data.get("selection", {}))
    if data.get("model_type") in LLM_BACKENDS and "rule_placement" in data:
        raise ValueError("rule_placement requires a decision model")
    if data.get("model_type") != "rule-agent" and "max_rule_chars" in data.get("agent", {}):
        raise ValueError("agent.max_rule_chars requires model_type: rule-agent")
    if data.get("model_type") != "hl-agent" and any(k.startswith("hl_") for k in data.get("agent", {})):
        raise ValueError("agent.hl_* settings require model_type: hl-agent")
    defaults = AGENT_DEFAULTS.get(data.get("model_type"), {})
    data["agent"] = AgentConfig(**(defaults | data.get("agent", {})))
    return Config(**data)
