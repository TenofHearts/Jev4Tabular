"""Strict local configuration, with credentials kept outside experiment metadata."""
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import yaml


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

    def __post_init__(self):
        url = urlsplit(self.endpoint)
        if self.deployment not in {"api", "local"}:
            raise ValueError("api.deployment must be api or local")
        if self.protocol not in {"systemone", "decisions"}:
            raise ValueError("api.protocol must be systemone or decisions")
        if not isinstance(self.revision, str):
            raise TypeError("api.revision must be a string")
        if not isinstance(self.options, dict) or set(self.options) - {
            "mode", "think_mode", "gate", "think_budget", "none_check", "service_tier"
        }:
            raise ValueError("Unsupported api.options; credentials and headers are not accepted")
        for name, value in self.options.items():
            valid = True
            if name == "mode":
                valid = value in {"auto", "jevbench", "decision_index", "aa"}
            elif name == "think_mode":
                valid = value in {"auto", "never", "always"}
            elif name == "service_tier":
                valid = value in {"default", "flex", "priority"}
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


@dataclass
class Selection:
    datasets: list[str] = field(default_factory=list)
    splits: list[str] = field(default_factory=list)
    max_datasets: int | None = None
    problem_types: list[str] = field(default_factory=lambda: ["binary", "multiclass", "regression"])

    def __post_init__(self):
        import re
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
class Config:
    model_type: str = "jev"
    credential_env: str = "OPENAI_API_KEY"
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

    def __post_init__(self):
        from .backends.tfm import PROVIDERS
        if self.model_type not in {"jev", "llm", *PROVIDERS}:
            raise ValueError("Unknown model_type")
        if self.model_type == "openai-decisions" and self.api.deployment == "local":
            raise ValueError("OpenAI Decisions has no downloadable local model")
        if self.model_type in {"jev", "llm"} and (
            self.api.deployment != "api" or self.api.options or self.api.revision
            or self.api.protocol != "systemone"
        ):
            raise ValueError("TFM API settings apply only to TFM backends")
        if self.model_type in PROVIDERS:
            allowed = ({"mode"} if self.model_type.startswith("h2o-lightning-") else
                       {"think_mode", "gate", "think_budget", "none_check"}
                       if self.model_type == "startlux-decision-v1.1" else
                       {"service_tier"} if self.model_type == "mammoth-1" else set())
            if set(self.api.options) - allowed:
                raise ValueError("api.options are not supported by the selected backend")
        if not isinstance(self.credential_env, str) or not self.credential_env.isidentifier():
            raise ValueError("credential_env must be an environment variable name")
        if self.model_type == "llm":
            self.batch_size = 1
        if type(self.batch_size) is not int or not 1 <= self.batch_size <= 50:
            raise ValueError("batch_size must be between 1 and 50")
        for name, ceiling in (("max_input_tokens", 64000), ("max_question_tokens", 32000)):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= ceiling:
                raise ValueError(f"{name} must be between 1 and {ceiling}")
        if self.max_question_tokens > self.max_input_tokens:
            raise ValueError("max_question_tokens must not exceed max_input_tokens")
        if type(self.concurrency) is not int or self.concurrency < 1:
            raise ValueError("concurrency must be a positive integer")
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


def load_config(path):
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise TypeError("Configuration must be a YAML mapping")
    data["api"] = APIConfig(**data.get("api", {}))
    data["selection"] = Selection(**data.get("selection", {}))
    return Config(**data)
