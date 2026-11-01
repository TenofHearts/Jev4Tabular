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

    def __post_init__(self):
        url = urlsplit(self.endpoint)
        if url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment:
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
        if self.model_type not in {"jev", "llm"}:
            raise ValueError("model_type must be jev or llm")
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
