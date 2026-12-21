"""Plain-text rule artifact contract shared by generation and decision runs."""

import hashlib
import json
from pathlib import Path

from .config import TREE_ONLY_SETTINGS
from .runs import RunError, job_directory
from .storage import digest
from .tasks import TABARENA_REVISION


def validate_rules(rules, limit):
    if not isinstance(rules, str) or not rules.strip():
        raise ValueError("Rules must be a non-empty UTF-8 string")
    rules = rules.strip()
    rules.encode("utf-8")
    if len(rules) > limit:
        raise ValueError(
            f"Rules are {len(rules)} chars, exceeding max_rule_chars={limit}. Compress and resubmit."
        )
    return rules


def read_metadata(root):
    path = Path(root) / "metadata.json"
    try:
        meta = json.loads(path.read_text())
        if (
            meta["protocol"] != "rule-agent-v1"
            or meta["tabarena_revision"] != TABARENA_REVISION
            or not meta["model_identity"]["model"]
            or not meta["processing_signature"]["image"]
            or not isinstance(meta["processing_signature"]["agent"], dict)
            or meta["configuration"]["model_type"] != "rule-agent"
            or meta["processing_signature"]["processing"] != "rule-agent-v1"
        ):
            raise ValueError("incompatible protocol, revision, model or image")
        # Older generation signatures included settings used only by tree-agent.
        for key in TREE_ONLY_SETTINGS:
            meta["processing_signature"]["agent"].pop(key, None)
        return meta
    except (KeyError, TypeError, OSError, ValueError) as exc:
        raise RunError(f"Invalid rules metadata at {path}: {exc}") from exc


def fingerprint(meta):
    stable = {
        k: meta[k]
        for k in ("protocol", "tabarena_revision", "model_identity", "processing_signature")
    }
    # Dataset-specific descriptions are checked during generation. Decision runs
    # separately verify the exact rules digest for each split.
    return digest(stable)


def rules_digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_rules(root, job, meta):
    path = job_directory(root, job) / "rules.json"
    try:
        record = json.loads(path.read_text())
        if record["status"] != "complete" or any(
            record["job"][k] != v for k, v in job.public().items() if k != "test_rows"
        ):
            raise ValueError("incomplete or mismatched job")
        limit = meta["processing_signature"]["agent"]["max_rule_chars"]
        rules = validate_rules(record["rules"], limit)
        if (
            rules != record["rules"]
            or len(rules) != record["rules_chars"]
            or rules_digest(rules) != record["rules_digest"]
        ):
            raise ValueError("rules length or digest mismatch")
        return record
    except (KeyError, TypeError, OSError, ValueError) as exc:
        raise RunError(f"Invalid rules at {path}: {exc}") from exc


def preflight(config, jobs):
    meta = read_metadata(config.rules_dir)
    records = {}
    for job in jobs:
        record = load_rules(config.rules_dir, job, meta)
        records[job.dataset, job.split] = {
            "rules": record["rules"],
            "rules_chars": record["rules_chars"],
            "rules_digest": record["rules_digest"],
            "rules_proposer_model": meta["model_identity"]["model"],
            "rules_path": str(job_directory(config.rules_dir, job) / "rules.json"),
        }
    return records
