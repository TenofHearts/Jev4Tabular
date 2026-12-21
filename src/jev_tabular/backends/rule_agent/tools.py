"""Only training tools enter Docker. Submissions are plain text validated here."""

import json

from ...rules import validate_rules
from ..tree_agent import tools


def schemas(allow_python=True):
    available = [
        t for t in tools.schemas(allow_python) if t["name"] in {"inspect_dataset", "run_python"}
    ]
    for tool in available:
        if tool["name"] == "run_python":
            tool["description"] = (
                "Analyze training features X and target y using Python. Task metadata is in meta. "
                "Print results. Files persist in /work between calls, variables do not."
            )
    return available + [
        {
            "name": "submit_rules",
            "description": "Submit compact predictive rules. A valid submission ends the episode.",
            "parameters": {
                "type": "object",
                "properties": {"rules": tools.STRING, "notes": tools.STRING},
                "required": ["rules"],
                "additionalProperties": False,
            },
            "strict": False,
        }
    ]


def dispatch(box, available, name, arguments, timeout):
    if name != "submit_rules":
        ok, result = tools.dispatch(box, available, name, arguments, timeout)
        if not ok and isinstance(result, str) and result.startswith("Tool timed out"):
            result = "Tool timed out. Try a shorter analysis or submit rules."
        return ok, result
    try:
        args = json.loads(arguments)
        if not isinstance(args, dict) or args.keys() - {"rules", "notes"}:
            raise ValueError("Expected rules and optional notes")
        notes = args.get("notes", "")
        if not isinstance(notes, str):
            raise TypeError("notes must be a string")
        notes.encode("utf-8")
        return True, {
            "rules": validate_rules(args.get("rules"), box.config.max_rule_chars),
            "notes": notes,
        }
    except (ValueError, TypeError) as exc:
        return False, str(exc)
