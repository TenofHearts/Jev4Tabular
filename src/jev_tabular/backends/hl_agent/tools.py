"""The host owns the trial ledger. Workspace files are never accepted as score records."""

import json
import math
import re

from ..tree_agent.tools import STRING
from ..tree_agent.tools import schemas as tree_schemas


def schemas():
    tools = [t for t in tree_schemas(True) if t["name"] in ("inspect_dataset", "run_python")]
    tools[1]["description"] = (
        "Run Python with X, y, meta. Print results. Files in /work persist, variables do not."
    )

    def add(name, description, required=(), optional=()):
        tools.append(
            {
                "name": name,
                "description": description,
                "strict": False,
                "parameters": {
                    "type": "object",
                    "properties": dict.fromkeys((*required, *optional), STRING),
                    "required": list(required),
                    "additionalProperties": False,
                },
            }
        )

    add(
        "evaluate_policy",
        "Evaluate module:fn with seeded CV. Contrast with starter or prior best by default.",
        ("factory", "name"),
        ("baseline", "notes"),
    )
    add("list_trials", "List verified trial handles and scores.")
    add(
        "submit_model",
        "Refit and verify a trial, or keep starter. Success ends the session.",
        ("trial",),
        ("notes",),
    )
    return tools


def dispatch(box, tools, name, arguments, timeout):
    try:
        args = json.loads(arguments)
        schema = next(t["parameters"] for t in tools if t["name"] == name)
        props = schema["properties"]
        if (
            not isinstance(args, dict)
            or args.keys() - props.keys()
            or set(schema["required"]) - args.keys()
        ):
            raise ValueError("Invalid arguments")
        for key, value in args.items():
            if type(value) is not (int if key == "offset" else str):
                raise TypeError(key)
            if (
                key in {"trial", "baseline"}
                and value not in box.records
                and not (value == "starter" and box.starter)
            ):
                raise ValueError("Unknown trial")
        if name in {"evaluate_policy", "list_trials", "submit_model"}:
            args["_records"] = box.records
        ok, text = box.tool(name, args, timeout)
        if ok and name == "evaluate_policy":
            result = json.loads(text)
            trial = result["trial"]
            if trial != f"t_{len(box.records) + 1:03d}" or result["factory"] != args["factory"]:
                raise ValueError("Invalid trial record")
            for key in ("source_digest", "oof_digest"):
                if not re.fullmatch("[0-9a-f]{64}", result[key]):
                    raise ValueError("Invalid trial digest")
            if type(result["cv_score"]) not in (float, int) or not math.isfinite(
                result["cv_score"]
            ):
                raise ValueError("Invalid trial score")
            box.records[trial] = {
                k: result[k]
                for k in (
                    "trial",
                    "factory",
                    "cv_score",
                    "source_digest",
                    "oof_digest",
                    "fold_scores",
                    "name",
                    "notes",
                    "fit_seconds",
                    "predict_seconds",
                )
                if k in result
            }
        if ok and name == "submit_model":
            box.selected = args["trial"]
        return ok, text
    except (StopIteration, ValueError, TypeError, KeyError) as exc:
        return False, str(exc) or "Unknown tool"
