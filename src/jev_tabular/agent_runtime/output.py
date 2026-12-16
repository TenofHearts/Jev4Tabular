"""Output framing for single-use structured CLI processes."""

import json
import os
import sys
import tempfile
import traceback
from pathlib import Path


def encode(value):
    return json.dumps(value, default=str, allow_nan=False, separators=(",", ":"))


def bounded_json(result, limit):
    text = encode(result)
    if len(text) <= limit:
        return text
    partial = {"truncated": True}
    if len(encode(partial)) > limit:
        return "null" if limit >= 4 else "0"
    # Keep complete fields and as many whole list items as fit, in priority order.
    fields = result if isinstance(result, dict) else {"items": result}
    for key, value in fields.items():
        if len(encode({**partial, key: value})) <= limit:
            partial[key] = value
        elif isinstance(value, list):
            low, high = 0, len(value)
            while low < high:
                mid = (low + high + 1) // 2
                if len(encode({**partial, key: value[:mid]})) <= limit:
                    low = mid
                else:
                    high = mid - 1
            if low:
                partial[key] = value[:low]
    return encode(partial)


def list_models(limit, offset=0):
    if type(offset) is not int or offset < 0:
        raise ValueError("offset must be a nonnegative integer")
    paths = sorted(Path().glob("[me]_*.json"))
    page = {"models": [], "next_offset": None}
    for index, path in enumerate(paths[offset : offset + 50], offset):
        record = json.loads(path.read_text())
        recipe = record["recipe"]
        family = (
            "editable_tree"
            if "edits" in recipe
            else recipe.get("family", "custom_hybrid" if "factory" in recipe else "ensemble")
        )
        summary = {
            "handle": record["handle"],
            "family": family,
            "cv_score": record.get("cv_score"),
            "train_score": record.get("train_score"),
            "notes": record.get("notes", "")[:256],
        }
        page["models"].append(summary)
        page["next_offset"] = index + 1 if index + 1 < len(paths) else None
        if len(encode(page)) > limit:
            if index == offset:
                summary.pop("notes")
                if len(encode(page)) > limit:
                    raise ValueError("Model summary exceeds max_tool_output_chars")
            else:
                page["models"].pop()
                page["next_offset"] = index
                break
    return page


def structured_call(run):
    # Keep both descriptors redirected through interpreter shutdown, including
    # late native stdio flushes. Only the saved descriptor carries the response.
    with os.fdopen(os.dup(1), "wb") as response, tempfile.TemporaryFile() as diagnostics:
        os.dup2(diagnostics.fileno(), 1)
        os.dup2(diagnostics.fileno(), 2)
        try:
            text = run()
        except BaseException:  # noqa: BLE001 - report all failures at the CLI boundary
            sys.stdout.flush()
            sys.stderr.flush()
            diagnostics.seek(max(0, diagnostics.seek(0, os.SEEK_END) - 8192))
            response.write(diagnostics.read())
            response.write(b"\n" + traceback.format_exc().encode(errors="replace"))
            return 1
        response.write(text.encode())
        return 0
