"""Check saved Pi transcripts without starting a Harbor job."""

import json
import re
import sys
from pathlib import Path


def budget_marker(path):
    with path.open() as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue  # Mixed stderr or a partial line after timeout.
            if not isinstance(event, dict) or event.get("type") != "message_end":
                continue
            message = event.get("message") or {}
            if message.get("role") != "toolResult":
                continue
            for block in message.get("content") or []:
                if not isinstance(block, dict) or block.get("type") != "text":
                    continue
                match = re.fullmatch(
                    r"\[Benchmark budget: (\d+) seconds remaining\]", block["text"].strip()
                )
                if match and int(match[1]) <= 900:
                    return match[0]
    return None


if __name__ == "__main__":
    paths = [p for p in map(Path, sys.argv[1:]) if p.is_file()]
    if not paths:
        sys.exit("No HL v2 smoke seed transcripts found.")
    for path in paths:
        marker = budget_marker(path)
        if marker:
            print(f"{path} {marker}")
            break
    else:
        sys.exit("No completed Pi toolResult contained a 0–900 second budget marker.")
