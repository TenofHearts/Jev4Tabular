"""Explicit preflight, API check, task discovery and experiment entry points."""
import argparse
import json
import os
import sys

from .config import load_config


def main(argv=None):
    parser = argparse.ArgumentParser(description="Zero-shot Jev on TabArena classification tasks")
    parser.add_argument("command", choices=["check-config", "check-api", "list-tasks", "run"])
    parser.add_argument("--config", default="configs/smoke.yaml")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    backend = None
    try:
        config = load_config(args.config)
        if args.command == "check-config":
            print(json.dumps({"configuration": config.redacted(),
                              "credential_present": bool(os.environ.get("TYPESAFE_API_KEY"))}, indent=2))
        elif args.command == "check-api":
            from .api import SDKBackend
            backend = SDKBackend(config.api)
            print(json.dumps(backend.resolve(), indent=2))
        else:
            from .tasks import discover
            jobs = discover(config.selection)
            if args.command == "list-tasks" or args.dry_run:
                print(json.dumps({"jobs": [j.public() for j in jobs],
                                  "prediction_requests_upper_bound": sum(j.test_rows for j in jobs),
                                  "model_resolution_requests": 1,
                                  "cache_discount": "unknown until requests are serialized"}, indent=2))
            else:
                from .api import SDKBackend
                from .runner import run
                backend = SDKBackend(config.api)
                backend.resolve()
                root, summary = run(config, jobs, backend)
                print(json.dumps({"output": str(root), "status": summary["status"],
                                  "completed": len(summary["completed"]),
                                  "failed": len(summary["failed"])}, indent=2))
                return 0 if summary["status"] == "complete" else 1
        return 0
    except KeyboardInterrupt:
        print("Interrupted; successful rows remain cached and unfinished jobs will be retried.", file=sys.stderr)
        return 130
    except (ValueError, TypeError, OSError) as exc:
        # Config exceptions contain schema messages, never credentials.
        print(f"Configuration or local I/O error: {type(exc).__name__}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Command failed: {type(exc).__name__} (HTTP status {getattr(exc, 'status', None)}). "
              "Install the requested extras and check configuration/credentials.", file=sys.stderr)
        return 1
    finally:
        if backend is not None:
            backend.close()


if __name__ == "__main__":
    sys.exit(main())
