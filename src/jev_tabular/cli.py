"""Explicit preflight, API check, task discovery and experiment entry points."""
import argparse
import json
import math
import os
import sys
from dataclasses import replace

from .config import load_config
from .data import FEW_SHOT_STRATEGIES
from .errors import PredictionValidationError, error_details


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run TabArena classification and regression experiments")
    parser.add_argument("command", choices=["generate-rules", "check-sandbox", "check-config", "check-api", "list-tasks", "run", "benchmark-batches"])
    parser.add_argument("--config", default="configs/smoke.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--batch-size", type=int, help="Rows per HTTP request (default: YAML batch_size, 50)")
    parser.add_argument("--max-rows", type=int, help="Evaluate at most this many test rows per split")
    parser.add_argument("--few-shot-examples", type=int, help="Training examples per LLM prompt (0 for zero-shot)")
    parser.add_argument("--few-shot-strategy", choices=FEW_SHOT_STRATEGIES, help="LLM example allocation strategy")
    parser.add_argument("--few-shot-seed", type=int, help="Seed for LLM example sampling and ordering")
    parser.add_argument("--rules-dir", help="Stage 1 rule run for decision models")
    parser.add_argument("--rule-placement", choices=["state", "instructions"])
    parser.add_argument("--output-dir", help="Run directory (overrides YAML)")
    parser.add_argument("--cache-dir", help="Prediction cache directory (overrides YAML)")
    parser.add_argument("--concurrency", type=int, help="Maximum requests in flight (overrides YAML)")
    parser.add_argument("--max-input-tokens", type=int, help="Estimated request token budget")
    parser.add_argument("--max-question-tokens", type=int, help="Estimated per-question token budget")
    parser.add_argument("--timeout", type=float, help="API timeout in seconds (overrides YAML)")
    parser.add_argument("--retries", type=int, help="API retry count (overrides YAML)")
    parser.add_argument("--row-progress-seconds", type=float, help="Seconds between LLM split updates")
    parser.add_argument("--max-consecutive-row-failures", type=int,
                        help="Stop submitting LLM rows after this many consecutive uncached failures")
    parser.add_argument("--resume", nargs="?", const="", action="append", metavar="RUN_DIR",
                        help="Resume the output directory; optionally also reuse a previous run")
    args = parser.parse_args(argv)
    generating = args.command == "generate-rules"
    if generating and any(args.resume or []):
        parser.error("generate-rules resumes in place. Use --output-dir DIR --resume")
    if args.command not in ("run", "check-config", "list-tasks") and (args.rules_dir is not None or args.rule_placement):
        parser.error("Rule overrides apply to run, check-config and list-tasks")
    if args.command not in ("run", "generate-rules") and (args.resume is not None or args.output_dir is not None):
        parser.error("--resume and --output-dir apply to run and generate-rules only")
    backend = None
    from .runs import RunError
    try:
        try:
            config = load_config(args.config, rules_dir=args.rules_dir, rule_placement=args.rule_placement)
        except ValueError as error:
            raise RunError(f"Invalid configuration: {error}") from None
        if args.command in ("generate-rules", "run") and generating != (config.model_type == "rule-agent"):
            raise RunError("Use generate-rules exactly when model_type is rule-agent")
        overrides = {name: getattr(args, name) for name in (
            "batch_size", "concurrency", "max_input_tokens", "max_question_tokens",
            "cache_dir", "output_dir", "max_rows", "row_progress_seconds", "max_consecutive_row_failures",
            "few_shot_examples", "few_shot_strategy", "few_shot_seed",
        ) if getattr(args, name) is not None}
        api_overrides = {name: getattr(args, name) for name in ("timeout", "retries")
                         if getattr(args, name) is not None}
        if config.model_type == "llm" and args.batch_size not in (None, 1):
            raise RunError("LLM requests support batch-size 1 only")
        try:
            config = replace(config, api=replace(config.api, **api_overrides), **overrides)
        except (ValueError, TypeError) as error:
            raise RunError(f"Invalid CLI configuration: {error}") from None
        if args.command == "check-sandbox":
            from .backends.tree_agent.docker_sandbox import check_sandbox
            if config.model_type == "hl-agent":
                from .backends.hl_agent.orchestrator import PROBE, RUNTIME
                audit = check_sandbox(config.agent, RUNTIME, probe=PROBE)
            else:
                audit = check_sandbox(config.agent)
            print(json.dumps(audit, indent=2))
        elif args.command == "check-config":
            print(json.dumps({"configuration": config.redacted(),
                              "credential_present": bool(os.environ.get("TYPESAFE_API_KEY" if config.model_type == "jev" else config.credential_env))}, indent=2))
        elif args.command == "check-api":
            from .backends import create_backend
            backend = create_backend(config)
            print(json.dumps(backend.check() if hasattr(backend, "check") else backend.resolve(), indent=2))
        elif args.command == "benchmark-batches":
            from .backends import create_backend
            from .backends.jev.benchmark import benchmark_batches
            from .tasks import discover
            if config.model_type != "jev":
                raise RunError("benchmark-batches supports Jev only")
            if config.rules_dir:
                raise RunError("benchmark-batches requires zero-shot Jev without rules_dir")
            job = discover(config.selection)[0]
            backend = create_backend(config)
            root, report = benchmark_batches(config, job, backend)
            print(json.dumps({"output": str(root), "status": report["status"],
                              "selected_batch_size": report["selected_batch_size"],
                              "median_seconds": report.get("median_seconds")}, indent=2))
            return 0 if report["status"] == "complete" else 1
        else:
            from .tasks import discover
            jobs = discover(config.selection)
            from pathlib import Path

            from .runs import check_output_protocol, prepare_resume
            if args.command == "run":
                check_output_protocol(config)
            resume_paths = [path for path in (args.resume or []) if path]
            sources = list(resume_paths)
            if args.resume is not None and Path(config.output_dir).exists():
                sources.insert(0, config.output_dir)
            if generating:
                from .backends.rule_agent.runner import generate_rules, prepare_generation
                from .rules import read_metadata
                reused = prepare_generation(config, jobs, resume=args.resume is not None)
            else:
                if config.rules_dir:
                    from .rules import preflight
                    preflight(config, jobs)
                reused = prepare_resume(config, jobs, sources) if sources else {}
            if (args.command == "run" and args.resume is None and Path(config.output_dir).exists()
                    and any(Path(config.output_dir).rglob("metadata.json"))):
                raise RunError("Output already contains a run; use --resume or --output-dir")
            pending = [j for j in jobs if (str(j.task_id), j.dataset, j.split) not in reused]
            if args.command == "list-tasks" or args.dry_run:
                if config.model_type == "hl-agent":
                    episodes = 1 + config.agent.hl_rounds * config.agent.hl_candidates_per_round
                    print(json.dumps({"jobs": [j.public() for j in jobs], "pending_jobs": len(pending),
                                      "completed_jobs_reused": len(reused), "output": config.output_dir,
                                      "model": config.api.model, "episodes_per_job": episodes,
                                      "planned_episodes": episodes * len(pending),
                                      "max_turns_per_episode": config.agent.max_turns,
                                      "max_wall_seconds_per_episode": config.agent.max_wall_seconds}, indent=2))
                    return 0
                if config.model_type in ("tree-agent", "rule-agent"):
                    print(json.dumps({"jobs": [j.public() for j in jobs], "pending_jobs": len(pending),
                                          "completed_jobs_reused": len(reused), "output": config.output_dir,
                                          "model": config.api.model, "max_turns_per_job": config.agent.max_turns,
                                          **({"max_rule_chars": config.agent.max_rule_chars}
                                             if config.model_type == "rule-agent" else {}),
                                          "max_wall_seconds_per_job": config.agent.max_wall_seconds}, indent=2))
                    return 0
                estimated_rows = [min(j.test_rows, config.max_rows) if config.max_rows else j.test_rows
                                  for j in pending]
                print(json.dumps({"jobs": [j.public() for j in jobs],
                                  "output": config.output_dir, "model": config.api.model,
                                  "completed_jobs_reused": len(reused), "pending_jobs": len(pending),
                                  "batch_size": config.batch_size,
                                  "max_input_tokens": config.max_input_tokens,
                                  "max_question_tokens": config.max_question_tokens,
                                  "estimate_note": "Token-sized batches may require more calls; excludes retries and context-error splits",
                                  "max_rows": config.max_rows,
                                  "prediction_rows_upper_bound": sum(estimated_rows),
                                  "prediction_requests_at_batch_cap": sum(math.ceil(n / config.batch_size)
                                                                          for n in estimated_rows),
                                  "model_resolution_requests": int(bool(pending)),
                                  "cache_discount": "unknown until requests are serialized"}, indent=2))
            else:
                from .backends import create_backend
                from .runner import run
                print(f"Output: {config.output_dir}; {len(pending)} pending, {len(reused)} reused",
                      file=sys.stderr, flush=True)
                if pending:
                    backend = create_backend(config)
                    if generating and (Path(config.output_dir) / "metadata.json").exists():
                        backend.resolve(model=read_metadata(config.output_dir)["model_identity"]["model"])
                    elif reused and config.model_type in {"llm", "tree-agent", "hl-agent"}:
                        identity = next(iter(reused.values()))[2]["model_identity"]
                        backend.resolve(model=identity["model"])
                    else:
                        backend.resolve()
                execute = generate_rules if generating else run
                root, summary = execute(config, jobs, backend, resume=args.resume is not None,
                                    **({} if generating else {"resume_paths": resume_paths}),
                                    progress=lambda i, total, job, state: print(
                                        f"[{i}/{total}] {job.dataset}/{job.split}: {state}",
                                        file=sys.stderr, flush=True))
                print(json.dumps({"output": str(root), "status": summary["status"],
                                  "completed": len(summary["completed"]),
                                  "failed": len(summary["failed"]),
                                  "incomplete": len(summary["incomplete"])}, indent=2))
                return 0 if summary["status"] == "complete" else 1
        return 0
    except RunError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted; successful rows remain cached and unfinished jobs will be retried.", file=sys.stderr)
        return 130
    except PredictionValidationError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (ValueError, TypeError, OSError) as exc:
        # SDK connection exceptions also inherit OSError. Classify them correctly.
        if type(exc).__module__.startswith("typesafe_sdk"):
            details = error_details(exc)
            print(f"{details['error_type']}: {details['message']}", file=sys.stderr)
            return 1
        print(f"Configuration or local I/O error: {type(exc).__name__}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - CLI boundary redacts SDK errors.
        details = error_details(exc)
        location = f" at {details['location']}" if details.get("location") else ""
        print(f"{details['error_type']}{location}: {details['message']}", file=sys.stderr)
        return 1
    finally:
        if backend is not None:
            backend.close()


if __name__ == "__main__":
    sys.exit(main())
