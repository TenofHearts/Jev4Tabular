"""Host-controlled tournament. Candidate state is never a source of selection scores."""

import asyncio
import json
import math
import time

from harbor.agents.installed.base import (
    AgentAuthenticationError,
    AgentVersionTooOldError,
    ApiError,
    ModelNotFoundError,
    NetworkConnectionError,
    UnsupportedModelParametersError,
    with_prompt_template,
)
from pydantic import Field

from jev_tabular.backends.hl_agent.prompts import ORIGINAL, REVISED, TASKS, portfolio

from .. import HL_PROTOCOL
from .pi_common import InstalledPi, Options, upload


class HLOptions(Options):
    max_turns: int | None = Field(default=None, ge=1)
    hl_rounds: int = Field(default=2, ge=0)
    hl_candidates_per_round: int = Field(default=4, ge=1)
    candidate_concurrency: int = Field(default=1, ge=1)
    session_timeout_sec: int = Field(default=900, ge=1)


def prompt(instruction, number, variant):
    lines = [
        instruction,
        "Follow the hl-hypothesis skill in this working directory.",
        "Use jev-hl submit immediately after the first CV improvement over the starter."
        if number
        else "Run jev-hl submit immediately after the first successful CV evaluation.",
        "Checkpoint before documentation and continue improving within the time budget.",
        TASKS[variant],
        REVISED if variant == "revised" else ORIGINAL,
    ]
    if number:
        lines.append(
            "Read /start/handoff and /start/submission/manifest.json. Copy sources "
            "locally to edit. Only this round competes. If no improvement, use "
            "jev-hl submit --trial starter."
        )
    if number >= 2:
        lines.append("Compare the original seed under /seed/handoff.")
    return "\n".join(lines)


def select_winner(candidates, starter, direction):
    """Compare independently verified scores. Only implicit choices have a CV floor."""
    entries = []
    for candidate in candidates:
        if "error" in candidate:
            continue
        if (
            starter is not None
            and candidate["submission_source"] == "fallback"
            and direction * candidate["cv_score"] >= direction * starter["cv_score"]
        ):
            # Keep the recovered trial's own metrics in the log, but compete
            # with the original starter snapshot, including its size and handoff.
            candidate["retained_starter_key"] = starter["key"]
            entries.append(starter)
        else:
            entries.append(candidate)
    return min(
        entries,
        key=lambda r: (direction * r["cv_score"], r["bundle_bytes"], r["id"]),
        default=starter,
    )


class PiHLAgent(InstalledPi):
    mode = "hl"
    options_model = HLOptions

    @staticmethod
    def name():
        return "jev-pi-hl"

    async def prepare(self, environment):
        result = await self.exec_as_agent(environment, "jev-hl --protocol || echo unsupported")
        if (result.stdout or "").strip() != HL_PROTOCOL:
            raise RuntimeError(
                f"Expected {HL_PROTOCOL}. Rebuild the HL image and regenerate tasks."
            )
        return await super().prepare(environment)

    async def expose(self, environment, key, target):
        await self.exec_as_root(
            environment,
            f"rm -rf {target} && cp -r /var/lib/jev/{key} {target} && "
            f"chown -R root:agent {target} && chmod -R u=rX,g=rX,o= {target}",
        )

    async def candidate(
        self, environment, instruction, number, stage, index, count, verify_timeout
    ):
        cid = f"cand_{index}" if number else "seed"
        key = f"{stage}/{cid}"
        variant = portfolio(number, index, count)
        record = {"id": cid, "key": key, "variant": variant, "submission_source": "none"}
        cwd = f"/work/tournament/{key}"
        await self.exec_as_root(environment, f"mkdir {cwd} && chown agent:agent {cwd}")
        try:
            stop = await self.session(
                environment, prompt(instruction, number, variant), cwd, f"{stage}_{cid}"
            )
            record["session_stop"] = stop or "stop"
        except (
            ApiError,
            AgentAuthenticationError,
            ModelNotFoundError,
            AgentVersionTooOldError,
            UnsupportedModelParametersError,
            NetworkConnectionError,
        ):
            # Preserve Harbor's exception type for the trial retry policy.
            raise
        except (RuntimeError, TimeoutError) as exc:
            return {**record, "error": str(exc)}
        finally:
            # Later sessions should see only the verified /start and /seed.
            await self.exec_as_root(environment, f"chown root:root {cwd} && chmod 700 {cwd}")

        # The verifier runs candidate code, whose diagnostics are not API errors.
        started = time.monotonic()
        try:
            command = (
                f"jev-hl _reverify-candidate --candidate-dir {cwd} "
                f"--verified-dir /var/lib/jev/{key}"
            )
            if number:
                command += " --starter-dir /start"
            result = await self.exec_as_root(environment, command, timeout_sec=verify_timeout)
            checked = json.loads(result.stdout)
            if "error" not in checked and (
                checked.get("submission_source") not in ("explicit", "starter", "fallback")
                or not math.isfinite(checked["cv_score"])
                or checked["bundle_bytes"] <= 0
            ):
                raise ValueError("Invalid candidate source, score or size")
            record.update(checked)
        except (RuntimeError, ValueError, TimeoutError, KeyError, TypeError) as exc:
            record["error"] = str(exc)
        record["verification_seconds"] = round(time.monotonic() - started, 3)
        return record

    async def run_stage(self, environment, instruction, number, stage, count, verify_timeout):
        pending = iter(range(count))
        candidates = [None] * count

        async def worker():
            for index in pending:
                candidates[index] = await self.candidate(
                    environment, instruction, number, stage, index, count, verify_timeout
                )

        # A fatal error cancels concurrent sessions before Harbor retries.
        try:
            async with asyncio.TaskGroup() as group:
                for _ in range(min(count, self.options.candidate_concurrency)):
                    group.create_task(worker())
        except ExceptionGroup as errors:
            raise errors.exceptions[0] from None
        return candidates

    @with_prompt_template
    async def run(self, instruction, environment, context):
        meta = await self.prepare(environment)
        direction = -1 if meta["cv_metric"] == "roc_auc" else 1
        # CV shares one budget across folds. Refit and probing share another.
        verify_timeout = 2 * meta.get("eval_timeout_seconds", 180) + 30
        await self.exec_as_root(
            environment,
            "chown root:agent /work && chmod 750 /work && "
            "mkdir -m 755 /work/tournament && mkdir -m 700 /var/lib/jev",
        )
        summary = {
            "protocol": HL_PROTOCOL,
            "session_timeout_sec": self.options.session_timeout_sec,
            "max_turns": self.options.max_turns,
            "verify_timeout_sec": verify_timeout,
            "stages": [],
        }
        winner = seed = None
        for number in range(self.options.hl_rounds + 1):
            stage = f"round_{number}" if number else "seed"
            count = self.options.hl_candidates_per_round if number else 1
            if number:
                await self.expose(environment, winner["key"], "/start")
            if number == 2:
                await self.expose(environment, seed, "/seed")
            await self.exec_as_root(environment, f"mkdir -m 755 /work/tournament/{stage}")

            candidates = await self.run_stage(
                environment, instruction, number, stage, count, verify_timeout
            )
            starter = winner
            winner = select_winner(candidates, starter, direction)
            key = winner["key"] if winner else None
            if winner is not starter:
                # Keep the last verified stage gradeable across a later timeout.
                await self.exec_as_root(
                    environment, f"python -sP -m jev_harbor.reverify /var/lib/jev/{key}"
                )
            if not number:
                seed = key
            summary["winner"] = key
            summary["stages"].append({"stage": stage, "candidates": candidates, "winner": key})
            await upload(
                environment,
                self.environment_logs_dir / "tournament.json",
                json.dumps(summary),
                private=True,
            )
            if not winner:
                raise RuntimeError(f"Seed verification failed: {candidates[0]['error']}")
