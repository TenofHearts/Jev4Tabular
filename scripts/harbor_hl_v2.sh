#!/usr/bin/env bash
# Run from the repo root. Preparation, smoke, paper runs and export are separate.
set -euo pipefail

tasks=harbor_tasks/v2/hl
models=(gpt-6-astra claude-opus-5-5 gemini-4-neon)
usage() {
    echo "Usage: bash $0 prepare | smoke [model] | check-budget [model] | sweep [model] | export [model]" >&2
    exit 2
}

select_models() {
    if [[ $# == 1 ]]; then
        case "$1" in
            gpt-6-astra|claude-opus-5-5|gemini-4-neon) models=("$1") ;;
            *) usage ;;
        esac
    elif [[ $# -gt 1 ]]; then
        usage
    fi
}

key_env_for() {
    case "$1" in
        gpt-6-astra)
            if [[ -n "${GPT_API_KEY:-}" ]]; then echo GPT_API_KEY; return; fi
            ;;
        claude-opus-5-5)
            if [[ -n "${CLAUDE_API_KEY:-}" ]]; then echo CLAUDE_API_KEY; return; fi
            if [[ -n "${ANTHROPIC_API_KEY:-}" ]]; then echo ANTHROPIC_API_KEY; return; fi
            ;;
        gemini-4-neon)
            if [[ -n "${GEMINI_API_KEY:-}" ]]; then echo GEMINI_API_KEY; return; fi
            ;;
    esac
    if [[ -n "${OPENAI_API_KEY:-}" ]]; then
        echo OPENAI_API_KEY
        return
    fi
    echo "Set a key for $1 (GPT_API_KEY / CLAUDE_API_KEY / GEMINI_API_KEY, or OPENAI_API_KEY)." >&2
    exit 1
}

smoke_dirs_for() {
    local model
    for model in "$@"; do
        case "$model" in
            claude-opus-5-5) echo jobs/hl-v2-smoke-fiat; echo jobs/hl-v2-smoke-maternal ;;
            gemini-4-neon) echo jobs/hl-v2-smoke-diamonds ;;
            gpt-6-astra) echo jobs/hl-v2-smoke-diabetes ;;
        esac
    done
}

run_hl_job() {
    local model=$1 dataset=$2 job=$3 key_env
    shift 3
    : "${OPENAI_BASE_URL:?Set the custom model endpoint}"
    key_env=$(key_env_for "$model")
    uv run --no-sync harbor run -p "$dataset" --job-name "$job" --force-build \
        --agent jev_harbor.agents.pi_hl:PiHLAgent -m "custom/$model" \
        --ak "api_key_env=$key_env" \
        --ak reasoning_effort=medium --ak session_timeout_sec=900 \
        --ak candidate_concurrency=1 --agent-timeout-multiplier 1 \
        --n-concurrent 3 --max-retries 3 \
        --retry-include UnknownApiError \
        --retry-include ApiOverloadedError --retry-include ApiRateLimitError \
        --retry-include NetworkConnectionError --retry-include ApiInternalServerError \
        --retry-include ApiConnectionClosedError --retry-include ApiResponseStalledError "$@"
}

check_budget() {
    local dir logs=()
    for dir in $(smoke_dirs_for "${models[@]}"); do
        logs+=("$dir"/*/agent/seed_seed.jsonl)
    done
    uv run --no-sync python scripts/check_hl_budget.py "${logs[@]}"
}

case "${1:-}" in
    prepare)
        [[ $# == 1 ]] || usage
        : "${OPENAI_BASE_URL:?Set the custom model endpoint}"
        host=$(uv run --no-sync python -c 'import os, urllib.parse
print(urllib.parse.urlsplit(os.environ["OPENAI_BASE_URL"]).hostname or "")')
        [[ -n "$host" ]] || usage
        docker build -f docker/hl-harbor/Dockerfile -t jev-hl-harbor:v2 .
        uv run --no-sync python -m jev_harbor.generate_tasks --mode hl --roster subset-23 \
            --output-dir harbor_tasks/v2 --allowed-hosts "$host" --hl-timeout 12600
        ;;
    smoke)
        shift
        select_models "$@"
        # Harbor resumes jobs by name. Check target smoke dirs before starting any session.
        for dir in $(smoke_dirs_for "${models[@]}"); do
            if [[ -e "$dir" ]]; then
                echo "Existing smoke job $dir. Move previous smoke jobs aside before rerunning." >&2
                exit 1
            fi
        done
        for model in "${models[@]}"; do
            case "$model" in
                claude-opus-5-5)
                    run_hl_job claude-opus-5-5 "$tasks/Another-Dataset-on-used-Fiat-500-r0f0" \
                        hl-v2-smoke-fiat --ak hl_rounds=0
                    run_hl_job claude-opus-5-5 "$tasks/maternal_health_risk-r0f0" \
                        hl-v2-smoke-maternal --ak hl_rounds=0
                    ;;
                gemini-4-neon)
                    run_hl_job gemini-4-neon "$tasks/diamonds-r0f0" \
                        hl-v2-smoke-diamonds --ak hl_rounds=0
                    ;;
                gpt-6-astra)
                    run_hl_job gpt-6-astra "$tasks/diabetes-r0f0" hl-v2-smoke-diabetes
                    ;;
            esac
        done
        check_budget
        ;;
    check-budget)
        shift
        select_models "$@"
        check_budget
        ;;
    sweep|export)
        action=$1
        shift
        select_models "$@"
        for model in "${models[@]}"; do
            job="hl-v2-subset23-$model"
            if [[ $action == sweep ]]; then
                run_hl_job "$model" "$tasks" "$job"
            else
                uv run --no-sync python -m jev_harbor.export_results "jobs/$job" \
                    --output-dir "outputs/harbor-$job" --cross-check
            fi
        done
        ;;
    *) usage ;;
esac
