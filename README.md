# Jev on TabArena

Evaluate TypeSafe Jev and LLMs on TabArena v0.1 binary, multiclass, and regression
datasets. Zero-shot `fit` records schema information and the class vocabulary or
training target range. LLMs support an opt-in few-shot protocol. Jev sends a
`Choice` question for classification or a `Score` question for regression and
shares up to 50 questions per HTTP request.

The integration follows the official [TypeSafe Python SDK](https://docs.typesafe.ai/sdk/python)
and TabArena's [hosted-system example](https://github.com/autogluon/tabarena/blob/f5f2c7ad99f2b61ace44a839aef7bf5b7dd35bc4/examples/benchmarking/run_quickstart_tabarena_system.py).
TabArena and bencheval are pinned to commit
`f5f2c7ad99f2b61ace44a839aef7bf5b7dd35bc4`. Tasks and official outer
splits are discovered from its shipped metadata. The runner uses TabArena's task
loaders, `get_train_test_split`, `ExternalSystemModel`, and task-selected AutoGluon
scorers. There is no tuning, validation split, bagging, or baseline substitution.

## Install

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). From the repository root:

```sh
uv lock
uv sync --extra tabarena --group dev
uv run jev-tabular check-config
uv run jev-tabular list-tasks
uv run jev-tabular run --dry-run
```

Core dependencies and dev tools have exact direct pins in `pyproject.toml`; the
TabArena dependencies are isolated in the `tabarena` extra. `uv sync --no-dev`
installs the independent classifier and configuration/API commands. TabArena's
extra brings a larger AutoGluon dependency tree even though no baseline is fitted.

A generated `uv.lock` now records the resolved dependencies. Use
`uv sync --locked --extra tabarena --group dev` for subsequent installations.

## Credentials and explicit API checks

```sh
cp .env.example .env
# Edit .env and set TYPESAFE_API_KEY, then export it:
set -a
. ./.env
set +a
uv run jev-tabular check-config
uv run jev-tabular check-api
```

The CLI does not automatically source `.env`. `check-config` is local, accepts no
credential fields, and shows only credential presence. `check-api` makes **one
explicit inference request**, subject to configured SDK retries; it reports model
identity, token usage, request ID, and elapsed time. No live requests are made by
the test suite or during `--dry-run`.

Before each Jev run, a single synthetic sentiment request resolves the alias to
the concrete model returned by the API. All subsequent requests use that concrete
name. If the API returns only an unresolved alias, the command fails before
benchmark prediction; configure a concrete model name returned by the service.
A changed response model fails the affected task. Cache identity includes the
endpoint, requested model, and resolved model. An API that reports an alias as if
it were a version cannot provide reproducible caching; the service's `model`
field is assumed to follow its documented resolved-model contract.

## Configure and run

```sh
uv run jev-tabular run --config configs/smoke.yaml --dry-run
uv run jev-tabular run --config configs/smoke.yaml
uv run jev-tabular run --config configs/full.yaml --dry-run
uv run jev-tabular run --config configs/full.yaml
```

The default smoke configuration selects the smallest classification dataset by
metadata test-row count and only `r0f0`. It evaluates that split's **entire** test
partition. The full configuration selects every binary/multiclass dataset and all
official splits. Smoke selection is deterministic, but does not promise both
classification types; offline fixtures cover both. `list-tasks` applies the
supplied configuration; use `--config configs/full.yaml` to show the full grid.
Dry-run uses metadata only and shows jobs and estimated prediction calls before
cache hits, plus the one resolution request. Metadata row counts can be
approximate, so actual call counts may differ. Retries add HTTP attempts.

YAML paths are relative to the current working directory. Edit the endpoint,
model, per-HTTP-operation timeout in seconds, SDK retry count, concurrency,
dataset names, split IDs (`r{repeat}f{fold}`), cache directory, and output directory.
`batch_size` is set to 50 in both configs and the estimator default. Each HTTP
request contains up to 50 row-specific Choice questions; only uncached rows are
sent. Batches shrink dynamically for wide rows, with a hard cap of 50. Row features
live inside each question's structured instructions, while shared state contains
the target name.

`max_input_tokens: 60000` and `max_question_tokens: 30000` set conservative sizing
budgets below Jev's standard request/question context limits. The SDK exposes no
local Jev tokenizer, so sizing counts UTF-8 JSON bytes plus framing headroom; this
is an estimate, not an exact token count. A large single-row estimate is sent
alone, since the estimate may overstate its actual tokens. If the API explicitly
returns HTTP 400 with `max_tokens_exceeded`, the batch is bisected and retried,
retaining successful children. Other HTTP 400 errors are not blindly retried. A
single row rejected for context size is recorded explicitly; features are never
silently dropped and long-context mode is not enabled.
`--batch-size 50` overrides YAML; `--batch-size 1` restores single-row requests.

Concurrency remains 24 **HTTP requests**, so up to 1,200 row decisions can be in
flight. There is no explicit requests-per-second limiter. Free workers take
another batch immediately. Tasks run sequentially.
The SDK owns retry policy, including which transient HTTP statuses to retry and
its total retry budget. Authentication failures are not retried by this project.

Provide semantic descriptions for opaque labels before interpreting results:

```yaml
instructions:
  YOUR_DATASET: "Predict the named target using the supplied measurements."
label_descriptions:
  YOUR_DATASET:
    0: "Meaning of the original numeric label zero"
    1: "Meaning of the original numeric label one"
```

Keys must match the original label type: quote string labels, leave numeric labels
numeric. Descriptions are optional and should describe classes, never labeled
examples. Unexplained numeric labels carry little semantic information and may
make zero-shot predictions meaningless. Each request includes the real feature
names, JSON `null` for missing cells, the target name, and the original class
values/descriptions. It excludes the row's target. Option names `class_0`,
`class_1`, … reversibly map to `classes_` in order. Probabilities must cover exactly
the declared classes and be finite and bounded. Two-decimal outputs may deviate
from a sum of one by at most `0.005 * class_count`, capped at `0.05`; accepted
vectors are normalized. Other outputs retain the `1e-5` sum tolerance. Larger
errors, missing classes, and unknown choices remain invalid.

Evaluated predictions use probability argmax. If the API-selected choice differs,
it is retained with a warning instead of failing the row. `confidence` always
means the API's confidence in its own choice, not the maximum evaluated
probability. Both choices are recorded separately.

## Compare row batching

```sh
uv run jev-tabular benchmark-batches --config configs/smoke.yaml
```

This compares 10 and 50 row-specific Choice questions per request on the first
selected split's entire test partition. Features live in each question's structured
instructions; shared state contains only the target name. Three trials of each
size run in alternating order at the configured HTTP concurrency, with prediction
caching bypassed. All answers, confidence, usage, timings and metrics are saved
under `output_dir/batch-benchmark/<dataset>/<split>/`. The report selects the
lower median wall time only if every trial returns valid predictions for every
row. A failed preflight records its error and selects no winner. Existing smoke
and full-suite results are preserved.

## Outputs and recovery

`--output-dir` overrides the YAML output directory. Runs write directly into that
directory, with readable dataset and split paths:

```text
outputs/full/
  metadata.json
  summary.json
  results.csv
  jobs/<dataset>/<split>/
    predictions.json
    requests.json
    batches.json
    result.json
    status.json
    row_failures.json
```

`results.csv` is updated after every completed or reused job and includes official
scores, errors, timings, request counts, and paths to detailed results.
`summary.json` records completed, reused, failed, and interrupted jobs. Task
progress is printed to stderr. A result is marked complete only after predictions
and metrics are safely written. Failed runs exit nonzero.

Resume the current output directory with an explicit flag:

```sh
uv run jev-tabular run --config configs/full.yaml --resume
```

To expand from the completed smoke test into the full suite, reuse its completed
jobs while writing the full run into `outputs/full`:

```sh
uv run jev-tabular run --config configs/full.yaml --resume outputs/smoke --dry-run
uv run jev-tabular run --config configs/full.yaml --resume outputs/smoke
```

This skips the exact completed dataset/split, not its other splits. `--resume`
can be repeated for multiple source directories. The original hashed output layout
is readable, so existing smoke results need no migration. Reused predictions stay
in their original directory; `results.csv` links to them. The full run remembers
its sources, so subsequent invocations need only `--resume`.

Resume pins the recorded concrete Jev model and verifies endpoint, protocol,
task identity, instructions, and class descriptions before reusing results.
Incompatible results are rejected. Starting without `--resume` refuses to
overwrite a directory containing run metadata; choose a new `--output-dir`
for a separate experiment. No new predictions are made by dry-run.

`result.json` counts actual batch calls in `prediction_requests` and separately
reports `prediction_rows`, `cache_hits`, and `batch_size`. `batches.json` retains
one entry per HTTP call, with row positions, elapsed time, raw answers and usage.
Token totals count each batch once, even if some answers are invalid. Context-size
rejections and split attempts are recorded with token estimates and the provider's
error body; they count as HTTP calls, without invented token usage. Row records
refer to their batch request ID and mark usage as batch-scoped. Dry-run estimates
HTTP batches at the row cap separately from prediction rows; token sizing can
increase call counts, and cache savings and retries are not included.

Batch-mode caches use the actual question-scoped row layout, independently of
batch size. This keeps cached rows reusable when changing 50 to another batch
size. The earlier single-row layout has separate cache keys. Existing completed
jobs remain reusable through `--resume`; old artifacts are preserved and only
unfinished work uses the new batching setting.

`predictions.json` includes row-aligned `confidence`, `api_choice`, and
`evaluated_choice` arrays. `requests.json` also retains raw probabilities and
normalization/choice-mismatch warnings; cached responses preserve the original
probabilities and API confidence. Legacy cache entries have `null` confidence;
no extra requests are made to backfill missing historical data.

A row error does not stop the remaining test rows. Incomplete splits save the full
row order in `predictions.json`, with `null` predictions/probabilities for failed
rows. `row_failures.json` identifies each failed row by zero-based position and
original index, with a specific validation reason or sanitized API error,
underlying exception type, and request ID when available. Rejected answers also
retain their model, confidence, choice, probability vector, and token usage. For example, probability
validation reports the actual sum and expected tolerance. `status.json` and the
run summary show successful and failed row counts. Metrics are computed only
when every row succeeds; incomplete splits have no completion marker and exit
nonzero. On resume, cached successful rows are reused and missing rows are retried.
Account-wide HTTP 401/402/403 errors stop the run instead of failing every row.
HTTP 402 indicates Payment Required; check the provider account's billing, credit
or quota. Connection retry settings are unchanged. Existing processes must be
restarted to load this behavior.

Unfinished jobs reuse successful per-row cache entries. Responses are cached
atomically, so interruption loses at most in-flight responses. The resolution
probe is repeated on each live invocation. Cache keys include request content
and model identity. Token totals count new calls only; resolution usage is
recorded separately. Do not run two processes against the same output directory.

Boolean-label scoring uses explicit column reindexing, so `False`/`True` classes
are treated as labels rather than a Boolean mask. Previously scoring-failed jobs
can be retried with `--resume`, reusing their cached predictions. Restart any
running process before resuming to load the corrected scorer and dynamic batching.

## Start fresh with confidence

Stop any running experiment first. From the repository root, remove the generated
runs and prediction cache, then start the full configuration without `--resume`:

```sh
rm -rf outputs cache/predictions
uv run jev-tabular run --config configs/full.yaml
```

This deletes previous results and cached predictions. Clearing only `outputs`
is insufficient: older cached responses may lack API confidence and would still
be reused. The credential file `.env` and installed dependencies are preserved.
Load `.env` into your shell as shown above before starting the command.

## Offline verification

```sh
uv run python -m unittest discover -s tests -v
uv run --extra tabarena python -m unittest discover -s tests -v
uv run ruff check src tests
```

The core suite uses in-memory fixtures and injected SDK clients. It checks binary
and multiclass ordering, reversible labels, original feature serialization,
missing cells, target exclusion, malformed/authentication failures, SDK retry
configuration, bounded concurrency, cache invalidation, task selection, redaction,
completed-job resume, and interrupted-row recovery. When the SDK and TabArena are
installed, additional network-free tests use the SDK's real `MockTransport` for
transient retries and HTTP 401, and the real `ExternalSystemModel` and official
scorers for binary/multiclass fixtures. Missing optional libraries skip those
checks explicitly.

Implementation verification in this workspace used Python 3.12.8, pandas 2.2.3,
numpy 2.2.1 and a locally cached PyYAML 6.0.3. All offline checks, including the installed SDK and TabArena integrations,
pass. The completed live smoke result remains under `outputs/smoke`.

## LLM smoke test

Install the `llm` extra and export `OPENAI_API_KEY`. The smoke config uses
`gpt-6.2-astra` with `api.options.reasoning_effort: low`, four concurrent requests,
and the isolated cache `cache/llm/gpt-6.2-astra-low`. GPT-6.2 Astra's lowest
supported reasoning effort is `low`.

```sh
uv sync --locked --extra tabarena --extra llm --group dev
uv run jev-tabular check-config --config configs/llm-smoke.yaml
uv run jev-tabular check-api --config configs/llm-smoke.yaml
uv run jev-tabular run --config configs/llm-smoke.yaml --dry-run
uv run jev-tabular run --config configs/llm-smoke.yaml
uv run jev-tabular run --config configs/llm-smoke.yaml --resume
```

`credential_env` names the environment variable holding the LLM key; its value is
never written to run metadata. LLM endpoints include the API prefix (for example,
`https://api.openai.com/v1`). Each row uses structured JSON. Classification returns
a hard choice, a complete ranking, and relative class plausibility scores.
Regression returns a point estimate and an approximate 80% prediction interval.
Both `requests.json` and `predictions.json` retain the auxiliary fields. A valid
choice or point estimate is usable with missing or malformed auxiliary fields.
Set `reasoning_effort`, `max_completion_tokens`, and
`service_tier` under `api.options`. Omitted options use the endpoint's defaults.
The completion token limit includes reasoning tokens. The smoke config starts at
2,048 tokens and retries an answer cut off at that limit once at 8,192 tokens.

`check-api` and runs with pending splits probe the API with a synthetic row using
the selected generation settings. A rejected request stops the run before sending
dataset rows. Predictions use the returned model ID for the whole run. A fully
reused run skips the API. Cache and resume checks include the model, generation
settings, and structured output version. Request logs and failure diagnostics
record finish reasons, sanitized refusals, request IDs, and token usage when reported.
Set `api.pin_model_snapshot: false` for a proxy that accepts only the configured
model alias. Each response must still match the model reported during preflight.

Cache writes use two-character hash prefixes to distribute entries across
directories. Existing flat entries are still read. Cached LLM responses preserve
the parsed auxiliary fields, and the run artifacts use validated versions with
`null` for invalid per-class scores. Resume prefers the current run, then
explicit sources in the order supplied, then their transitive sources.

Use `api.protocol: responses` for an OpenAI Responses endpoint, or
`api.deployment: local` and a loopback `/v1` URL for a compatible local server. Use
`api.response_format: json_object` with endpoints that support JSON mode. The
harness checks the primary prediction in both modes. For compatible
Chat Completions servers, `api.options` accepts `seed` and the legacy `max_tokens`
cap. Set `temperature` or `top_p` for endpoints with inactive reasoning. Local mode
uses `LOCAL_LLM_API_KEY` by default when the server requires a credential.

Set `few_shot_examples` to send sampled training rows before the test row. It
defaults to zero. `balanced-v1` gives each class as many examples as possible
under an equal allocation and redistributes unused slots when a class runs out.
For regression it balances across up to ten empirical target-rank bins. Use
`stratified-v1` for allocation proportional to stratum sizes. Both strategies
draw without replacement and interleave strata in seed-dependent round-robin
order. Set `few_shot_seed` to reproduce the example selection and order.

`--few-shot-examples`, `--few-shot-strategy`, and `--few-shot-seed` override YAML.
Each completed few-shot `result.json` records the original `example_indices` in
prompt order. For classification, `example_class_counts` records the sampled
count for each prompt class identifier and label. Resume checks require matching
few-shot settings. Requests with identical serialized prompts, model identity,
and generation settings share row-cache entries. The LLM input budget estimates
one token per four UTF-8 bytes of the serialized prompt and schema.

The model interface is `fit(X, y)`, `predict_result(X)`, and `cleanup()`.
`PredictionResult` contains original-label predictions, optional probabilities,
row diagnostics and failures. `data.py` prepares the shared schema and label
vocabulary. `evaluation.py` computes primary and supplementary metrics.
`runner.py` and `runs.py` own persistence and resume. Jev retains its existing
batch implementation and cache keys. `backends/llm.py` owns only its prompt, choice parser,
transport and adapter, delegating cached row execution to `inference.py`.

Incomplete LLM splits retain successful labels and null failed rows. The harness
scores complete splits and checks instructions and label descriptions before
reusing completed results.

Use `--row-progress-seconds 30` for periodic split updates and
`--max-consecutive-row-failures 50` to stop submitting rows after 50 consecutive
uncached failures in completion order. Requests already in flight finish and
valid predictions enter the cache. The split remains incomplete, with attempted
failures and unattempted rows reported separately. Both settings are also
available in YAML as `row_progress_seconds` and `max_consecutive_row_failures`.

## LLM benchmark subset and comparison

`configs/llm-gpt-6-astra-subset-23.yaml` (and `configs/llm-claude-opus-5-5-subset-23.yaml`) select the 23 core datasets on `r0f0`. Remove
`selection.splits` to schedule all 396 official splits. The smaller
`configs/llm-subset.yaml` covers nine tasks. `--max-rows` samples test rows per
split with seed 0, stratifying by class for classification and by empirical
target quantiles for regression. The cap and sampling method are in run metadata.

```sh
uv run jev-tabular run --config configs/llm-gpt-6-astra-subset-23.yaml --max-rows 20 --dry-run
uv run python scripts/compare_runs.py outputs/llm-subset-23-gpt-6-astra outputs/full > comparison.csv
```

The report includes completed splits with matching TabArena revisions and test
rows across all input runs. Matthews correlation coefficient is the primary
metric for hard-label runs, alongside accuracy, chance-adjusted balanced accuracy,
and macro F1. Multiclass macro MRR averages reciprocal rank within each class
with valid, complete rankings, then averages across those classes. Adjusted
macro MRR uses the expected reciprocal rank of a uniform random ordering as its
zero point. `ranking_valid_rate` reports the fraction of evaluated rows used.

NRMSE divides RMSE by the population standard deviation of the evaluated targets.
NMAE divides MAE by the MAE of the constant median prediction. Interval coverage
and mean interval width use rows with finite, ordered bounds, and width is scaled
by the evaluated target standard deviation. `interval_valid_rate` reports the
fraction of evaluated rows with valid bounds. Spearman correlation uses average
ranks for ties. Undefined metrics appear as blank CSV cells. `results.csv`
includes input, output, reasoning, and cached input token totals for new
prediction calls, including truncation retries.

Backend-specific modules live under `src/jev_tabular/backends/`:

```text
jev_tabular/
  backends/
    __init__.py       # Backend/model factories and processing signatures
    jev/             # Jev API, classifier, adapter, batching and batch benchmark
    llm.py           # LLM prompt, parser, API transport and adapter
  data.py            # Shared table/schema preparation
  evaluation.py      # Shared evaluation
  inference.py       # Cached row execution
  runner.py          # Shared run orchestration
  runs.py            # Shared resume and reports
```

CLI commands and configuration files are unchanged. Python backend imports now use
`jev_tabular.backends.jev.*` and `jev_tabular.backends.llm`; the public
`from jev_tabular import JevClassifier` import is preserved.

## Regression

The shipped configurations explicitly select classification only with
`problem_types: [binary, multiclass]`. Regression remains opt-in in these configs.
Jev uses 10 anchors to respect the live service score criteria limit.

Discovery includes binary, multiclass, and regression tasks when
`selection.problem_types` is omitted. Unrestricted configurations can therefore
schedule additional datasets. Filter
the same discovery grid with optional `selection.problem_types`:

```yaml
selection:
  problem_types: [regression]  # Or [binary, multiclass] for classification only.
```

Both backends preserve feature names and target units and require finite numeric
training targets. Jev retains only the training-target minimum and maximum and
uses 10 evenly spaced anchors (score levels 0–9). Fractional expected scores map
linearly back to target units, so predictions are bounded by the training range.
Constant training targets produce constant predictions with no prediction requests.
In zero-shot runs, only the training target range is shared for LLM regression.
The LLM can predict values beyond that range, and its approximate 80%
prediction interval is stored alongside the point estimate.

Regression uses the official task-selected AutoGluon scorer on raw numeric targets
and predictions. Results contain `metric`, `score`, and `error`, without accuracy;
the existing CSV accuracy column is blank. Prediction artifacts have empty class
metadata and no probability matrix. Regression policy versions are persisted and
part of request cache identities. Failed rows remain incomplete and only validated
responses enter the cache. Completed classification jobs, including legacy runs,
remain reusable independently in mixed runs. The confidence-analysis report script
skips regression results.

The regression-v2 policy replaces the rejected 21-anchor rubric. Its cache identity
and resume checks prevent reuse of regression-v1 results; classification cache
identities and completed results are unchanged.

## Additional decision backends

OpenAI Decisions, H2O-Lightning-31B/4B, Jeff-1.1-Medium, Mammoth-1,
GLiDE 1.2 and StartLux Decision v1.1 are available through the decision adapter.
Use the hosted or local-server examples in `configs/tfm/`. See
[TFM_BACKENDS.md](TFM_BACKENDS.md) for availability, installation, configuration
and adaptation limitations, including provider confidence and regression semantics.

## Runtime CLI overrides

Common runtime settings can override YAML with `--batch-size`, `--concurrency`,
`--max-input-tokens`, `--max-question-tokens`, `--timeout` (seconds), `--retries`,
and `--cache-dir`. These also work with `check-config` to inspect effective values.
`--output-dir` and `--resume` apply to `run` only. Overrides are validated together,
recorded in run metadata, and never written back to YAML. Model identity, provider
options (including reasoning controls), instructions, and task selection stay in YAML.
Token budgets control the harness's size estimates; they do not change server context.

For a fresh batching test against the existing 4K-context H2O server:

```sh
trial=$(date +%Y%m%d-%H%M%S)
uv run --no-sync jev-tabular run \
  --config configs/tfm/h2o-lightning-4b-gguf-8gb-local.yaml \
  --batch-size 8 --concurrency 1 \
  --max-input-tokens 3500 --max-question-tokens 3000 \
  --cache-dir "cache/tfm/h2o-batch8-$trial" \
  --output-dir "outputs/tfm/h2o-batch8-$trial"
```

## Tree modeling agent

Each dataset split starts its own networkless training container with a fresh
in-memory workspace. A successful submission ends the agent loop. The runner
removes the training container before staging test features for a second,
disposable evaluation container. Only the host sees test labels and API keys.
Completed jobs can be reused with `--resume`. Failed jobs start from scratch.

Use a local Linux Docker daemon, Python 3.12 and the LLM and TabArena extras.
Review the configured OpenAI-compatible endpoint before setting
`OPENAI_API_KEY`. The agent may send training samples and tool output to that
endpoint. Original column names and labels may reveal the task even though the
runner omits dataset names and OpenML identifiers.

```sh
uv sync --extra llm --extra tabarena
docker build -f docker/tree-agent/Dockerfile -t jev-tree-agent:v1 .
uv run --no-sync jev-tabular check-sandbox --config configs/tree-agent-smoke.yaml
uv run --no-sync jev-tabular run --config configs/tree-agent-smoke.yaml
uv run --no-sync jev-tabular run --config configs/tree-agent-subset-23.yaml --dry-run
```

Remove `--dry-run` to run Core-23. The default per-job training budget is
40 turns and 600 seconds with 4 CPUs, 8 GiB RAM and 256 processes. Evaluation
has a separate 180-second timeout. Set `agent.allow_python_tool: false` to
hide Python and custom factories. A tool timeout ends the job. The runner
records the image ID, agent settings, turn trace and container removal status.
Rebuild after changing the runtime. Resume requires a matching image ID.

The toolbox fits an ordinal encoder on each training fold. Use `ordinal` to
preserve NaNs, `median` to impute them, or `auto` for family defaults.
Rank blends weight probabilities by agreement on the class ordering within
each row. Blends containing node edits reuse the fitted trees without a CV
score. Stacking and CV require refitting, which changes node identities.

Editable conversion supports standard numeric trees on this encoded matrix. Use
a custom bundle for native categorical splits or specialized objectives. The
agent can submit a saved handle or write `/work/submission/model.py` with
`load_model(bundle_dir)` and a matching `manifest.json` as described in
[the agent prompt](src/jev_tabular/backends/tree_agent/prompts.py).
The host accepts bounded regular files and fixed-size numeric prediction streams.
Treat saved submissions as untrusted code and never import or unpickle them on
the host. Traces can contain training data.

Run `JEV_DOCKER_TEST=1 uv run --no-sync pytest tests/test_tree_agent_*.py`
for container checks, a two-job isolation and resume test, and a scripted
diabetes run. This uses real Docker and TabArena data without an LLM request.

## Reusable training rules

Generate rules once per training split and reuse them with Jev or any TFM
decision provider. The smoke configs below select the same dataset and split.
Install the LLM and TabArena extras and use the existing `jev-tree-agent:v1`
Docker image. The example proposer sends training summaries and tool outputs
to `api.token-link.shop` using `OPENAI_API_KEY`. Review that endpoint before
running on sensitive data. The container itself has no network access.

```sh
uv run jev-tabular generate-rules --config configs/rule-agent-smoke.yaml --dry-run
uv run jev-tabular generate-rules --config configs/rule-agent-smoke.yaml
uv run jev-tabular run --config configs/smoke.yaml --rules-dir outputs/rules/smoke --output-dir outputs/jev-rules-smoke
uv run jev-tabular run --config configs/tfm/glide-1.2-api.yaml --rules-dir outputs/rules/smoke --output-dir outputs/glide-rules-smoke
```

Use each decision provider's normal credentials. Append `--dry-run` to
validate coverage before inference. Each selected task and split must have a
complete, matching `rules.json`. For the larger experiment, generate with
`configs/rule-agent-subset-23.yaml` and select the same datasets and splits
in the decision config. Its rules directory is `outputs/rules/subset-23`.

Stage 1 asks TabArena for the official training indices with an empty test
selection. Only training features, targets and task metadata enter the sandbox.
The proposer chooses how to analyze them with `inspect_dataset` and
`run_python`, then calls `submit_rules`. Defaults are 15 turns, 300 seconds
and 1,000 characters after trimming. Notes and traces remain in the generation
directory. Treat these files as training data. Check `rules_summary.csv` for
completed jobs and `summary.json` for failures. Use `--resume` in place to
retry unfinished jobs. An empty output directory starts fresh. Resume accepts
the original proposer alias or its resolved snapshot. You can add datasets
with their own label descriptions while keeping the descriptions for existing
datasets unchanged.

Stage 2 uses `--rule-placement state` by default, sending the rules once per
request. Use `--rule-placement instructions` in a separate output directory
to repeat the rules in every question. This placement requires a rules directory.
Both settings are also available in
YAML as `rules_dir` and `rule_placement`. Resume checks generation settings,
placement and the SHA-256 digest of each reused split. Omitting `rules_dir`
keeps the original decision prompts and cache keys.

## Harbor + Pi for ML and HL

This is a separate runner. Existing `jev-tabular` commands and historical outputs
use the original backends. Run the following from the repository root with Linux
containers and Docker Compose. Harbor's Docker egress sidecar needs NET_ADMIN
and NET_RAW. The Python environment running Harbor must also import `jev_harbor`.
For a global CLI use `uv tool install harbor==0.32.1.dev202612292217 --with-editable .`.
The examples use the project environment.

```sh
uv sync --extra harbor --extra tabarena
uv run --no-sync pytest tests/test_harbor_*.py
uv run --no-sync python -m unittest discover -s tests
uv run --no-sync ruff check src tests
docker build -f docker/ml-harbor/Dockerfile -t jev-ml-harbor:v1 .
docker build -f docker/hl-harbor/Dockerfile -t jev-hl-harbor:v2 .
uv run --no-sync python -m jev_harbor.generate_tasks --mode both \
  --roster smoke --output-dir harbor_tasks --allowed-hosts api.token-link.shop
```

Set `OPENAI_API_KEY` in the calling environment. Use a scoped, budget-limited
key. Pi and its bash tool can access that key and training rows. Each task
allows only the specified API hosts during the agent phase. The agent checks the
resolved endpoint and Harbor's active network policy against the hostnames saved
at task generation. The offline verifier receives test files after that phase.
After rebuilding `jev-ml-harbor:v1` or `jev-hl-harbor:v2`, add `--force-build` to
the next `harbor run` for the affected tasks to refresh their thin task images.
Do the same after regenerating task data.

```sh
export OPENAI_BASE_URL=https://api.token-link.shop/v1
uv run --no-sync harbor run -p harbor_tasks/ml/diabetes-r0f0 \
  --agent jev_harbor.agents.pi_ml:PiMLAgent -m custom/gpt-6-astra \
  --ak reasoning_effort=low
uv run --no-sync harbor run -p harbor_tasks/hl/diabetes-r0f0 \
  --agent jev_harbor.agents.pi_hl:PiHLAgent -m custom/gpt-6-astra \
  --ak reasoning_effort=medium --ak hl_rounds=1 --ak hl_candidates_per_round=2
uv run --no-sync python -m jev_harbor.export_results jobs/JOB_NAME \
  --output-dir outputs/harbor-JOB_NAME --cross-check
```

For native providers unset `OPENAI_BASE_URL`, select `openai/MODEL`,
`anthropic/MODEL` or `google/MODEL` and supply the corresponding `OPENAI_API_KEY`,
`ANTHROPIC_API_KEY` or `GEMINI_API_KEY`. Regenerate tasks with the matching
hostnames. Custom endpoints accept `--ak base_url=...`, `--ak api_key_env=NAME`,
`--ak model_api=openai-responses` (default `openai-completions`),
`--ak max_tokens=8192`, `--ak supports_developer_role=true` and
`--ak supports_store=true`. Both compatibility flags default to false.
ML uses 40 turns by default. HL uses a wall-clock deadline with remaining
seconds on tool results. Set an optional turn cap with `--ak max_turns=N`.

After auditing the smoke results, generate `--roster subset-23` using the same
command and run one mode at a time with `-p harbor_tasks/ml` or
`-p harbor_tasks/hl` and `--n-concurrent N`. Each HL dataset runs a seed and
two rounds of four candidates. Sessions share a container and Unix account.
Use `--ak candidate_concurrency=N` for parallel candidates (default 1).
For each new candidate, the host runs each CV fold in a fresh process and
refits the audited factory on all training rows. It publishes the verified
winner after each stage, retaining the incumbent if every candidate fails.
Completed transcripts are sealed between sessions. The AST audit is a policy check. Run
only in an isolated environment, since submissions execute arbitrary Python.

Model workers require a Linux Docker host with Landlock enabled on x86-64 or
arm64. Agent setup checks for support before starting a session. Workers can
read their bundle, runtime libraries and private scratch space. The verifier
passes each worker its inputs directly, keeping training files and held-out
labels out of reach during CV and inference.

Session timeouts default to 600s ML and 900s HL (`--ak session_timeout_sec=N`).
The generator defaults to `--ml-timeout 660` and `--hl-timeout 12600`. Leave
headroom above the session budgets for setup, handoffs and verification.
Regenerate existing tasks to pick up the saved allowlist and data permissions.

Export each single-model, single-mode job to a fresh directory. The exporter
checks the job-level `result.json` against all trial files and rejects unfinished
jobs and nonempty destinations. Keep the generated tasks available for
`--cross-check`, which compares the signed reward with the
official scorer to 1e-9. Regression RMSE ratio uses the constant training-mean
predictor. The export preserves original test indices for `scripts/compare_runs.py`.
Native JSONL, ATIF trajectories and token totals are in the Harbor trial logs.
Exported `requests.json` is empty because Pi has no Jev request records.

### HL paper runs with Pi v2

Use the project environment above and export `OPENAI_API_KEY` and
`OPENAI_BASE_URL` for the custom endpoint. Run each step separately.

```sh
bash scripts/harbor_hl_v2.sh prepare
bash scripts/harbor_hl_v2.sh smoke
# Inspect jobs/hl-v2-smoke-*/*/agent/tournament.json before launching the sweep.
bash scripts/harbor_hl_v2.sh sweep
bash scripts/harbor_hl_v2.sh export
```

Preparation builds the v2 base image and writes a separate roster to
`harbor_tasks/v2/hl`. Smoke runs three seed sessions and one nine-session
tournament. Move previous smoke job directories aside before repeating the run.
The launcher rejects existing smoke jobs and checks only these four jobs for a
budget message in a Pi tool result. Repeat just that check with
`bash scripts/harbor_hl_v2.sh check-budget`.
Sweep runs GPT-6, Claude and Gemini sequentially with three
concurrent datasets, one candidate at a time. Append a single model ID
(`gpt-6-astra`, `claude-opus-5-5` or `gemini-4-neon`) to `sweep` or `export`
to target just that model. Each model has 900 seconds per Pi session and
12,600 seconds per dataset. No model-specific multiplier applies.

An explicit submission takes priority, including the starter. An invalid
explicit submission fails verification. Only a missing submission triggers
recovery. The host ranks frozen trials by mean fold score from their saved
out-of-fold predictions, breaking ties by numeric trial ID. It tries them in
order until one passes independent CV replay, refit and inference checks.
All attempts share the 390-second candidate verification ceiling. Only replayed
scores or verified starter scores enter the tournament. In later rounds,
a fallback must strictly improve the starter's verified CV. Otherwise the
original starter competes in its place, even if the tied fallback is smaller.
The log keeps the recovered trial's metrics and records `retained_starter_key`
when this substitution occurs. Explicit submissions remain eligible as chosen.
The launcher allows up to three Harbor retries for transient and unclassified
provider errors, including `UnknownApiError`.
Keep the tasks in place for export with the official scorer.
