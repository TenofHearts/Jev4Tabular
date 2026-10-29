# Jev on TabArena

Evaluate TypeSafe Jev as a direct zero-shot classifier on TabArena v0.1 binary and
multiclass datasets. `fit` records original feature names and the class vocabulary;
it does not learn parameters, retain training rows, or send labeled examples.
Each test row produces one `Choice` question. Regression and multilabel tasks are
outside this project.

The integration follows the official [TypeSafe Python SDK](https://docs.typesafe.ai/sdk/python)
and TabArena's [hosted-system example](https://github.com/autogluon/tabarena/blob/f5f2c7ad99f2b61ace44a839aef7bf5b7dd35bc4/examples/benchmarking/run_quickstart_tabarena_system.py).
TabArena and bencheval are pinned to commit
`f5f2c7ad99f2b61ace44a839aef7bf5b7dd35bc4`. Classification tasks and official outer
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

**Lock status:** this workspace has no generated `uv.lock`. Shell networking was
unavailable during implementation, and the local cache does not contain the SDK
or TabArena. Generate and commit the lock with `uv lock` on a network-enabled
machine, then use `uv sync --locked --extra tabarena --group dev`. Full dependency
resolution and real-library integration remain to be verified there; direct pins
are not a substitute for a transitive lock.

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

Before each real run, a single synthetic sentiment request resolves the alias to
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
Concurrency defaults to two, bounded across row requests; tasks run sequentially.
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
the declared classes, be finite and bounded, sum to one within `1e-5`, and agree
with the selected choice; invalid responses are rejected and not cached.

## Outputs and recovery

Runs are grouped under `output_dir/<experiment-fingerprint>/`. The fingerprint
covers configuration, selected jobs, model identity, upstream revision, and
installed package versions. Each job directory contains:

- `predictions.json`: original class order, original test indices, predicted labels,
  and probability matrix in that order.
- `requests.json`: successful request/cache timings, model, request IDs, token usage,
  and cache-hit flags. Token totals in `result.json` count new calls only.
- `result.json`: official task score and error, elapsed times, cache counts, and
  usage totals; written atomically only after all predictions and metrics succeed.
- `status.json`: running, completed, failed, or interrupted state and structured
  error information. Error bodies and exception strings are excluded.

`metadata.json` records redacted configuration and package versions;
`summary.json` lists every completed, failed, or interrupted job. Failed tasks
produce a nonzero CLI exit code; partial runs are never marked complete. No
aggregate leaderboard is computed from incomplete results. Resolution usage is
recorded separately in the run summary.

Rerun the same command to resume. Completed jobs are skipped; unfinished jobs reuse
successful per-row cache entries. Each successful response is atomically cached
immediately, so interruption loses at most in-flight responses. A request whose
response never reached disk may be billed again. Request content, schema, class
order, instructions, descriptions, endpoint, or model changes isolate the cache.
The resolution probe is repeated on every invocation to detect alias movement.
Do not run two processes concurrently against the same output directory.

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
numpy 2.2.1 and a locally cached PyYAML 6.0.3. Real-library tests and transitive
locking require the installation step above. No paid experiments have been run.
