"""Readable run paths and validated reuse of completed jobs, including legacy runs."""
import csv
import io
import json
from collections import deque
from pathlib import Path
from urllib.parse import quote

from .backends import processing_signature, regression_policy
from .data import ROW_SAMPLING
from .storage import canonical
from .tasks import TABARENA_REVISION


class RunError(ValueError):
    """A safe, actionable local run-management error."""


def check_output_protocol(config):
    """Protect root metadata even when the selected jobs do not overlap."""
    path = Path(config.output_dir) / "metadata.json"
    if path.is_file():
        metadata = json.loads(path.read_text())
        protocol = metadata.get("protocol")
        if (config.rules_dir or protocol in {"rule-agent-v1", "llm-rules-v1"}) and protocol != config.experiment_protocol:
            raise RunError(f"Output directory belongs to another protocol ({protocol}): {path.parent}")
        if config.rules_dir and metadata.get("processing_signature") != processing_signature(config):
            raise RunError(f"Output processing signature differs: {path}")


def job_directory(root, job):
    return Path(root) / 'jobs' / quote(job.dataset, safe='-_') / job.split


def resume_directories(paths):
    pending = deque(Path(p) for p in paths)
    seen = set()
    result = []
    while pending:
        root = pending.popleft()
        if root.resolve() in seen:
            continue
        seen.add(root.resolve())
        if not root.is_dir():
            raise RunError(f'Resume directory does not exist: {root}')
        result.append(root)
        metadata = root / 'metadata.json'
        if metadata.exists():
            pending.extend(Path(p) for p in json.loads(metadata.read_text()).get('resume_sources', []))
    return result


def _completion_markers(root):
    # Never descend into a job's submission, even if it contains a whole fake run.
    # A resume source can identify a run or the directory containing several runs.
    roots = [root] if (root / 'metadata.json').is_file() or (root / 'jobs').is_dir() else [
        path.parent for path in sorted(root.glob('*/metadata.json'))
    ]
    for run in roots:
        # Legacy runs used <run hash>/<job hash>/result.json.
        pattern = 'jobs/*/*/result.json' if (run / 'jobs').is_dir() else '*/result.json'
        yield from sorted(run.glob(pattern))


def completed_results(paths):
    """Use the first completed result, visiting direct sources before their ancestors."""
    results = {}
    for directory in resume_directories(paths):
        root = Path(directory)
        for marker in _completion_markers(root):
            result = json.loads(marker.read_text())
            if result.get('status') != 'complete':
                continue
            job = result['job']
            key = (str(job['task_id']), job['dataset'], job['split'])
            if key in results:
                continue
            if not all((marker.parent / name).is_file() for name in ('predictions.json', 'requests.json')):
                raise RunError(f'Completed job has missing artifacts: {marker.parent}')
            metadata_path = next((parent / 'metadata.json' for parent in marker.parents
                                  if (parent / 'metadata.json').is_file()), None)
            if metadata_path is None:
                raise RunError(f'Completed job has no run metadata: {marker}')
            metadata = json.loads(metadata_path.read_text())
            results[key] = (marker, result, metadata)
    return results


def prepare_resume(config, jobs, paths):
    """Match by official job identity and validate prediction semantics before reuse."""
    selected = {(str(j.task_id), j.dataset, j.split): j for j in jobs}
    matched = {key: record for key, record in completed_results(paths).items() if key in selected}
    versions = set()
    if config.rules_dir:
        from .rules import preflight
        rules = preflight(config, [selected[key] for key in matched])
    expected = processing_signature(config) if matched else None
    for key, (marker, result, metadata) in matched.items():
        if (selected[key].problem_type == "regression"
                and metadata.get("regression_policy") != regression_policy(config)):
            raise RunError(f"Resume regression policy differs: {marker}")
        previous = metadata['configuration']
        if previous.get('max_rows') != config.max_rows:
            raise RunError(f'Resume row cap differs: {marker}')
        if config.max_rows is not None and metadata.get('row_sampling') != ROW_SAMPLING:
            raise RunError(f'Resume row sampling differs: {marker}')
        if previous.get('model_type', 'jev') != config.model_type:
            raise RunError(f'Resume model type differs: {marker}')
        signature = metadata.get('processing_signature')
        if config.rules_dir and result.get('rules_digest') != rules[key[1:]]['rules_digest']:
            raise RunError(f'Resume rules_digest differs: {marker}')
        if signature is None and (config.rules_dir or config.model_type in {'llm', 'tree-agent', 'hl-agent'}):
            raise RunError(f'Resume processing signature missing: {marker}')
        if (config.model_type == 'hl-agent' and isinstance(signature, dict)
                and isinstance(signature.get('agent'), dict)
                and 'hl_candidate_concurrency' in signature['agent']):
            signature = {**signature, 'agent': {k: v for k, v in signature['agent'].items()
                                                if k != 'hl_candidate_concurrency'}}
        if signature is not None and signature != expected:
            raise RunError(f'Resume processing signature differs: {marker}')
        model = metadata['model_identity']['model']
        if (previous['api']['endpoint'] != config.api.endpoint
                or metadata.get('tabarena_revision') != TABARENA_REVISION
                or metadata.get('protocol') != config.experiment_protocol
                or (config.api.model not in {model, previous['api']['model']}
                    and not (config.model_type == 'jev' and config.api.model in {'jev', 'jev-latest'}))):
            raise RunError(f'Resume model, endpoint or protocol differs: {marker}')
        dataset = selected[key].dataset
        for field in ('instructions', 'label_descriptions'):
            default = '' if field == 'instructions' else {}
            if canonical(previous.get(field, {}).get(dataset, default)) != canonical(getattr(config, field).get(dataset, default)):
                raise RunError(f'Resume {field} differs for {dataset}')
        job = selected[key]
        if result['job']['metric'] != job.metric or result['job']['problem_type'] != job.problem_type:
            raise RunError(f'Resume task definition differs for {dataset}')
        versions.add(model)
    if len(versions) > 1:
        raise RunError('Resume sources contain different resolved models; choose one run')
    if versions and config.model_type not in {'llm', 'tree-agent', 'hl-agent'}:
        config.api.model = versions.pop()
    return matched


def write_results(root, completed):
    """A single table for all completed jobs, including reused results."""
    stream = io.StringIO()
    metric_fields = ['metric', 'score', 'error', 'accuracy', 'mcc', 'adjusted_balanced_accuracy',
                     'macro_f1', 'macro_mrr', 'adjusted_macro_mrr', 'ranking_valid_rate',
                     'nrmse', 'nmae', 'spearman_rho', 'interval_coverage', 'normalized_interval_width',
                     'interval_valid_rate']
    extra_metrics = sorted({key for _, result in completed for key in result['metrics']} - set(metric_fields))
    statistics = ['evaluated_rows', 'prediction_requests', 'cache_hits', 'total_seconds']
    token_fields = ['input_tokens', 'output_tokens', 'reasoning_tokens', 'cached_input_tokens']
    fields = ['dataset', 'split', 'problem_type', *metric_fields, *extra_metrics,
              *statistics, *token_fields, 'result_path']
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for path, result in completed:
        job = result['job']
        writer.writerow({**{k: job[k] for k in ('dataset', 'split', 'problem_type')},
                         **result['metrics'],
                         **{k: result.get(k, '') for k in statistics},
                         **{k: result.get('tokens', {}).get(k, '') for k in token_fields},
                         'result_path': str(path)})
    # Replace atomically so readers never observe half a report.
    from .storage import atomic_text
    atomic_text(Path(root) / 'results.csv', stream.getvalue())
