"""Readable run paths and validated reuse of completed jobs, including legacy runs."""
import csv
import io
import json
from pathlib import Path
from urllib.parse import quote

from .backends import processing_signature
from .storage import canonical
from .tasks import TABARENA_REVISION


class RunError(ValueError):
    """A safe, actionable local run-management error."""


def job_directory(root, job):
    return Path(root) / 'jobs' / quote(job.dataset, safe='-_') / job.split


def resume_directories(paths):
    pending = [Path(p) for p in paths]
    seen = set()
    result = []
    while pending:
        root = pending.pop(0)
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


def completed_results(paths):
    results = {}
    for directory in resume_directories(paths):
        root = Path(directory)
        if not root.is_dir():
            raise RunError(f'Resume directory does not exist: {root}')
        for marker in sorted(root.rglob('result.json')):
            result = json.loads(marker.read_text())
            if result.get('status') != 'complete':
                continue
            if not all((marker.parent / name).is_file() for name in ('predictions.json', 'requests.json')):
                raise RunError(f'Completed job has missing artifacts: {marker.parent}')
            metadata_path = next((parent / 'metadata.json' for parent in marker.parents
                                  if (parent / 'metadata.json').is_file()), None)
            if metadata_path is None:
                raise RunError(f'Completed job has no run metadata: {marker}')
            metadata = json.loads(metadata_path.read_text())
            job = result['job']
            key = (str(job['task_id']), job['dataset'], job['split'])
            results[key] = (marker, result, metadata)
    return results


def prepare_resume(config, jobs, paths):
    """Match by official job identity and validate prediction semantics before reuse."""
    selected = {(str(j.task_id), j.dataset, j.split): j for j in jobs}
    matched = {key: record for key, record in completed_results(paths).items() if key in selected}
    versions = set()
    for key, (marker, result, metadata) in matched.items():
        if selected[key].problem_type == "regression":
            from .regression import REGRESSION_POLICY
            if metadata.get("regression_policy") != REGRESSION_POLICY:
                raise RunError(f"Resume regression policy differs: {marker}")
        previous = metadata['configuration']
        if previous.get('model_type', 'jev') != config.model_type:
            raise RunError(f'Resume model type differs: {marker}')
        signature = metadata.get('processing_signature')
        if signature is None and config.model_type == 'llm':
            raise RunError(f'Resume processing signature missing: {marker}')
        if signature is not None and signature != processing_signature(config):
            raise RunError(f'Resume processing signature differs: {marker}')
        model = metadata['model_identity']['model']
        if (previous['api']['endpoint'] != config.api.endpoint
                or metadata.get('tabarena_revision') != TABARENA_REVISION
                or metadata.get('protocol') != 'zero-shot-v1'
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
    if versions:
        config.api.model = versions.pop()
    return matched


def write_results(root, completed):
    """A single table for all completed jobs, including reused results."""
    stream = io.StringIO()
    fields = ['dataset', 'split', 'problem_type', 'metric', 'score', 'error',
              'accuracy', 'prediction_requests', 'cache_hits', 'total_seconds', 'result_path']
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for path, result in completed:
        job = result['job']
        writer.writerow({**{k: job[k] for k in ('dataset', 'split', 'problem_type')},
                         **result['metrics'],
                         **{k: result.get(k, '') for k in ('prediction_requests', 'cache_hits', 'total_seconds')},
                         'result_path': str(path)})
    # Replace atomically so readers never observe half a report.
    from .storage import atomic_text
    atomic_text(Path(root) / 'results.csv', stream.getvalue())
