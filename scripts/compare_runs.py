"""Write a CSV comparing completed runs on the same tasks and test rows."""
import argparse
import csv
import json
import sys
from pathlib import Path

from jev_tabular.runs import completed_results


def compare_runs(paths):
    runs = [completed_results([path]) for path in paths]
    shared = set.intersection(*(set(run) for run in runs))
    rows = []
    for key in sorted(shared):
        records = [run[key] for run in runs]
        indices = [json.loads(marker.with_name('predictions.json').read_text())['index']
                   for marker, _, _ in records]
        revisions = {metadata['tabarena_revision'] for _, _, metadata in records}
        if len(revisions) > 1 or any(index != indices[0] for index in indices[1:]):
            continue
        task_id, dataset, split = key
        for path, (marker, result, metadata) in zip(paths, records):
            rows.append({'task_id': task_id, 'dataset': dataset, 'split': split,
                         'problem_type': result['job']['problem_type'], 'evaluated_rows': len(indices[0]),
                         'run': str(path), 'model': metadata['model_identity']['model'],
                         'protocol': metadata['protocol'], **result['metrics'],
                         **result.get('tokens', {}), 'result_path': str(marker)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    args = parser.parse_args()
    if len(args.runs) < 2:
        parser.error('provide at least two run directories')
    rows = compare_runs(args.runs)
    if not rows:
        parser.error('no completed splits share the same TabArena revision and test rows')
    fields = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(sys.stdout, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)


if __name__ == '__main__':
    main()
