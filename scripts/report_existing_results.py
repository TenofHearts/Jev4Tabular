"""Offline analysis of completed jobs; never calls Jev or changes run artifacts."""
from pathlib import Path
import argparse
import json
import os
import pickle
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def reliability(correct, confidence, bins=10):
    ids = np.minimum((confidence * bins).astype(int), bins - 1)
    rows = []
    for i in range(bins):
        mask = ids == i
        if mask.any():
            rows.append(dict(lower=i / bins, upper=(i + 1) / bins,
                             n=int(mask.sum()), confidence=float(confidence[mask].mean()),
                             accuracy=float(correct[mask].mean())))
    ece = sum(r['n'] * abs(r['accuracy'] - r['confidence']) for r in rows) / len(correct)
    return ece, rows


def confidence_metrics(correct, confidence, prefix, probability=True):
    mask = np.isfinite(confidence)
    correct, confidence = correct[mask], confidence[mask]
    if not len(correct):
        return {prefix + 'n': 0}
    result = dict(n=len(correct), accuracy=float(correct.mean()),
                  mean=float(confidence.mean()), gap=float(confidence.mean() - correct.mean()),
                  correct_mean=float(confidence[correct].mean()) if correct.any() else np.nan,
                  wrong_mean=float(confidence[~correct].mean()) if (~correct).any() else np.nan,
                  auroc=float(roc_auc_score(correct, confidence)) if len(set(correct)) > 1 else np.nan,
                  brier=float(np.mean((confidence - correct) ** 2)))
    if probability:
        for bins in (5, 10, 20):
            result[f'ece{bins}'] = reliability(correct, confidence, bins)[0]
    else:
        del result['gap'], result['brier']
    return {prefix + k: v for k, v in result.items()}


def summarize(frame):
    correct = frame.correct.to_numpy(bool)
    result = {'n': len(frame), 'accuracy': float(correct.mean())}
    result.update(confidence_metrics(correct, frame.pmax.to_numpy(), 'prob_'))
    result.update(confidence_metrics(frame.api_correct.to_numpy(bool), frame.confidence.to_numpy(), 'api_', False))
    result.update(confidence_metrics(correct, frame.confidence.to_numpy(), 'api_eval_', False))
    result['choice_mismatches'] = int(frame.mismatch.sum())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('outputs/full'))
    parser.add_argument('--openml-cache', type=Path,
                        default=Path.home() / '.cache/openml/org/openml/www')
    parser.add_argument('--out', type=Path, default=Path('reports/existing-results-2026-10-30'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.run / 'metadata.json').read_text())
    planned = pd.DataFrame(metadata['jobs']).groupby('dataset').size()
    markers = sorted((args.run / 'jobs').glob('*/*/result.json'))
    truths, splits, records, row_frames = {}, {}, [], []
    for marker in markers:
        result = json.loads(marker.read_text())
        if result.get('status') != 'complete':
            continue
        job = result['job']
        if job['problem_type'] == 'regression':
            continue  # Confidence analysis is classification-only.
        pred = json.loads(marker.with_name('predictions.json').read_text())
        assert pred['status'] == 'complete', marker
        tid = str(job['task_id'])
        if tid not in truths:
            root = ET.parse(args.openml_cache / 'tasks' / tid / 'task.xml').getroot()
            ns = {'o': 'http://openml.org/openml'}
            did = root.find('.//o:data_set_id', ns).text
            target = root.find('.//o:target_feature', ns).text
            truths[tid] = pd.read_parquet(args.openml_cache / 'datasets' / did /
                                          f'dataset_{did}.pq')[target]
            with (args.openml_cache / 'tasks' / tid / 'datasplits.pkl.py3').open('rb') as f:
                splits[tid] = pickle.load(f)['repetitions']
        expected = splits[tid][job['repeat']][job['fold']][0].test
        assert np.array_equal(expected, pred['index']), f'Wrong test row order: {marker}'
        y = truths[tid].iloc[pred['index']].to_numpy()
        classes = pred['classes']
        encoded = np.array([classes.index(v) for v in y])
        probs = np.array(pred['probabilities'], float)
        assert probs.shape == (len(y), len(classes))
        assert np.isfinite(probs).all() and (probs >= 0).all() and (probs <= 1).all()
        assert np.allclose(probs.sum(axis=1), 1)
        choices = np.argmax(probs, axis=1)
        assert all(classes[i] == v for i, v in zip(choices, pred['predictions']))
        correct = choices == encoded
        api_labels = [pred['option_to_label'][v] for v in pred['api_choice']]
        frame = pd.DataFrame(dict(dataset=job['dataset'], split=job['split'],
                                  repeat=job['repeat'], index=pred['index'],
                                  correct=correct, pmax=probs.max(axis=1),
                                  confidence=np.array(pred['confidence'], float),
                                  api_correct=np.array(api_labels) == y,
                                  mismatch=np.array(api_labels) != np.array(pred['predictions'])))
        raw_metric = (roc_auc_score(encoded, probs[:, 1]) if len(classes) == 2 else
                      -np.log(np.clip(probs[np.arange(len(y)), encoded],
                                      np.finfo(float).eps, 1)).mean())
        # AutoGluon uses negative log-loss as its higher-is-better score.
        stored = result['metrics']['score']
        assert np.isclose(raw_metric, stored if len(classes) == 2 else -stored,
                          atol=2e-5), (marker, raw_metric, stored)
        rec = dict(dataset=job['dataset'], split=job['split'], repeat=job['repeat'],
                   problem_type=job['problem_type'], metric=job['metric'],
                   value=raw_metric, majority_accuracy=float(pd.Series(y).value_counts().max()/len(y)),
                   class_brier=float(np.mean(np.sum((probs - np.eye(len(classes))[encoded])**2, axis=1))),
                   **summarize(frame))
        records.append(rec)
        row_frames.append(frame)
    per_split = pd.DataFrame(records)
    per_split.to_csv(args.out / 'split_metrics.csv', index=False)
    rows = pd.concat(row_frames, ignore_index=True)
    datasets = []
    for name, frame in rows.groupby('dataset', sort=True):
        scores = per_split[per_split.dataset == name]
        datasets.append(dict(dataset=name, completed=len(scores), planned=int(planned[name]),
                             metric=scores.metric.iloc[0], value_mean=scores.value.mean(),
                             value_std=scores.value.std(ddof=1), majority_accuracy=scores.majority_accuracy.mean(),
                             class_brier=scores.class_brier.mean(), **summarize(frame)))
    datasets = pd.DataFrame(datasets)
    datasets.to_csv(args.out / 'dataset_metrics.csv', index=False)
    overall = summarize(rows)
    repeat0 = summarize(rows[rows.repeat == 0])
    overall['unique_dataset_rows'] = len(rows[['dataset', 'index']].drop_duplicates())
    overall['datasets'] = len(datasets)
    overall['completed_splits'] = len(per_split)
    overall['planned_splits'] = len(metadata['jobs'])
    overall['fully_completed_datasets'] = int((datasets.completed == datasets.planned).sum())
    overall['macro'] = datasets[[c for c in datasets if c.startswith(('prob_', 'api_')) or c == 'accuracy']].mean().to_dict()
    overall['binary_mean_auc'] = float(datasets.loc[datasets.metric == 'roc_auc', 'value_mean'].mean())
    overall['multiclass_mean_log_loss'] = float(datasets.loc[datasets.metric == 'log_loss', 'value_mean'].mean())
    overall['repeat0'] = repeat0
    overall['confidence_missing'] = int(rows.confidence.isna().sum())
    for col, correctness, prefix in [('pmax', 'correct', 'prob'), ('confidence', 'api_correct', 'api')]:
        valid = rows[rows[col].notna()]
        _, bins = reliability(valid[correctness].to_numpy(bool), valid[col].to_numpy())
        pd.DataFrame(bins).to_csv(args.out / f'{prefix}_reliability.csv', index=False)
    (args.out / 'summary.json').write_text(json.dumps(overall, indent=2) + '\n')
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/jev-report-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    for col, correctness, label in [('pmax', 'correct', 'Maximum class probability'),
                                     ('confidence', 'api_correct', 'API confidence')]:
        valid = rows[rows[col].notna()]
        _, bins = reliability(valid[correctness].to_numpy(bool), valid[col].to_numpy())
        if col == 'pmax':
            axes[0].plot([b['confidence'] for b in bins], [b['accuracy'] for b in bins], 'o-', label=label)
        for correct, style in [(True, '-'), (False, '--')]:
            v = valid.loc[valid[correctness] == correct, col]
            hist, edges = np.histogram(v, bins=np.linspace(0, 1, 21))
            axes[1].plot((edges[:-1] + edges[1:])/2, hist / len(v), style,
                         label=f'{label}: {"correct" if correct else "wrong"}')
    axes[0].plot([0, 1], [0, 1], 'k:', label='Perfect probability calibration')
    axes[0].set(xlabel='Mean stated confidence / probability', ylabel='Observed accuracy',
                title='Reliability (10 equal-width bins)', xlim=(0, 1), ylim=(0, 1))
    axes[1].set(xlabel='Confidence / probability', ylabel='Fraction within correctness group',
                title='Confidence on correct and wrong rows')
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.suptitle('Jev 1.14.0 — completed splits only (repeated row appearances)')
    fig.tight_layout()
    fig.savefig(args.out / 'calibration.png', dpi=180)
    print(json.dumps(overall, indent=2))


if __name__ == '__main__':
    main()
