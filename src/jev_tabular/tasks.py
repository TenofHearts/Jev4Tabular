"""Discover the official classification grid; no handwritten dataset roster."""
from dataclasses import dataclass

TABARENA_REVISION = "f5f2c7ad99f2b61ace44a839aef7bf5b7dd35bc4"


@dataclass
class Job:
    dataset: str
    task_id: str
    split: str
    fold: int
    repeat: int
    test_rows: int
    problem_type: str
    metric: str
    metadata: object

    def public(self):
        return {k: v for k, v in vars(self).items() if k != "metadata"}


def discover(selection, collection=None):
    if collection is None:
        from tabarena.benchmark.task.metadata import TaskMetadataCollection
        collection = TaskMetadataCollection.from_preset("TabArena-v0.1")
    jobs = []
    available = set()
    for task in collection:
        if task.problem_type not in {"binary", "multiclass"}:
            continue
        name = task.tabarena_task_name
        available.add(name)
        if selection.datasets and name not in selection.datasets:
            continue
        for split in task.splits_metadata.values():
            if selection.splits and split.split_index not in selection.splits:
                continue
            jobs.append(Job(name, task.task_id_str, split.split_index, split.fold, split.repeat,
                            split.num_instances_test, task.problem_type, task.eval_metric, task))
    unknown = set(selection.datasets) - available
    if unknown:
        raise ValueError(f"Unknown classification datasets: {sorted(unknown)}")
    jobs.sort(key=lambda j: (j.test_rows, j.dataset, j.repeat, j.fold))
    if selection.max_datasets:
        names = list(dict.fromkeys(j.dataset for j in jobs))[:selection.max_datasets]
        jobs = [j for j in jobs if j.dataset in names]
    if not jobs:
        raise ValueError("Selection contains no classification jobs")
    # Collection ingest can be split-unrolled or multi-split; never schedule duplicates.
    unique = {(j.dataset, j.split): j for j in jobs}
    return list(unique.values())


def load_task(job):
    from tabarena.benchmark.task.spec import task_spec_from_task_id_str
    return task_spec_from_task_id_str(job.task_id).with_task_metadata(job.metadata).load()
