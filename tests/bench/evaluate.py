"""SWE-bench's own evaluation (`swebench.harness.run_evaluation`), with every container it makes capped: this host is
shared, and the harness has no option for it (D38).

    evalvenv/bin/python evaluate.py (swebench 4.1.0: the harness that names a task's image by its instance id)
    evalvenv/bin/python evaluate.py <dataset path> <preds.json> <run id> <workers>
"""
import sys

from docker.models.containers import ContainerCollection

_create = ContainerCollection.create


def capped(self, *args, **kwargs):
    kwargs.setdefault("mem_limit", "8g")
    kwargs.setdefault("memswap_limit", "8g")
    kwargs.setdefault("nano_cpus", 4_000_000_000)
    return _create(self, *args, **kwargs)


ContainerCollection.create = capped

from swebench.harness.run_evaluation import main  # noqa: E402

dataset, preds, run_id, workers = sys.argv[1:5]
main(dataset_name=dataset, split="test", instance_ids=None, predictions_path=preds, max_workers=int(workers),
     force_rebuild=False, cache_level="env", clean=False, open_file_limit=4096, run_id=run_id, timeout=1800,
     namespace="swebench", rewrite_reports=False, modal=False, report_dir=".")
