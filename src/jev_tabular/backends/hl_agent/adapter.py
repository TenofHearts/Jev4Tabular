import shutil

from ..tree_agent.adapter import TreeAgentSystemModel
from .orchestrator import RUNTIME, run_tournament


class HLAgentSystemModel(TreeAgentSystemModel):
    runtime_module = RUNTIME

    def __init__(self, *, classifier_options, **kwargs):
        super().__init__(classifier_options=classifier_options, **kwargs)
        self.resume = classifier_options["resume"]
        self.signature = classifier_options["signature"]
        self.legacy_concurrency = classifier_options.get("legacy_concurrency")

    def train(self, data, meta, deadline):
        source, self.tournament = run_tournament(self, data, meta)
        dest = self.job / "submission"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(source, dest)

    def predict_result(self, X):
        result = super().predict_result(X)
        result.statistics["tournament"] = self.tournament
        return result
