from harbor.agents.installed.base import with_prompt_template

from .pi_common import InstalledPi


class PiMLAgent(InstalledPi):
    mode = "ml"
    _session_stop = None

    @staticmethod
    def name():
        return "jev-pi-ml"

    @with_prompt_template
    async def run(self, instruction, environment, context):
        await self.prepare(environment)
        prompt = (
            instruction + "\nFollow the ml-modeling skill. Finish with jev-ml submit or verify."
        )
        # Harbor invokes post-run accounting only for an empty context.
        self._session_stop = await self.session(environment, prompt, "/work", "pi_ml")

    def populate_context_post_run(self, context):
        super().populate_context_post_run(context)
        if self._session_stop:
            context.metadata["session_stop"] = self._session_stop
