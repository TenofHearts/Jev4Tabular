from ..agent_loop import remaining, run_episode
from .prompts import messages
from .tools import dispatch, schemas


def run_agent(backend, box, meta, trace, deadline, progress):
    cfg = box.config

    def finish(output, left):
        data = box.export(min(cfg.tool_timeout_seconds, left))
        remaining(deadline)
        return data

    return run_episode(
        backend,
        box,
        trace,
        deadline,
        progress,
        messages(meta, cfg),
        schemas(cfg.allow_python_tool),
        dispatch,
        "submit_model",
        finish,
    )
