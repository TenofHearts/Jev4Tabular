from ..agent_loop import run_episode
from .prompts import messages
from .tools import dispatch, schemas


def run_agent(backend, box, meta, trace, deadline, progress=None):
    cfg = box.config
    return run_episode(
        backend,
        box,
        trace,
        deadline,
        progress,
        messages(meta, cfg),
        schemas(cfg.allow_python_tool),
        dispatch,
        "submit_rules",
        lambda output, left: output,
    )
