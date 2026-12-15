"""jobfit: a job-posting agent and its evaluation."""

from .agent import DEFAULT_MODEL, JobFitAgent, list_prompts, load_prompt
from .schema import FIT_LABELS, STATUS_LABELS, RunRecord, Verdict

__all__ = [
    "DEFAULT_MODEL",
    "FIT_LABELS",
    "STATUS_LABELS",
    "JobFitAgent",
    "RunRecord",
    "Verdict",
    "list_prompts",
    "load_prompt",
]
