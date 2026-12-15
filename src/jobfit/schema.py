"""The structured verdict the agent must return, and the label scales."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

STATUS_LABELS = ("open", "closed", "unclear")

# Ordered from best to worst fit. The order matters for "within one level"
# accuracy and for the weighted kappa.
FIT_LABELS = ("Strong", "Good", "Partial", "Stretch")

FIT_DEFINITIONS = {
    "Strong": "All core requirements met, at most minor gaps.",
    "Good": "Fits well, with one or two gaps that can be learned on the job.",
    "Partial": "One main requirement is missing.",
    "Stretch": "Several core requirements are missing.",
}

# JSON schema for the submit_verdict tool. strict=True makes the API
# guarantee that the tool input matches this schema exactly.
VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "posting_status": {
            "type": "string",
            "enum": list(STATUS_LABELS),
            "description": "Is the job still accepting applications?",
        },
        "status_evidence": {
            "type": "string",
            "description": "The concrete signal used for the status call "
            "(apply button present, 'no longer accepting applications', redirect to a search page, ...).",
        },
        "fit": {
            "type": "string",
            "enum": list(FIT_LABELS),
            "description": "How well the candidate profile matches the job's core requirements.",
        },
        "matched_requirements": {"type": "array", "items": {"type": "string"}},
        "missing_requirements": {"type": "array", "items": {"type": "string"}},
        "blocking_gaps": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Missing requirements the candidate could NOT close quickly "
            "(a different domain, years of a specific job, a required language). "
            "Gaps close to existing skills do not go here.",
        },
        "core_requirements_total": {"type": "integer", "description": "Number of must-have requirements listed in the posting."},
        "core_requirements_met": {"type": "number", "description": "How many are met; a partly met one counts 0.5."},
        "worth_applying": {
            "type": "boolean",
            "description": "Should the candidate apply? True unless a blocking gap makes success unlikely "
            "or the job is outside the candidate's stated direction.",
        },
        "summary": {"type": "string", "description": "Two or three plain sentences."},
    },
    "required": [
        "posting_status",
        "status_evidence",
        "fit",
        "matched_requirements",
        "missing_requirements",
        "blocking_gaps",
        "core_requirements_total",
        "core_requirements_met",
        "worth_applying",
        "summary",
    ],
    "additionalProperties": False,
}


@dataclass
class Verdict:
    posting_status: str
    status_evidence: str
    fit: str
    matched_requirements: list[str]
    missing_requirements: list[str]
    summary: str
    # Added with prompt v3. None in results recorded before the field existed.
    worth_applying: bool | None = None
    blocking_gaps: list[str] = field(default_factory=list)
    # Added with prompt v5.
    core_requirements_total: int | None = None
    core_requirements_met: float | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Verdict":
        status = d.get("posting_status")
        fit = d.get("fit")
        if status not in STATUS_LABELS:
            raise ValueError(f"bad posting_status: {status!r}")
        if fit not in FIT_LABELS:
            raise ValueError(f"bad fit: {fit!r}")
        return cls(
            posting_status=status,
            status_evidence=str(d.get("status_evidence", "")),
            fit=fit,
            matched_requirements=list(d.get("matched_requirements", [])),
            missing_requirements=list(d.get("missing_requirements", [])),
            summary=str(d.get("summary", "")),
            worth_applying=d["worth_applying"] if isinstance(d.get("worth_applying"), bool) else None,
            blocking_gaps=list(d.get("blocking_gaps", [])),
            core_requirements_total=d.get("core_requirements_total"),
            core_requirements_met=d.get("core_requirements_met"),
        )


@dataclass
class RunRecord:
    """Everything we keep about one agent run: the verdict plus the trace and cost."""

    verdict: Verdict | None
    error: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    latency_s: float = 0.0
    model: str = ""
    prompt_version: str = ""
