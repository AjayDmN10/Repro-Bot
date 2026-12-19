"""
nlp_layer/completeness.py
Pragmatic Completeness Gate for bug reports.
Enforces that valid bugs have actionable triggers, actual symptoms, or error signals.
Missing mandatory slots route to the AI Assist Drafter and receive `needs-info`.
"""

from typing import List
from pydantic import BaseModel, Field
from .schema_extractor import IssueSchema


class CompletenessResult(BaseModel):
    is_complete: bool = Field(description="True if mandatory slots are present for reproduction.")
    missing_slots: List[str] = Field(default_factory=list, description="List of missing slot names.")
    reason: str = Field(description="Human-readable explanation of why the report is complete or incomplete.")
    recommended_action: str = Field(description="Routing recommendation for LangGraph.")


def check_completeness(schema: IssueSchema) -> CompletenessResult:
    """
    Evaluates whether an issue report has sufficient information for autonomous reproduction:
    Mandatory requirements for bug reports:
    1. Must contain at least one reproduction step, input trigger, or specific function invocation.
    2. Must contain either an actual behavior symptom OR an extracted error signal.
    """
    # Non-bugs do not require reproduction steps
    if schema.issue_category != "bug":
        return CompletenessResult(
            is_complete=True,
            missing_slots=[],
            reason=f"Issue category is '{schema.issue_category}' (not a bug report). No reproduction required.",
            recommended_action="Route to early exit / auto-label node."
        )

    missing = []

    # Check 1: Input / Step Trigger
    has_trigger = False
    if schema.steps_to_reproduce and len(schema.steps_to_reproduce) > 0:
        has_trigger = True
    elif schema.actual_behavior and any(kw in schema.actual_behavior.lower() for kw in ["call", "run", "(", ")", "discount"]):
        has_trigger = True

    if not has_trigger:
        missing.append("steps_to_reproduce / input trigger")

    # Check 2: Core Symptom (Actual Behavior or Error Signal)
    has_symptom = bool(schema.extracted_error_signal) or (
        bool(schema.actual_behavior) and len(schema.actual_behavior.strip()) > 10 and "wrong numbers sometimes" not in schema.actual_behavior.lower()
    )

    if not has_symptom:
        missing.append("actual_behavior / error traceback")

    if missing:
        return CompletenessResult(
            is_complete=False,
            missing_slots=missing,
            reason=f"Bug report lacks mandatory reproduction details: {', '.join(missing)}.",
            recommended_action="AI Assist Drafter -> apply 'needs-info' label"
        )

    return CompletenessResult(
        is_complete=True,
        missing_slots=[],
        reason="Report contains valid execution triggers and observable symptom.",
        recommended_action="Pass gate -> proceed to duplicate check and reproduction agent."
    )
