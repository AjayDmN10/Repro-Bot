"""
agent_layer/comment_drafter.py
Generates maintainer responses, clarifying questions for incomplete reports,
duplicate notices, and final structured GitHub triage summaries.
"""

from typing import List, Optional
from nlp_layer.schema_extractor import IssueSchema
from nlp_layer.completeness import CompletenessResult
from nlp_layer.hybrid_retriever import DuplicateMatch
from .repro_runner import ReproExecutionResult
from .nli_verifier import NLIVerificationResult


def draft_clarification_comment(
    schema: IssueSchema,
    completeness: CompletenessResult,
    issue_title: str
) -> str:
    """
    AI Assist Drafter: Generates targeted clarifying questions when a report lacks mandatory slots.
    """
    questions = []
    if "steps_to_reproduce / input trigger" in completeness.missing_slots:
        questions.append(
            "- **Sample Inputs or Reproduction Steps:** Could you provide a concrete snippet or the exact arguments "
            "passed to the function when the issue occurs?"
        )
    if "actual_behavior / error traceback" in completeness.missing_slots:
        questions.append(
            "- **Error Traceback or Observed Output:** Could you share the full stack trace or the exact return value "
            "you received compared to what you expected?"
        )
    if not schema.runtime_or_app_version:
        questions.append(
            "- **Environment Information:** What Python and OS versions are you running?"
        )

    questions_text = "\n".join(questions[:2])

    comment = f"""### 🤖 ReproBot Issue Triage — More Information Needed

Thank you for reporting this issue (`{issue_title}`)! 

To help us investigate and autonomously reproduce the problem, we need a few more details:

{questions_text}

*(Label applied: `needs-info`)*
"""
    return comment.strip()


def draft_duplicate_comment(
    match: DuplicateMatch,
    issue_title: str
) -> str:
    """Drafts polite duplicate notification linking the original issue."""
    comment = f"""### 🤖 ReproBot Issue Triage — Duplicate Detected

This issue appears to be a duplicate of historical **Issue #{match.issue_id}**:
> **[#{match.issue_id}] {match.title}**
> *Status: `{match.status}`*

**Hybrid Match Analysis:**
- **Semantic Similarity:** `{match.semantic_score:.2f}` (High semantic paraphrase alignment)
- **Lexical Similarity:** `{match.lexical_score:.2f}`
- **Fused Hybrid Score:** `{match.hybrid_score:.2f}` (Threshold: $\\ge 0.78$)

Please follow or contribute additional details on Issue #{match.issue_id}.

*(Labels applied: `duplicate`, `invalid`)*
"""
    return comment.strip()


def draft_non_bug_comment(
    schema: IssueSchema
) -> str:
    """Drafts triage response for non-bug items (spam, questions, enhancements)."""
    if schema.issue_category == "spam":
        return """### 🤖 ReproBot Issue Triage — Spam Detected

This issue has been identified as automated promotional noise or spam. It will be closed and locked.

*(Labels applied: `spam`, `closed`)*"""

    if schema.issue_category == "question":
        return """### 🤖 ReproBot Issue Triage — Question / Support

Thank you for your question! For general usage questions and configuration advice, please consult our documentation or GitHub Discussions forum.

*(Labels applied: `question`)*"""

    return """### 🤖 ReproBot Issue Triage — Feature Request

Thank you for the enhancement proposal! Our core maintainers have tagged this for future backlog review.

*(Labels applied: `enhancement`)*"""


def draft_final_triage_summary(
    title: str,
    schema: IssueSchema,
    labels: List[str],
    repro_script: Optional[str],
    exec_result: Optional[ReproExecutionResult],
    nli_result: Optional[NLIVerificationResult],
    top_duplicate_score: float,
    attempts: int
) -> str:
    """
    Drafts the final comprehensive GitHub issue triage and verification summary.
    """
    verdict_badge = "🔴 NOT REPRODUCED"
    if nli_result and nli_result.verdict == "ENTAILS":
        verdict_badge = "🟢 VERIFIED & REPRODUCED"
    elif nli_result and nli_result.verdict == "AGENT_ERROR":
        verdict_badge = "🟡 REPRODUCTION SCRIPT ERROR"

    labels_badges = " ".join([f"`{lbl}`" for lbl in labels])

    log_snippet = ""
    if exec_result:
        raw_output = f"{exec_result.stdout}\n{exec_result.stderr}".strip()
        log_snippet = f"```text\n{raw_output}\n```"

    script_snippet = ""
    if repro_script:
        script_snippet = f"```python\n{repro_script.strip()}\n```"

    explanation = nli_result.explanation if nli_result else "No execution was required."

    return f"""## 🤖 ReproBot Autonomous Triage Summary

| Property | Value |
| :--- | :--- |
| **Triage Verdict** | {verdict_badge} |
| **Issue Category** | `{schema.issue_category}` |
| **Applied Labels** | {labels_badges} |
| **Max Hybrid Duplicate Score** | `{top_duplicate_score:.4f}` (Unique) |
| **Reproduction Attempts** | `{attempts}` iteration(s) |

### 🔍 Extracted NLP Slots
- **OS Environment:** `{schema.os_environment or 'Not specified'}`
- **Runtime Version:** `{schema.runtime_or_app_version or 'Not specified'}`
- **Reported Error Signal:** `{schema.extracted_error_signal or 'None'}`
- **Extracted Symptom:** {schema.actual_behavior or 'None'}

### 🧪 Minimal Autonomous Reproduction Script
{script_snippet if script_snippet else "*No sandbox execution required.*"}

### 🖥️ Sandbox Execution Logs (Subprocess / Docker)
{log_snippet if log_snippet else "*N/A*"}

### ⚖️ NLI Log-to-Symptom Critic Verdict
> **{nli_result.verdict if nli_result else 'SKIPPED'}**: {explanation}
"""
