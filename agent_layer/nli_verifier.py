"""
agent_layer/nli_verifier.py
Natural Language Inference (NLI) Log-to-Symptom Critic.
Prevents false positives by verifying whether the captured sandbox stderr/stdout
semantically ENTAILS the user's reported symptom, or whether the failure was an
AGENT_ERROR (syntax/import/script bug) requiring self-correction, or NEUTRAL (not reproduced).
"""

import re
from typing import Literal, Optional
from pydantic import BaseModel, Field
from nlp_layer.schema_extractor import IssueSchema
from .repro_runner import ReproExecutionResult

NLIVerdict = Literal["ENTAILS", "AGENT_ERROR", "NEUTRAL"]


class NLIVerificationResult(BaseModel):
    verdict: NLIVerdict = Field(
        description="Verification verdict: ENTAILS (reproduced), AGENT_ERROR (script issue), NEUTRAL (unreproduced)."
    )
    confidence: float = Field(description="Confidence score [0.0 - 1.0].")
    explanation: str = Field(description="Detailed natural language explanation of the NLI critic's verdict.")
    matched_signal: Optional[str] = Field(default=None, description="Signal or exception matched between log and issue.")
    agent_error_detail: Optional[str] = Field(default=None, description="Details of script syntax/import error if any.")


def verify_reproduction_log(
    schema: IssueSchema,
    exec_result: ReproExecutionResult,
    script_content: str
) -> NLIVerificationResult:
    """
    Evaluates sandbox execution output against the reported symptom using NLI principles:
    1. AGENT_ERROR: Script itself had a syntax error, ModuleNotFoundError, IndentationError,
       or unhandled setup failure before running the target function.
    2. ENTAILS: The captured error/assertion matches the reporter's actual behavior or error signal.
    3. NEUTRAL: Script exited with 0 (clean) or did not trigger the reported exception/failure.
    """
    stderr = exec_result.stderr or ""
    stdout = exec_result.stdout or ""
    combined_log = f"{stdout}\n{stderr}".strip()

    # Rule 1: Check for Agent/Script Syntax or Environment Errors (AGENT_ERROR)
    agent_error_patterns = [
        (r"SyntaxError:\s*([^\n]+)", "Syntax error in synthesized reproduction script."),
        (r"IndentationError:\s*([^\n]+)", "Indentation error in synthesized script."),
        (r"ModuleNotFoundError:\s*No module named\s*([^\n]+)", "Import error: referenced module not found."),
        (r"NameError:\s*name\s*([^\n]+)\s*is not defined", "NameError: undefined variable in script."),
    ]
    for pattern, desc in agent_error_patterns:
        match = re.search(pattern, stderr)
        if match:
            detail = match.group(0)
            return NLIVerificationResult(
                verdict="AGENT_ERROR",
                confidence=0.96,
                explanation=f"{desc} ({detail}). Needs self-correction.",
                agent_error_detail=detail
            )

    reported_signal = (schema.extracted_error_signal or "").strip()
    reported_actual = (schema.actual_behavior or "").strip().lower()

    # Rule 2: Check if reported error signal appears in stderr (ENTAILS)
    if reported_signal and reported_signal in stderr:
        return NLIVerificationResult(
            verdict="ENTAILS",
            confidence=0.97,
            explanation=f"Sandbox stderr directly reproduced the reported exception '{reported_signal}'.",
            matched_signal=reported_signal
        )

    # Check for general exception matches
    log_errors = re.findall(r"\b([A-Z][a-zA-Z0-9_]*(?:Error|Exception))\b", stderr)
    if log_errors:
        captured_error = log_errors[-1]
        # Compare captured error with reported symptom
        if captured_error.lower() in reported_actual:
            return NLIVerificationResult(
                verdict="ENTAILS",
                confidence=0.94,
                explanation=f"Captured exception '{captured_error}' matches the symptom described in the issue.",
                matched_signal=captured_error
            )
        elif "assertionerror" in captured_error.lower() and (
            schema.expected_behavior
            or any(kw in reported_actual for kw in ["wrong", "expected", "false", "true", "return", "negative", "incorrect", "instead"])
        ):
            return NLIVerificationResult(
                verdict="ENTAILS",
                confidence=0.93,
                explanation=f"Reproduction assertion failed as expected: {stderr.splitlines()[-1]}",
                matched_signal="AssertionError"
            )
        else:
            # Different error than reported -> possible agent script misuse or unrelated crash
            return NLIVerificationResult(
                verdict="AGENT_ERROR",
                confidence=0.85,
                explanation=f"Script produced unexpected exception '{captured_error}', but issue reported '{reported_signal or reported_actual}'.",
                agent_error_detail=captured_error
            )

    # Rule 3: Check Logic Bugs (Negative prices, incorrect returns)
    if "negative" in reported_actual or "minus balance" in reported_actual:
        if any(neg in combined_log for neg in ["-", "negative", "minus balance"]):
            return NLIVerificationResult(
                verdict="ENTAILS",
                confidence=0.92,
                explanation="Observed negative balance / price in reproduction output, matching the reported logic bug.",
                matched_signal="NegativeBalance"
            )

    # Rule 4: Script exited cleanly (exit_code == 0)
    if exec_result.exit_code == 0:
        # Check if the user claimed it would crash
        if reported_signal or any(cw in reported_actual for cw in ["crash", "error", "exception"]):
            return NLIVerificationResult(
                verdict="NEUTRAL",
                confidence=0.95,
                explanation=f"Code executed cleanly (exit code 0). The reported exception '{reported_signal or 'crash'}' did not manifest.",
                matched_signal=None
            )
        else:
            return NLIVerificationResult(
                verdict="NEUTRAL",
                confidence=0.88,
                explanation="Code executed without reproducing observable defects or assertion failures.",
                matched_signal=None
            )

    # Default fallback
    return NLIVerificationResult(
        verdict="NEUTRAL",
        confidence=0.75,
        explanation="Execution finished without clear semantic entailment of the reported bug symptom.",
        matched_signal=None
    )
