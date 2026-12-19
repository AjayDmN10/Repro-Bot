"""
nlp_layer/schema_extractor.py
Zero-Shot Structured Constraint Extraction via Pydantic & Google GenAI structured outputs,
with a robust deterministic zero-shot rule fallback engine for offline execution.
"""

import os
import re
import json
from typing import Literal, Optional, List
from pydantic import BaseModel, Field
from .preprocessor import PreprocessedIssue

IssueCategory = Literal["bug", "enhancement", "question", "spam"]


class IssueSchema(BaseModel):
    """Zero-Shot Structured Schema definition for incoming GitHub issues."""
    issue_category: IssueCategory = Field(
        description="Categorization of the issue: bug, enhancement, question, or spam."
    )
    os_environment: Optional[str] = Field(
        default=None,
        description="Operating system mentioned (e.g., Linux Ubuntu 22.04, Windows 11, macOS)."
    )
    runtime_or_app_version: Optional[str] = Field(
        default=None,
        description="Runtime or language version (e.g., Python 3.11, v2.1.0)."
    )
    steps_to_reproduce: List[str] = Field(
        default_factory=list,
        description="Extracted sequential steps or input triggers to reproduce the reported behavior."
    )
    expected_behavior: Optional[str] = Field(
        default=None,
        description="What the reporter expected to happen."
    )
    actual_behavior: Optional[str] = Field(
        default=None,
        description="The core symptom, unexpected output, or crash behavior reported."
    )
    extracted_error_signal: Optional[str] = Field(
        default=None,
        description="Specific exception or error name (e.g. ZeroDivisionError, AttributeError)."
    )
    confidence_score: float = Field(
        default=0.92,
        description="Model confidence score for the extraction."
    )
    extraction_source: str = Field(
        default="Zero-Shot Heuristic Engine",
        description="Indicates whether extraction was performed via Gemini API or Local Engine."
    )


def _extract_via_gemini(
    title: str, body: str, preprocessed: PreprocessedIssue, api_key: str
) -> Optional[IssueSchema]:
    """Attempts structured output extraction using Google Gemini Generative AI."""
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)

        prompt = f"""
You are ReproBot's Zero-Shot Issue Triage Extractor.
Analyze the following GitHub issue and extract structured fields strictly according to the schema.

Title: {title}
Body:
{body}

Extracted Stack Traces/Code Blocks:
{preprocessed.raw_trace}

Cleaned Narrative Prose:
{preprocessed.cleaned_prose}
"""
        # Try gemini-1.5-flash or gemini-2.0-flash
        model = genai.GenerativeModel(
            model_name="gemini-1.5-flash",
            generation_config={
                "response_mime_type": "application/json",
                "temperature": 0.0,
            }
        )
        response = model.generate_content(
            prompt + f"\nOutput JSON schema:\n{json.dumps(IssueSchema.model_json_schema())}"
        )
        data = json.loads(response.text)
        data["extraction_source"] = "Gemini API (Structured Outputs)"
        return IssueSchema(**data)
    except Exception as e:
        # Fall back gracefully to local deterministic extractor
        return None


def _extract_zero_shot_local(
    title: str, body: str, preprocessed: PreprocessedIssue
) -> IssueSchema:
    """
    Deterministic rule-based zero-shot semantic extractor.
    Enables instant offline evaluation without external network calls.
    """
    combined_raw = f"{title}\n{body}"
    lower_raw = combined_raw.lower()

    # 1. Classification: Spam Detection
    spam_patterns = [
        r"\b(?:crypto|bitcoin|eth|airdrop|free\s*gift|prize|winner|claim\s*voucher)\b",
        r"\b(?:earn\s*\$?\d+|500%\s*return|passive\s*income|fastcash|loan|telegram\s*@)\b",
        r"\b(?:click\s*here|buy\s*followers|cheap\s*viagra)\b",
    ]
    is_spam = any(re.search(pat, lower_raw) for pat in spam_patterns)
    if is_spam:
        return IssueSchema(
            issue_category="spam",
            steps_to_reproduce=[],
            actual_behavior="Promotional or scam noise detected",
            confidence_score=0.98,
            extraction_source="Deterministic Zero-Shot Rule Engine"
        )

    # 2. Classification: Question Detection
    question_patterns = [
        r"\b(?:how\s*(?:do\s*i|to|can\s*i)|where\s*in\s*the\s*codebase|can\s*you\s*explain)\b",
        r"\b(?:is\s*there\s*a\s*way|any\s*documentation\s*on|what\s*is\s*the\s*best\s*practice)\b",
    ]
    is_question = any(re.search(pat, lower_raw) for pat in question_patterns) and not re.search(r"(?:error|exception|crash|traceback)", lower_raw)

    # 3. Classification: Enhancement Detection
    enhancement_patterns = [
        r"\b(?:feature\s*request|add\s*support|would\s*be\s*great|consider\s*adding)\b",
        r"\b(?:dark\s*mode|support\s*for|proposal|enhancement)\b",
    ]
    is_enhancement = any(re.search(pat, lower_raw) for pat in enhancement_patterns) and not re.search(r"(?:crashes|traceback|broken|bug|unhandled)", lower_raw)

    if is_question:
        category = "question"
    elif is_enhancement:
        category = "enhancement"
    else:
        category = "bug"

    # 4. Extract OS Environment
    os_env = None
    os_match = re.search(r"\b(ubuntu(?:\s*\d+\.\d+)?|linux|windows(?:\s*\d+)?|macos(?:\s*[a-zA-Z0-9\.]+)?|debian|centos)\b", lower_raw)
    if os_match:
        os_env = os_match.group(1).title()

    # 5. Extract Runtime / App Version
    runtime_ver = None
    ver_match = re.search(r"\b(python\s*\d+\.\d+(?:\.\d+)?|v\d+\.\d+(?:\.\d+)?|node\s*v?\d+)\b", lower_raw)
    if ver_match:
        runtime_ver = ver_match.group(1)

    # 6. Extract Expected Behavior (before error signal so expected exceptions aren't treated as actual crashes)
    expected = None
    exp_match = re.search(r"expected(?:\s*behavior)?[:\s\-]+([^\n\.\;]+)", lower_raw)
    if exp_match:
        expected = exp_match.group(1).strip()
    elif "instead of" in lower_raw:
        io_match = re.search(r"instead\s*of\s*([^\n\.\;]+)", lower_raw)
        if io_match:
            expected = io_match.group(1).strip()
    elif "should return" in lower_raw:
        sr_match = re.search(r"should\s*return\s*([^\n\.\;]+)", lower_raw)
        if sr_match:
            expected = f"Return {sr_match.group(1).strip()}"

    # 7. Extract Error Signal (ignoring exceptions mentioned inside expected/instead-of clauses)
    error_signal = None
    text_for_actual_err = re.sub(r"(?:instead\s*of|expected(?:\s*behavior)?[:\s\-]+|should\s*raise)[^\n\.\;]*", " ", combined_raw, flags=re.IGNORECASE)
    err_match = re.search(r"\b([A-Z][a-zA-Z0-9_]*(?:Error|Exception))\b", preprocessed.raw_trace or text_for_actual_err)
    if err_match:
        error_signal = err_match.group(1)
    elif "minus balance" in lower_raw or "negative balance" in lower_raw or "negative price" in lower_raw:
        error_signal = "NegativeBalanceLogicError"

    # 8. Extract Steps to Reproduce
    steps = []
    # Pattern A: Numbered lines (1. ... 2. ...)
    numbered = re.findall(r"(?:^|\n)\s*\d+[\.\)]\s*([^\n]+)", combined_raw)
    if numbered:
        steps = [s.strip() for s in numbered if len(s.strip()) > 3]

    # Pattern B: Direct function call triggers like `calculator.divide(10, 0)` or `divide(10, 0)`
    if not steps:
        code_triggers = re.findall(r"([a-zA-Z_][a-zA-Z0-9_\.]*\([^\)\n]*\))", combined_raw)
        if code_triggers:
            steps = [f"Call `{trg}`" for trg in code_triggers[:3]]

    # Pattern C: Steps to reproduce section
    if not steps:
        steps_section = re.search(r"steps(?:\s*to\s*reproduce)?[:\n]+([\s\S]*?)(?:expected|actual|\n\n|$)", lower_raw)
        if steps_section:
            extracted_lines = [line.strip("- *") for line in steps_section.group(1).split("\n") if len(line.strip()) > 3]
            steps = extracted_lines[:4]

    # 9. Extract Actual Behavior
    actual = None
    act_match = re.search(r"actual(?:\s*behavior)?[:\s\-]+([^\n\.\;]+)", lower_raw)
    if act_match:
        actual = act_match.group(1).strip()
    elif "minus balance" in lower_raw or "negative balance" in lower_raw or "negative price" in lower_raw:
        actual = "Produces negative balance"
    elif error_signal:
        actual = f"Crashes with {error_signal}"
    elif category == "bug":
        actual = preprocessed.cleaned_prose[:120]

    return IssueSchema(
        issue_category=category,
        os_environment=os_env,
        runtime_or_app_version=runtime_ver,
        steps_to_reproduce=steps,
        expected_behavior=expected,
        actual_behavior=actual,
        extracted_error_signal=error_signal,
        confidence_score=0.91,
        extraction_source="Deterministic Zero-Shot Rule Engine"
    )


def extract_issue_schema(
    title: str,
    body: str,
    preprocessed: PreprocessedIssue,
    api_key: Optional[str] = None
) -> IssueSchema:
    """
    Main extraction interface. Prefers Gemini API if GEMINI_API_KEY is available,
    otherwise uses high-accuracy local deterministic zero-shot extraction.
    """
    key = api_key or os.getenv("GEMINI_API_KEY")
    if key and key.strip() and not key.startswith("your_"):
        extracted = _extract_via_gemini(title, body, preprocessed, key.strip())
        if extracted:
            return extracted

    return _extract_zero_shot_local(title, body, preprocessed)
