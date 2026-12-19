"""
nlp_layer/preprocessor.py
Discourse segmentation, text cleaning, tokenization, stopword filtering (preserving negations),
and lemmatization.
"""

import re
from dataclasses import dataclass, field
from typing import List, Set

# Domain-relevant negation words that MUST be preserved for bug semantics
NEGATION_WORDS: Set[str] = {
    "not", "never", "no", "without", "none", "neither", "nor", "cannot", "cant", "wont", "dont"
}

# Standard English stopwords (excluding negations)
STANDARD_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but",
    "by", "could", "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
    "more", "most", "my", "myself", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "she", "should", "so", "some",
    "such", "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there",
    "these", "they", "this", "those", "through", "to", "too", "under", "until", "up", "very",
    "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why",
    "with", "would", "you", "your", "yours", "yourself", "yourselves"
} - NEGATION_WORDS


@dataclass
class PreprocessedIssue:
    raw_title: str
    raw_body: str
    raw_trace: str
    cleaned_prose: str
    tokens: List[str]
    filtered_tokens: List[str]
    lemmas: List[str]
    full_lemmatized_text: str


def _segment_discourse(text: str) -> tuple[str, str]:
    """
    Separates error tracebacks and fenced code blocks from narrative prose.
    Returns (cleaned_prose_base, raw_trace).
    """
    traces: List[str] = []

    # 1. Extract fenced code blocks (``` ... ```)
    fenced_blocks = re.findall(r"```(?:[a-zA-Z0-9_\-+]*\n)?(.*?)```", text, flags=re.DOTALL)
    for block in fenced_blocks:
        traces.append(block.strip())
    text_without_fences = re.sub(r"```(?:[a-zA-Z0-9_\-+]*\n)?(.*?)```", " ", text, flags=re.DOTALL)

    # 2. Extract Python tracebacks
    traceback_matches = re.findall(
        r"(Traceback \(most recent call last\):[\s\S]*?(?:Error|Exception):[^\n]+)",
        text_without_fences
    )
    for tb in traceback_matches:
        traces.append(tb.strip())
    text_without_tb = re.sub(
        r"(Traceback \(most recent call last\):[\s\S]*?(?:Error|Exception):[^\n]+)",
        " ",
        text_without_fences
    )

    # 3. Extract standalone Exception lines (e.g. ZeroDivisionError: division by zero)
    standalone_errors = re.findall(r"\b([A-Z][a-zA-Z0-9_]*(?:Error|Exception):[^\n]+)", text_without_tb)
    for err in standalone_errors:
        traces.append(err.strip())

    raw_trace = "\n\n".join(traces).strip()
    return text_without_tb, raw_trace


def _strip_markdown_and_noise(text: str) -> str:
    """Removes URLs, HTML tags, and Markdown formatting syntax."""
    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Remove Markdown headers, blockquotes, bullets, bold/italic markers
    text = re.sub(r"[#*_~`>]", " ", text)
    # Remove markdown link syntax [text](url)
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    # Normalize excessive whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _tokenize(text: str) -> List[str]:
    """Splits narrative text into tokens, preserving code identifiers like `divide` or `ZeroDivisionError`."""
    tokens = re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_\.]*\b", text.lower())
    return tokens


def _lemmatize_word(word: str) -> str:
    """
    Deterministic rule-based lemmatizer fallback.
    Reduces inflected words to base dictionary forms.
    """
    # Special common bug vocabulary maps
    exceptions = {
        "crashing": "crash",
        "crashed": "crash",
        "crashes": "crash",
        "failing": "fail",
        "failed": "fail",
        "fails": "fail",
        "failure": "fail",
        "failures": "fail",
        "throwing": "throw",
        "thrown": "throw",
        "throws": "throw",
        "returning": "return",
        "returned": "return",
        "returns": "return",
        "yielding": "yield",
        "yielded": "yield",
        "yields": "yield",
        "calculating": "calculate",
        "calculated": "calculate",
        "calculates": "calculate",
        "validating": "validate",
        "validated": "validate",
        "validates": "validate",
        "sanitizing": "sanitize",
        "sanitized": "sanitize",
        "sanitizes": "sanitize",
        "dividing": "divide",
        "divided": "divide",
        "divides": "divide",
        "multiplying": "multiply",
        "multiplied": "multiply",
        "multiplies": "multiply",
        "errors": "error",
        "exceptions": "exception",
        "numbers": "number",
        "values": "value",
        "discounts": "discount",
        "coupons": "coupon",
        "balances": "balance",
        "prices": "price",
        "users": "user",
        "usernames": "username",
        "dates": "date",
        "years": "year",
        "months": "month",
        "days": "day",
    }
    if word in exceptions:
        return exceptions[word]

    # General English suffix heuristics
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("sses"):
        return word[:-2]
    if word.endswith("ing") and len(word) > 5:
        # e.g., running -> run, hoping -> hope
        stem = word[:-3]
        if stem.endswith(("bb", "dd", "gg", "mm", "nn", "pp", "rr", "tt")):
            return stem[:-1]
        return stem
    if word.endswith("ed") and len(word) > 4:
        stem = word[:-2]
        if stem.endswith(("bb", "dd", "gg", "mm", "nn", "pp", "rr", "tt")):
            return stem[:-1]
        return stem
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]

    return word


def preprocess_issue(title: str, body: str) -> PreprocessedIssue:
    """
    Executes the 5-step Discourse Segmentation & Classical NLP Preprocessing pipeline:
    1. Discourse Segmentation (prose vs stack traces/code)
    2. Noise & Markdown Stripping
    3. Lowercasing & Tokenization
    4. Stopword Filtering (preserving negations)
    5. Lemmatization
    """
    raw_combined = f"{title}\n{body}"
    prose_text, raw_trace = _segment_discourse(raw_combined)
    cleaned_prose = _strip_markdown_and_noise(prose_text)

    # Tokenize cleaned prose
    tokens = _tokenize(cleaned_prose)

    # Stopword filter (keeping critical negation tokens)
    filtered_tokens = [tok for tok in tokens if tok not in STANDARD_STOPWORDS]

    # Lemmatize
    lemmas = [_lemmatize_word(tok) for tok in filtered_tokens]
    full_lemmatized_text = " ".join(lemmas)

    return PreprocessedIssue(
        raw_title=title,
        raw_body=body,
        raw_trace=raw_trace,
        cleaned_prose=cleaned_prose,
        tokens=tokens,
        filtered_tokens=filtered_tokens,
        lemmas=lemmas,
        full_lemmatized_text=full_lemmatized_text,
    )
