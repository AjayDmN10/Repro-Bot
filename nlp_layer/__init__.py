"""
nlp_layer package
Zero-ML Classical Preprocessing, Schema Extraction, Completeness Gate, and Hybrid Retrieval.
"""

from .preprocessor import preprocess_issue, PreprocessedIssue
from .schema_extractor import extract_issue_schema, IssueSchema
from .completeness import check_completeness, CompletenessResult
from .hybrid_retriever import HybridDuplicateRetriever, DuplicateMatch

__all__ = [
    "preprocess_issue",
    "PreprocessedIssue",
    "extract_issue_schema",
    "IssueSchema",
    "check_completeness",
    "CompletenessResult",
    "HybridDuplicateRetriever",
    "DuplicateMatch",
]
