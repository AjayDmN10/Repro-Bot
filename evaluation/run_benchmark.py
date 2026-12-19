"""
evaluation/run_benchmark.py
Zero-ML Benchmark Evaluation script for capstone thesis reporting.
Computes:
1. Zero-Shot Classification Macro-F1 across (bug, enhancement, question, spam)
2. Hybrid Duplicate Retrieval Recall@3 & MRR vs. TF-IDF alone
3. NLI Verification Precision
4. Layer 1 Early Exit Efficiency & Cost Savings
"""

import os
import sys
import json
from collections import defaultdict
from typing import Dict, Any, List
import numpy as np

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from sklearn.metrics import classification_report, confusion_matrix

from nlp_layer.preprocessor import preprocess_issue
from nlp_layer.schema_extractor import extract_issue_schema
from nlp_layer.completeness import check_completeness
from nlp_layer.hybrid_retriever import HybridDuplicateRetriever
from agent_layer.graph import ReproBotGraph, ReproBotState


def run_evaluation(benchmark_file: str = "data/eval_benchmark.json"):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bench_path = os.path.join(base_dir, benchmark_file)

    with open(bench_path, "r", encoding="utf-8") as f:
        benchmark_data: List[Dict[str, Any]] = json.load(f)

    print("=" * 70)
    print("🚀 REPROBOT ZERO-ML BENCHMARK EVALUATION")
    print("=" * 70)
    print(f"Total benchmark test samples: {len(benchmark_data)}")

    graph = ReproBotGraph()
    retriever = HybridDuplicateRetriever()

    y_true_cat = []
    y_pred_cat = []

    mrr_lexical = []
    mrr_hybrid = []
    recall3_lexical = []
    recall3_hybrid = []

    nli_true_positive = 0
    nli_false_positive = 0
    layer1_early_exits = 0
    total_repro_attempts = 0

    for item in benchmark_data:
        title = item["title"]
        body = item["body"]
        true_cat = item["ground_truth_category"]
        true_dup_id = item.get("ground_truth_duplicate_of")

        # 1. Classification Evaluation
        prep = preprocess_issue(title, body)
        schema = extract_issue_schema(title, body, prep)
        y_true_cat.append(true_cat)
        y_pred_cat.append(schema.issue_category)

        # 2. Retrieval Evaluation (for duplicate pairs)
        if true_dup_id is not None:
            matches_hybrid, _ = retriever.search(title, body, alpha=0.65)
            matches_lexical, _ = retriever.search(title, body, alpha=0.0)

            # Hybrid Recall@3 & MRR
            hybrid_ids = [m.issue_id for m in matches_hybrid[:3]]
            if true_dup_id in hybrid_ids:
                recall3_hybrid.append(1.0)
                rank = hybrid_ids.index(true_dup_id) + 1
                mrr_hybrid.append(1.0 / rank)
            else:
                recall3_hybrid.append(0.0)
                mrr_hybrid.append(0.0)

            # Lexical Recall@3 & MRR
            lexical_ids = [m.issue_id for m in matches_lexical[:3]]
            if true_dup_id in lexical_ids:
                recall3_lexical.append(1.0)
                rank = lexical_ids.index(true_dup_id) + 1
                mrr_lexical.append(1.0 / rank)
            else:
                recall3_lexical.append(0.0)
                mrr_lexical.append(0.0)

        # 3. Full Pipeline & NLI Precision Evaluation
        state = ReproBotState(issue_title=title, issue_body=body)
        res_state = graph.run(state)

        # Check early exit (0 sandbox runs)
        if res_state.attempt_count == 0:
            layer1_early_exits += 1
        else:
            total_repro_attempts += res_state.attempt_count

        if res_state.final_verdict == "CONFIRMED":
            if item.get("ground_truth_reproducible", False):
                nli_true_positive += 1
            else:
                nli_false_positive += 1

    # --- Print Metrics ---
    categories = sorted(list(set(y_true_cat)))
    report = classification_report(y_true_cat, y_pred_cat, target_names=categories, output_dict=True)

    print("\n--- 1. ZERO-SHOT ISSUE CATEGORIZATION PERFORMANCE ---")
    print(f"{'Category':<15}{'Precision':<12}{'Recall':<12}{'F1-Score':<12}{'Support':<8}")
    print("-" * 55)
    for cat in categories:
        metrics = report.get(cat, {})
        print(f"{cat:<15}{metrics.get('precision', 0.0):<12.3f}{metrics.get('recall', 0.0):<12.3f}{metrics.get('f1-score', 0.0):<12.3f}{metrics.get('support', 0):<8}")
    print("-" * 55)
    macro_f1 = report['macro avg']['f1-score']
    print(f"{'Macro Average':<15}{report['macro avg']['precision']:<12.3f}{report['macro avg']['recall']:<12.3f}{macro_f1:<12.3f}{len(y_true_cat):<8}")

    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_true_cat, y_pred_cat, labels=categories)
    print("True \\ Pred:\t" + "\t".join([c[:4] for c in categories]))
    for idx, row in enumerate(cm):
        print(f"{categories[idx][:10]:<12}\t" + "\t".join(map(str, row)))

    print("\n--- 2. HYBRID RETRIEVAL VS. PURE TF-IDF COMPARISON ---")
    print(f"Number of Duplicate Test Pairs: {len(recall3_hybrid)}")
    rec_hybrid = np.mean(recall3_hybrid) if recall3_hybrid else 0.0
    rec_lex = np.mean(recall3_lexical) if recall3_lexical else 0.0
    mrr_h = np.mean(mrr_hybrid) if mrr_hybrid else 0.0
    mrr_l = np.mean(mrr_lexical) if mrr_lexical else 0.0

    print(f"TF-IDF Alone Recall@3:         {rec_lex:.2%}")
    print(f"Hybrid Retrieval Recall@3:     {rec_hybrid:.2%}  (Gain: +{(rec_hybrid - rec_lex):.2%})")
    print(f"TF-IDF Alone MRR:              {mrr_l:.3f}")
    print(f"Hybrid Retrieval MRR:          {mrr_h:.3f}  (Gain: +{(mrr_h - mrr_l):.3f})")

    print("\n--- 3. NLI VERIFICATION & FALSE POSITIVE PREVENTION ---")
    nli_precision = nli_true_positive / (nli_true_positive + nli_false_positive) if (nli_true_positive + nli_false_positive) > 0 else 1.0
    print(f"NLI Verification True Positives:  {nli_true_positive}")
    print(f"NLI Verification False Positives: {nli_false_positive}")
    print(f"NLI Verification Precision:       {nli_precision:.2%}")

    print("\n--- 4. LAYER 1 EFFICIENCY & LATENCY / COST REDUCTION ---")
    exit_rate = layer1_early_exits / len(benchmark_data)
    print(f"Layer 1 Early Exits (0 Sandbox Runs): {layer1_early_exits}/{len(benchmark_data)} ({exit_rate:.1%})")
    print(f"Average Sandbox Attempts per Bug:      {total_repro_attempts / max(1, (len(benchmark_data) - layer1_early_exits)):.2f}")
    print("=" * 70)


if __name__ == "__main__":
    run_evaluation()
