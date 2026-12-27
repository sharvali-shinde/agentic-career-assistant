"""Compare query-aware retrieval with metadata reranking off vs on.

Run from the repository root:
    python scripts/compare_metadata_reranking.py

Uses the existing manually labelled retrieval benchmark and does not modify
application code or the saved vector index.
"""
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.evaluation import evaluate, load_retriever


def main() -> None:
    cases_path = ROOT / "evaluation" / "benchmarks" / "retrieval_benchmark_01.csv"
    cases = pd.read_csv(cases_path, dtype=str).fillna("")
    retriever = load_retriever(ROOT, mode="query_aware")

    configured_weight = retriever.metadata_weight
    if configured_weight != 0.0025:
        print(f"Note: project default metadata weight is {configured_weight}, not 0.0025.")

    retriever.metadata_weight = 0.0
    baseline_results, baseline_summary = evaluate(retriever, cases, k=4)

    retriever.metadata_weight = configured_weight
    reranked_results, reranked_summary = evaluate(retriever, cases, k=4)

    comparison = pd.DataFrame([
        {"variant": "metadata_off", **baseline_summary.iloc[0].to_dict()},
        {"variant": f"metadata_on_{configured_weight:g}", **reranked_summary.iloc[0].to_dict()},
    ])
    metrics = ["hit_rate_at_k", "mean_precision_at_k", "mean_recall_at_k", "mrr"]
    delta = {metric: reranked_summary.iloc[0][metric] - baseline_summary.iloc[0][metric]
             for metric in metrics}

    print("\nAggregate comparison (same query-aware retriever and same labelled cases):")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("\nDelta (metadata on - metadata off):")
    for metric, value in delta.items():
        print(f"{metric}: {value:+.3f}")

    per_case = baseline_results[["case_id", "retrieved_chunk_ids", "reciprocal_rank"]].merge(
        reranked_results[["case_id", "retrieved_chunk_ids", "reciprocal_rank"]],
        on="case_id", suffixes=("_metadata_off", "_metadata_on"),
    )
    per_case["ranking_changed"] = (
        per_case["retrieved_chunk_ids_metadata_off"] !=
        per_case["retrieved_chunk_ids_metadata_on"]
    )
    print("\nPer-question ranking changes:")
    print(per_case.to_string(index=False))

    output_dir = ROOT / "evaluation" / "retrieval" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output_dir / "metadata_reranking_comparison_summary.csv", index=False)
    per_case.to_csv(output_dir / "metadata_reranking_comparison_cases.csv", index=False)
    print(f"\nSaved comparison files under: {output_dir}")


if __name__ == "__main__":
    main()
