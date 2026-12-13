"""Evaluate query understanding against the frozen 23-query benchmark.

Run from the project root:
    python scripts/evaluate_query_understanding.py --mode all
    python scripts/evaluate_query_understanding.py --mode hybrid

Modes:
- deterministic: run deterministic rules only; unmatched queries receive the
  module's explicit safe fallback so every benchmark case has a prediction.
- llm: bypass deterministic routing and ask the LLM to interpret every query.
- hybrid: use QueryUnderstanding.analyze (deterministic rules + LLM fallback).

The benchmark is read-only. Results are written beneath
 evaluation/query_understanding/results/.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import statistics
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.query_understanding import QueryInterpretation, QueryUnderstanding  # noqa: E402

logger = logging.getLogger("query_understanding_eval")
EVALUATED_FIELDS = (
    "topic_constraints",
    "answer_shape",
    "breadth",
    "needs_multiple_examples",
    "prefer_concrete_projects",
    "user_intent",
)


class UsageTrackingCompletions:
    """Transparent proxy that records usage and request duration per call."""

    def __init__(self, wrapped: Any) -> None:
        self._wrapped = wrapped
        self.last_usage: dict[str, int] = {}
        self.last_latency_ms: float | None = None
        self.last_call_attempted = False

    def create(self, **kwargs: Any) -> Any:
        started = time.perf_counter()
        self.last_call_attempted = True
        self.last_usage = {}
        try:
            response = self._wrapped.create(**kwargs)
            usage = getattr(response, "usage", None)
            self.last_usage = {
                "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
            }
            return response
        finally:
            self.last_latency_ms = (time.perf_counter() - started) * 1000


def _normalise(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return [_normalise(item) for item in value]
    if isinstance(value, str):
        return value.strip().casefold()
    return value


def field_matches(field: str, predicted: Any, expected: Any) -> bool:
    """Compare labels; topic constraints are order-insensitive, case-insensitive."""
    if field == "topic_constraints":
        return sorted(_normalise(predicted or [])) == sorted(_normalise(expected or []))
    return _normalise(predicted) == _normalise(expected)


def build_analyzer(mode: str) -> tuple[QueryUnderstanding, UsageTrackingCompletions | None]:
    if mode == "deterministic":
        return QueryUnderstanding(use_llm_fallback=False), None

    analyzer = QueryUnderstanding(use_llm_fallback=True)
    # Resolve the configured client once, then wrap its completion call to
    # collect API usage/latency without changing production implementation.
    client, model = analyzer._get_client_and_model()
    tracker = UsageTrackingCompletions(client.chat.completions)

    class ChatProxy:
        completions = tracker

    class ClientProxy:
        chat = ChatProxy()

    analyzer._client = ClientProxy()
    analyzer._model = model
    return analyzer, tracker


def interpret(analyzer: QueryUnderstanding, mode: str, query: str) -> tuple[QueryInterpretation, str | None]:
    if mode == "llm":
        try:
            return analyzer._analyze_with_llm(query), None
        except Exception as exc:  # retain failed LLM calls as explicit fallback rows
            logger.warning("LLM-only interpretation failed: %s", exc)
            return analyzer._safe_fallback(), f"{type(exc).__name__}: {exc}"
    if mode == "deterministic":
        result = analyzer._deterministic(query)
        return (result if result is not None else analyzer._safe_fallback()), None
    result = analyzer.analyze(query)
    error = "safe_fallback" if result.method == "safe_fallback" else None
    return result, error


def evaluate_case(
    case: dict[str, Any], mode: str, analyzer: QueryUnderstanding,
    tracker: UsageTrackingCompletions | None,
) -> dict[str, Any]:
    if tracker:
        tracker.last_usage = {}
        tracker.last_latency_ms = None
        tracker.last_call_attempted = False

    started = time.perf_counter()
    prediction, error = interpret(analyzer, mode, case["query"])
    elapsed_ms = (time.perf_counter() - started) * 1000
    predicted = prediction.to_dict()
    expected = case["expected"]
    field_results = {
        field: field_matches(field, predicted.get(field), expected.get(field))
        for field in EVALUATED_FIELDS
    }
    expected_method = case["expected_method"]
    # A safe fallback is a routing failure, not an LLM or deterministic success.
    routing_match = prediction.method == expected_method
    usage = tracker.last_usage if tracker else {}

    return {
        "id": case["id"],
        "query": case["query"],
        "difficulty": case.get("difficulty"),
        "expected_method": expected_method,
        "predicted_method": prediction.method,
        "expected": expected,
        "predicted": {field: predicted.get(field) for field in EVALUATED_FIELDS},
        "field_matches": field_results,
        "exact_match": all(field_results.values()),
        "routing_match": routing_match,
        "llm_called": bool(tracker and tracker.last_call_attempted),
        "latency_ms": round(tracker.last_latency_ms if tracker and tracker.last_latency_ms is not None else elapsed_ms, 2),
        "end_to_end_latency_ms": round(elapsed_ms, 2),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "error": error,
    }


def summarise(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    n = len(rows)
    field_accuracy = {
        field: round(sum(row["field_matches"][field] for row in rows) / n, 4)
        for field in EVALUATED_FIELDS
    }
    llm_rows = [row for row in rows if row["llm_called"]]
    latencies = [row["latency_ms"] for row in llm_rows]
    return {
        "mode": mode,
        "cases": n,
        "field_accuracy": field_accuracy,
        "macro_field_accuracy": round(statistics.mean(field_accuracy.values()), 4),
        "exact_match_accuracy": round(sum(row["exact_match"] for row in rows) / n, 4),
        "routing_accuracy": round(sum(row["routing_match"] for row in rows) / n, 4),
        "llm_calls": len(llm_rows),
        "safe_fallbacks_or_errors": sum(
            bool(row["error"]) or row["predicted_method"] == "safe_fallback" for row in rows
        ),
        "fallback_rate": round(sum(row["predicted_method"] == "safe_fallback" for row in rows) / n, 4),
        "total_prompt_tokens": sum(row["prompt_tokens"] for row in rows),
        "total_completion_tokens": sum(row["completion_tokens"] for row in rows),
        "total_tokens": sum(row["total_tokens"] for row in rows),
        "mean_llm_latency_ms": round(statistics.mean(latencies), 2) if latencies else None,
        "mean_end_to_end_latency_ms": round(statistics.mean(row["end_to_end_latency_ms"] for row in rows), 2),
    }


def run_mode(cases: list[dict[str, Any]], mode: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    analyzer, tracker = build_analyzer(mode)
    rows = []
    for index, case in enumerate(cases, start=1):
        print(f"[{mode}] {index}/{len(cases)} {case['id']}: {case['query']}", flush=True)
        rows.append(evaluate_case(case, mode, analyzer, tracker))
    return summarise(rows, mode), rows


def write_outputs(summaries: list[dict[str, Any]], all_rows: dict[str, list[dict[str, Any]]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "career_query_understanding_benchmark_01",
        "benchmark_status": "frozen",
        "evaluated_fields": list(EVALUATED_FIELDS),
        "comparison": summaries,
        "results": all_rows,
    }
    suffix = f"_{next(iter(all_rows))}" if len(all_rows) == 1 else ""
    json_path = output_dir / f"query_understanding_benchmark_01{suffix}_results.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = output_dir / f"query_understanding_benchmark_01{suffix}_results.csv"
    columns = [
        "mode", "id", "query", "difficulty", "expected_method", "predicted_method",
        *[f"{field}_match" for field in EVALUATED_FIELDS], "exact_match", "routing_match",
        "llm_called", "latency_ms", "end_to_end_latency_ms", "prompt_tokens", "completion_tokens",
        "total_tokens", "error", "expected", "predicted",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for mode, rows in all_rows.items():
            for row in rows:
                output = {key: row.get(key) for key in columns}
                output["mode"] = mode
                for field in EVALUATED_FIELDS:
                    output[f"{field}_match"] = row["field_matches"][field]
                output["expected"] = json.dumps(row["expected"], ensure_ascii=False)
                output["predicted"] = json.dumps(row["predicted"], ensure_ascii=False)
                writer.writerow(output)

    summary_path = output_dir / f"query_understanding_benchmark_01{suffix}_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    print("\nEvaluation complete. Files written:")
    for path in (json_path, csv_path, summary_path):
        try:
            display_path = path.resolve().relative_to(PROJECT_ROOT.resolve())
        except ValueError:
            display_path = path.resolve()
        print(f"  {display_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("all", "deterministic", "llm", "hybrid"), default="all")
    parser.add_argument(
        "--benchmark", type=Path,
        default=PROJECT_ROOT / "evaluation" / "benchmarks" / "career_query_understanding_benchmark_01.json",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "evaluation" / "query_understanding" / "results",
    )
    args = parser.parse_args()

    benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))
    if benchmark.get("status") != "frozen":
        raise ValueError("Refusing to evaluate: benchmark status is not 'frozen'.")
    cases = benchmark.get("cases", [])
    if len(cases) != 23:
        raise ValueError(f"Expected exactly 23 frozen benchmark cases; found {len(cases)}.")

    modes = ("deterministic", "llm", "hybrid") if args.mode == "all" else (args.mode,)
    summaries: list[dict[str, Any]] = []
    all_rows: dict[str, list[dict[str, Any]]] = {}
    for mode in modes:
        print(f"\n{'=' * 76}\nRunning {mode.upper()} evaluation on {len(cases)} cases\n{'=' * 76}")
        summary, rows = run_mode(cases, mode)
        summaries.append(summary)
        all_rows[mode] = rows
        print(json.dumps(summary, indent=2, ensure_ascii=False))

    write_outputs(summaries, all_rows, args.output_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    main()
