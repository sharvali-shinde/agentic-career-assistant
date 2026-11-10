import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.query_understanding import QueryUnderstanding
import json

from app.query_understanding import QueryUnderstanding


BENCHMARK_QUERIES = {
    "Q01": "What agentic AI systems have I built?",
    "Q02": "What did I build using LangChain?",
    "Q03": "Which cloud data tools have I used?",
    "Q04": "Tell me about my forecasting experience.",
    "Q05": "What was my role in product taxonomy classification?",
    "Q06": "What is my educational background and CGPA?",
    "Q07": "Which machine learning projects have I completed?",
    "Q08": "What experience do I have with NLP and computer vision?",
}


def main():
    analyzer = QueryUnderstanding(use_llm_fallback=True)

    results = {}

    for question_id, query in BENCHMARK_QUERIES.items():
        print("\n" + "=" * 90)
        print(f"{question_id}: {query}")
        print("=" * 90)

        interpretation = analyzer.analyze(query)
        result = interpretation.to_dict()

        results[question_id] = {
            "query": query,
            "interpretation": result,
        }

        print(json.dumps(result, indent=4, ensure_ascii=False))

        if interpretation.method == "safe_fallback":
            print("\nWARNING: LLM interpretation failed. Safe fallback used.")

    output_path = "artifacts/query_understanding_results.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 90)
    print(f"Results saved to: {output_path}")
    print("=" * 90)


if __name__ == "__main__":
    main()
