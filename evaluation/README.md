# Evaluation and Reproducibility

This document is the runbook for setting up the Career Assistant, running its tests, building the local retrieval index, launching the application, and reproducing the retrieval and query-understanding experiments.

Run commands from the **repository root** unless a command explicitly says otherwise. Commands use `python`; on systems where the Python 3 launcher is `py`, substitute `py`.

## 1. Repository inputs and what can be reproduced

The project has two separate evaluation suites:

| Suite | Evaluates | Required benchmark |
|---|---|---|
| Retrieval | Semantic, hybrid, and query-aware retrieval ranking | `evaluation/benchmarks/retrieval_benchmark_01.csv` |
| Query understanding | Deterministic, LLM-only, and hybrid interpretation modes | `evaluation/benchmarks/career_query_understanding_benchmark_01.json` |

The query-understanding benchmark is a frozen 23-case JSON file. The retrieval benchmark is a manually labelled CSV containing relevant chunk IDs. Keep both datasets versioned and do not edit their labels in place; create a new benchmark version when the cases, corpus, chunking, or relevance judgements change.

**Private-data limitation:** the original career-profile PDF, summary, generated chunks, FAISS index, and some evaluation data may be private and are not necessarily included in a public clone. A new contributor must supply an authorized profile corpus and a matching relevance-labelled retrieval CSV to rebuild and evaluate the index. Without the same corpus and labels, the code can be run, but the published retrieval metrics cannot be reproduced exactly. Do not commit private profile data or a locally generated index.

## 2. Prerequisites and environment setup

- Python 3.11 or later is recommended.
- An OpenAI API key is required for embeddings, the LLM query-understanding modes, and the chat application.
- Git is required to clone the repository.

### Clone and enter the repository

```bash
git clone <repository-url>
cd <repository-directory>
```

### Create and activate a virtual environment

**Windows PowerShell:**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```cmd
py -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt pandas
```

`pandas` is required by the retrieval evaluator. It is installed explicitly here so the evaluation command works even if it is not yet listed in the project's base requirements file.

## 3. Configure environment variables and source data

Create a local `.env` file in the repository root. Do not commit it.

```dotenv
OPENAI_API_KEY=your_openai_api_key
MODEL_NAME=your_supported_openai_model

NAME=Your Name
LINKEDIN_URL=https://www.linkedin.com/in/your-profile/
CAREER_INFO_PDF_PATH=data/your_career_profile.pdf
SUMMARY_PATH=data/summary.txt

PUSHOVER_TOKEN=
PUSHOVER_USER=
```

Configuration notes:

- `OPENAI_API_KEY` is required for OpenAI API calls.
- `MODEL_NAME` is the environment variable read by `app.config` and exposed in Python as `OPENAI_MODEL`.
- `NAME` is used by the chat agent.
- `CAREER_INFO_PDF_PATH` must point to a PDF that you are authorized to use. The path is resolved from the repository root when commands are run from there.
- `SUMMARY_PATH` is optional; if provided, it should point to a UTF-8 text file.
- `LINKEDIN_URL` is optional.
- `PUSHOVER_TOKEN` and `PUSHOVER_USER` are only needed if you want the notification tools to send Pushover messages.

Place the profile PDF and optional summary at the paths configured above. The original profile files are intentionally not distributed with the project.

## 4. Run the automated tests

Run the full test suite:

```bash
python -m pytest -q
```

Run the query-understanding and its evaluator tests only:

```bash
python -m pytest tests/test_query_understanding.py tests/test_query_understanding_evaluation.py -q
```

The tests are intended to validate code behaviour; they do not rebuild the private vector index or run the full LLM benchmark.

## 5. Build and inspect the local retrieval index

The retrieval evaluators load an existing FAISS index from `artifacts/career_vector_store`. A fresh clone will not have the private index, so build it from the profile PDF and optional summary configured above:

```bash
python app/vector_store.py --rebuild
```

This reads the configured profile sources, creates chunks, calls the embeddings API using `text-embedding-3-small`, and saves the index locally.

Run a sample semantic search against the saved index:

```bash
python app/vector_store.py
```

Run a custom search and request a different number of results:

```bash
python app/vector_store.py --query "What have I built using LangChain?" -k 8
```

Rebuilding overwrites the local index. Only load FAISS indexes that you created and trust; the saved index includes a pickle file used for document metadata.

## 6. Run the retrieval evaluations

The retrieval evaluator is `app/evaluation.py`. It reads `evaluation/benchmarks/retrieval_benchmark_01.csv` by default and expects these columns:

- `case_id`
- `category`
- `question`
- `relevant_chunk_ids`

`relevant_chunk_ids` contains the relevant chunk IDs for that question, separated by semicolons. The chunk IDs must correspond to the chunks in the index you built.

Run all three retrieval strategies at both cutoffs:

```bash
python app/evaluation.py --mode semantic --k 4
python app/evaluation.py --mode semantic --k 8

python app/evaluation.py --mode hybrid --k 4
python app/evaluation.py --mode hybrid --k 8

python app/evaluation.py --mode query_aware --k 4
python app/evaluation.py --mode query_aware --k 8
```

Available modes:

- `semantic`: embedding-based FAISS retrieval.
- `hybrid`: semantic retrieval combined with BM25 keyword retrieval using Reciprocal Rank Fusion.
- `query_aware`: query-aware hybrid retrieval.

To use a different relevance-labelled CSV:

```bash
python app/evaluation.py --mode hybrid --k 4 --cases path/to/your_retrieval_benchmark.csv
```

The evaluator writes per-question and aggregate summary CSVs to `evaluation/retrieval/results/`. Filenames include the retrieval mode and `k`, so runs at different cutoffs and with different strategies do not overwrite one another.

Reported metrics:

- Hit Rate@k
- Mean Precision@k
- Mean Recall@k
- Mean Reciprocal Rank (MRR)

Retrieval evaluation requires all three of the following to be aligned: the source corpus, the generated chunk IDs in the FAISS index, and the relevant chunk IDs in the benchmark CSV. Rebuild the index and review the relevance labels whenever the source documents or chunking strategy changes.

## 7. Run the query-understanding evaluations

The dedicated runner is `scripts/evaluate_query_understanding.py`. It reads the frozen 23-case benchmark at:

`evaluation/benchmarks/career_query_understanding_benchmark_01.json`

The runner validates that the benchmark status is `frozen` and that it contains exactly 23 cases. It does not modify the benchmark.

### Run deterministic mode first (no LLM calls)

```bash
python scripts/evaluate_query_understanding.py --mode deterministic
```

### Run LLM-only mode

```bash
python scripts/evaluate_query_understanding.py --mode llm
```

### Run hybrid mode

```bash
python scripts/evaluate_query_understanding.py --mode hybrid
```

### Run all three modes in one experiment

```bash
python scripts/evaluate_query_understanding.py --mode all
```

`all` runs deterministic, LLM-only, and hybrid modes. LLM-only makes one API request for each of the 23 cases; hybrid makes additional API requests for cases that reach the LLM fallback. This can incur API cost. Run the modes separately if you want to control API usage or isolate a failure.

To use a different benchmark file:

```bash
python scripts/evaluate_query_understanding.py --mode all --benchmark path/to/benchmark.json
```

To save an experiment to a distinct output directory:

```bash
python scripts/evaluate_query_understanding.py --mode all --output-dir evaluation/query_understanding/results/my_experiment
```

The runner writes three files:

- `query_understanding_benchmark_01_results.json` — full predictions, expected labels, field matches, latency, token usage, and mode summaries.
- `query_understanding_benchmark_01_results.csv` — per-case rows for spreadsheet review.
- `query_understanding_benchmark_01_summary.csv` — one aggregate row per mode.

For a single-mode run, the mode is added to the output filenames. The default output directory is `evaluation/query_understanding/results/`.

The evaluator reports:

- Accuracy for each of the six expected fields: `topic_constraints`, `answer_shape`, `breadth`, `needs_multiple_examples`, `prefer_concrete_projects`, and `user_intent`.
- Macro field accuracy and exact-match accuracy.
- Routing accuracy against the benchmark's `expected_method`.
- Safe-fallback/error counts and fallback rate.
- LLM call count, latency, and token consumption when returned by the API.

A safe fallback counts as a routing mismatch. Deterministic-only mode is a diagnostic baseline; it is not expected to handle every query that the hybrid production path can interpret.

## 8. Launch the chat application

After configuring `.env` and placing the profile source files at the configured paths:

```bash
python app.py
```

The Gradio application starts locally and prints its launch URL in the terminal. The chat agent uses the configured OpenAI model and profile context.

## 9. Experiment outputs and prompt history

Keep generated outputs under the matching evaluation results directories:

```text
evaluation/
├── benchmarks/
├── query_understanding/
│   ├── prompts/
│   └── results/
└── retrieval/
    └── results/
```

Archived prompt files under `query_understanding/prompts/` are historical experiment artifacts. Preserve the exact prompt text for each version; do not reconstruct or edit an archived version in place. The active prompt implementation is in `app/query_understanding.py`.

Do not overwrite historical results. Use a distinct experiment directory or dated filenames, and record the benchmark version, code revision, prompt version, retrieval mode, `k`, and run date with each reported experiment.

## 10. Interpretation and data handling

The retrieval and query-understanding suites measure different system stages:

- Retrieval metrics measure whether relevant chunks are ranked in the retrieved results.
- Query-understanding metrics measure whether a question is interpreted with the expected intent, topic constraints, answer shape, breadth, and evidence preferences.

A high query-understanding score does not by itself demonstrate improved retrieval quality or end-to-end answer quality. Likewise, retrieval metrics do not measure whether the question was interpreted correctly.

Before sharing or committing outputs, inspect them for personal information. Do not commit:

- `.env` files, API keys, or other credentials.
- Private career-profile PDFs, summaries, or source documents.
- Generated chunks or metadata containing private profile content.
- Local FAISS indexes or pickle files containing private data.
- Evaluation outputs containing personal career information.

For public reproduction, use synthetic or explicitly approved profile data and create a matching relevance-labelled retrieval benchmark. The commands above remain the same; update the local source paths and benchmark paths as appropriate.


## 11. Final integrated retrieval check

After the local index and source corpus are configured, run the final query-aware retrieval evaluation: 

```bash
python -m app.evaluation --mode query_aware --k 4
```

The default run uses `evaluation/benchmarks/retrieval_benchmark_01.csv` and writes the per-question results and aggregate summary to `evaluation/retrieval/results/`. The reference run on the current eight-question benchmark reported:

| Metric | Result |
| --- | ---: |
| Hit Rate@4 | 1.000 |
| Mean Precision@4 | 0.344 |
| Mean Recall@4 | 0.677 |
| MRR | 0.906 |

These values are specific to the current private profile corpus, chunk IDs, and manually assigned relevance labels. A different corpus or chunking strategy requires a matching benchmark and should not be expected to reproduce these numbers.

## 12. OpenTelemetry and Jaeger verification

Start the local Jaeger service from the repository root:

```bash
docker compose up -d
docker compose ps
```

Launch the Gradio application in a separate terminal:

```bash
python app.py
```

Submit a representative career-profile question, then open [http://localhost:16686](http://localhost:16686). Select the `agentic-career-assistant` service and inspect the latest trace. The workflow should include the root `career_assistant.chat` span and child spans for query understanding, hybrid retrieval, context formatting, and answer generation. Retrieval instrumentation may include query analysis, semantic search, BM25 search, weighted RRF fusion, and metadata reranking.

Inspect span attributes for operational metadata such as query-analysis method and confidence, retrieval corpus/result counts, model/provider, finish reason, and token usage when available. Avoid recording prompts, retrieved document text, tool arguments, or tool results as span attributes.

Stop the local Jaeger service when finished:

```bash
docker compose down
```

The checked-in setup is intended for local development tracing. A captured development trace is useful for inspecting span structure and diagnosing individual requests, but a single trace is not a statistically meaningful latency benchmark.

## 13. Exception handling and regression verification

Workflow and agent failures are propagated rather than silently treated as successful responses. The affected stage span is marked with OpenTelemetry `StatusCode.ERROR` and an `error.type` attribute; the root `career_assistant.chat` span is also marked as failed when an orchestrated stage raises. Exception details and stack traces are not intentionally exported as span attributes.

Run the workflow-orchestrator tests and full suite with:

```bash
python -m pytest tests\test_workflow_orchestrator.py -q
python -m pytest -q
```

The workflow failure regression test injects a controlled query-understanding exception and checks that both the failing stage span and root chat span receive error status and the exception type. It uses an in-memory span exporter, so it does not require a live Jaeger instance or an external API call. The full test suite should be run before committing changes.

## 14. Performance measurement and future latency work

The Jaeger trace is currently used for stage-level diagnosis, not as a substitute for a repeatable performance benchmark. One local Gradio request produced an approximately 8.3-second end-to-end trace. This is a single observation under development conditions and does not establish an average or p95 latency.

Before optimizing latency, collect repeated measurements over representative query categories and report at least median and p95 end-to-end duration, plus stage-level timing distributions. Use the traces to determine whether query understanding, retrieval, context formatting, or answer generation is the dominant cost across the sample.

Potential follow-up experiments include:

- Measure deterministic query-understanding routing coverage and the frequency/cost of LLM fallback; evaluate caching only with explicit invalidation and privacy rules.
- Profile semantic retrieval, BM25, weighted RRF, and metadata reranking independently; preserve retrieval-quality metrics when testing changes.
- Evaluate context/response caching with safeguards for profile changes and user-specific content.
- Add concurrency/load tests, timeout and retry policies, and dependency-failure tests before production deployment.

Treat these as future work, not implemented capabilities. Do not claim a latency improvement until it is supported by repeatable measurements under comparable conditions.
