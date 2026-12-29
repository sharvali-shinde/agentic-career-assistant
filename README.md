---

# Career Assistant

A career-profile assistant built with Python, LangChain, OpenAI APIs, and retrieval-augmented generation.

## Demo

The screenshots below show the running Gradio assistant and a real Jaeger trace from an end-to-end request.

**Gradio chat interface**

![Career Assistant Gradio demo](assets/career-assistant-demo.png)

**OpenTelemetry trace in Jaeger**

![Jaeger trace showing the career assistant workflow](assets/jaeger-trace.png)

## Architecture

```mermaid
flowchart TB
    subgraph Offline["Offline: Profile Indexing"]
        PDF["Career Profile PDF / Summary"]
        CHUNK["Structural Semantic Chunking"]
        EMBED["OpenAI Embeddings"]
        FAISS[("FAISS Vector Index")]
        BM25[("BM25 Keyword Index")]
        PDF --> CHUNK
        CHUNK --> EMBED
        EMBED --> FAISS
        CHUNK --> BM25
    end

    USER["User"] --> UI["Gradio Chat Interface"]
    UI --> ORCH["Workflow Orchestrator"]

    subgraph Online["Online: Query Processing"]
        ORCH --> QU["Query Understanding"]
        QU --> DET["Deterministic Rules"]
        QU --> LLMQ["LLM Fallback"]
        DET --> INTERP["Structured Query Interpretation"]
        LLMQ --> INTERP

        INTERP --> RET["Query-Aware Hybrid Retriever"]
        RET --> SEM["Semantic Search"]
        RET --> KEY["BM25 Search"]
        FAISS --> SEM
        BM25 --> KEY

        SEM --> RRF["Weighted Reciprocal Rank Fusion"]
        KEY --> RRF
        RRF --> RERANK["Metadata Reranking"]
        RERANK --> CTX["Context Formatting"]
        CTX --> AGENT["Career Agent"]
        AGENT --> LLM["OpenAI LLM"]
        AGENT -. "Optional tool execution" .-> TOOLS["Agent Tools"]
    end

    LLM --> RESP["Final Response"]
    TOOLS --> RESP
    RESP --> UI

    subgraph Observability["Observability"]
        OTEL["OpenTelemetry Instrumentation"]
        JAEGER["Jaeger Trace UI"]
        OTEL --> JAEGER
    end

    ORCH -.-> OTEL
    RET -.-> OTEL
    AGENT -.-> OTEL
```

### Retrieval

The project includes two retrieval strategies:

- **Semantic retrieval:** Uses OpenAI `text-embedding-3-small` embeddings and a persisted FAISS index to retrieve semantically similar chunks.
- **Hybrid retrieval:** Combines semantic rankings with BM25 keyword rankings using Reciprocal Rank Fusion (RRF).

RRF combines ranked lists using reciprocal rank scores, allowing semantic similarity and lexical matching to contribute without directly comparing their raw scores.

### Query understanding

`app/query_understanding.py` interprets career-related questions and returns a structured `QueryInterpretation`. It understands the request and its intended scope; retrieval and ranking are handled by separate components.

The current query-understanding approach combines:

- **Deterministic rules** for clear structural requests.
- **LLM fallback** for topic-constrained, named-project, multi-part, or ambiguous questions that should not be forced into a generic category.
- A shared output schema across both paths, with a low-confidence safe fallback if the LLM path fails.

The interpretation schema includes `user_intent`, `topic_constraints`, `answer_shape`, `breadth`, `needs_multiple_examples`, and `prefer_concrete_projects`, along with confidence and interpretation method.

The intent taxonomy distinguishes project discovery, a named project, general project experience, skills, professional work experience, education, achievements, and profile information.

**Integration status:** Query understanding and query-aware hybrid retrieval are integrated into the end-to-end workflow orchestrated by `WorkflowOrchestrator`. The orchestrator forwards the structured interpretation into retrieval and answer generation. The retriever maps the interpreted intent and breadth to structural evidence preferences and semantic/BM25 RRF weights; the original user query remains the semantic and lexical search text, preserving its topic terms. A standalone `QueryAnalyzer` remains available when direct retriever callers do not provide an interpretation. Retrieved evidence is then formatted as context for answer generation.

### End-to-end workflow

The `WorkflowOrchestrator` coordinates the conversational request through these stages:

1. Query understanding
2. Query-aware hybrid retrieval
3. Retrieved-context formatting
4. Agent response generation, including LLM completion and tool execution when requested



### Observability and tracing

The application uses **OpenTelemetry** for end-to-end distributed tracing and **Jaeger** as the local trace viewer.

Tracing is initialized when the application starts. The OpenTelemetry SDK creates a root span for each chat request and child spans for the main workflow stages and their instrumented operations.

Instrumented operations include:

- **Workflow:** `career_assistant.chat`
- **Query understanding:** deterministic analysis, LLM fallback, and safe fallback when used
- **Hybrid retrieval:** query analysis, semantic search, BM25 search, weighted RRF fusion, and metadata reranking
- **Context formatting**
- **Agent:** LLM completion and tool execution

The spans capture operational metadata such as stage duration, result counts, model name, finish reason, token usage when available, and success or failure status. User prompts, retrieved text, tool arguments, and tool results are not intentionally recorded as span attributes.

#### Run Jaeger locally

Jaeger runs locally through Docker Compose. From the project root:

```bash
docker compose up -d
```

The Compose configuration exposes:

- `16686` — Jaeger web UI
- `4318` — OTLP HTTP receiver used by the application

Open the Jaeger UI:

[http://localhost:16686](http://localhost:16686)

Select the `agentic-career-assistant` service and click **Find Traces** to inspect recent requests, span hierarchies, durations, and attributes.

Stop Jaeger when it is no longer needed:

```bash
docker compose down
```

The application exports spans to the local OTLP HTTP endpoint:

```text
http://localhost:4318/v1/traces
```

The tracing dependencies are listed in `requirements.txt`. Install them with the rest of the project dependencies:

```bash
python -m pip install -r requirements.txt
```

Jaeger is a local development trace backend in this setup; it is not a production deployment or a metrics/dashboard stack.

#### Error handling and trace status

The workflow orchestrator and agent mark affected spans with OpenTelemetry error status when a stage fails, attach an `error.type` attribute, and re-raise the exception so failures are not silently converted into successful responses. The orchestrator also marks the root chat span as failed when a workflow stage raises. Exception messages and stack traces are not intentionally added to span attributes, reducing the chance of recording private prompt or profile content. Regression tests exercise failure propagation and verify error status on both the failing stage span and root chat span.

### Observed tracing example

A local Gradio request was captured in Jaeger on December 29, 2026, with 13 spans, a trace depth of 3, and an observed end-to-end duration of approximately 6.2 seconds. The trace included query understanding (including deterministic and LLM-fallback spans), hybrid retrieval (semantic search, BM25, weighted RRF fusion, and metadata reranking), context formatting, and answer generation. The LLM completion span recorded the provider/model, finish reason, and token usage. This is one observed development trace, not a latency benchmark or an average response-time claim.

## Future improvements

The current implementation is a validated development project, not a production-hardened service. The following items are candidate next steps; they are not implemented or claimed as completed:

- **Establish a latency baseline:** collect repeated runs across representative query types and report median and p95 end-to-end latency, along with stage-level timings. The approximately 6.2-second trace above is a single observation, not a representative baseline.
- **Profile before optimizing:** use the existing OpenTelemetry traces to identify the dominant stages under repeatable conditions. In the observed trace, query understanding and answer generation accounted for most of the elapsed time; verify this across a larger sample before prioritizing changes.
- **Reduce avoidable query-understanding calls:** evaluate deterministic routing coverage and consider caching query interpretations where cache keys, invalidation, and privacy constraints are well defined. Measure quality and latency together so fewer LLM calls do not degrade interpretation.
- **Evaluate retrieval cost and quality together:** measure semantic search, BM25, fusion, and metadata reranking separately. Only tune or cache retrieval components when repeated measurements show a meaningful bottleneck, and retain relevance evaluation as a guardrail.
- **Assess context and response caching:** explore safe caching for reusable work, with explicit handling for profile updates, user-specific data, and stale results.
- **Test production concerns:** add concurrency and load tests, retry/timeout policies, dependency-failure tests, and operational monitoring before presenting the application as production-ready.

These items are a roadmap for future investigation, not promises of specific latency targets or guaranteed improvements.

## Evaluation overview

The project evaluates retrieval quality and query interpretation separately:

- **Semantic retrieval** measures how well embedding-based search retrieves relevant career-profile chunks.
- **Hybrid retrieval** measures the effect of combining semantic and BM25 rankings with RRF.
- **Query-aware hybrid retrieval** evaluates the integrated path that uses query interpretation to adapt retrieval weights and applies structural metadata reranking.
- **Query understanding** measures how accurately the system interprets a question's intent and requested answer shape. It is evaluated using a frozen 23-question benchmark and compares deterministic, LLM-only, and hybrid prompt modes.

The benchmark corpus and relevance labels are based on a private career-profile dataset. The original source documents, chunk metadata, and local FAISS index are not included in the public repository.

## Results

The results below summarize the current reference experiments. Retrieval results use an eight-question manually curated dataset; query-understanding results use a separate frozen 23-question benchmark. The two evaluations measure different stages of the system and are not directly comparable.

### Semantic vs. hybrid retrieval


| Retrieval metric | Semantic k=4 | Hybrid k=4 | Semantic k=8 | Hybrid k=8 |
| ---------------- | ------------ | ---------- | ------------ | ---------- |
| Hit Rate@k       | 0.875        | 0.875      | 1.000        | 1.000      |
| Mean Precision@k | 0.406        | 0.312      | 0.250        | 0.281      |
| Mean Recall@k    | Not recorded | 0.646      | 0.844        | 0.938      |
| MRR              | 0.812        | 0.875      | 0.838        | 0.900      |


**Interpretation:** Hybrid retrieval improves MRR at both cutoffs and improves precision and recall at k=8 in this experiment. At k=4, precision decreases while hit rate remains unchanged. The gains are therefore promising but not consistent across every metric and cutoff.

A known limitation remains: broad questions can rank generic profile-summary chunks above specific project evidence. Combining semantic and keyword rankings does not fully resolve this when both retrieval methods rank relevant chunks poorly.

### Query-aware hybrid retrieval and metadata reranking

The final query-aware retrieval run used the eight-question manually labelled retrieval benchmark, `k=4`, and metadata reranking weight `0.0025`.

| Metric | Metadata off | Metadata on (`0.0025`) |
| --- | ---: | ---: |
| Hit Rate@4 | 0.875 | **1.000** |
| Mean Precision@4 | 0.312 | **0.344** |
| Mean Recall@4 | 0.646 | **0.677** |
| MRR | 0.812 | **0.906** |

The final configured query-aware run reproduced the metadata-on results: Hit Rate@4 `1.000`, Mean Precision@4 `0.344`, Mean Recall@4 `0.677`, and MRR `0.906`. On this small benchmark, metadata reranking improved each aggregate metric; no broader generalization claim is implied. Q07 remained the weakest case (reciprocal rank `0.250`), which is a useful limitation to retain when interpreting the results.

The benchmark contains only eight labelled queries, so these figures are an experiment on the current corpus and relevance judgements, not a statistically robust estimate of performance on unseen users or profiles.

### Query-understanding prompt modes

The frozen 23-question benchmark compares three interpretation modes:


| Metric               | Deterministic | LLM-only | Hybrid     |
| -------------------- | ------------- | -------- | ---------- |
| Macro field accuracy | 49.28%        | 89.13%   | **92.03%** |
| Exact-match accuracy | 21.74%        | 60.87%   | **69.57%** |
| Routing accuracy     | 21.74%        | 78.26%   | **100%**   |
| LLM calls            | 0             | 23       | 18         |
| Total tokens         | 0             | 33,096   | 25,925     |


The hybrid mode combines deterministic handling of clear requests with LLM interpretation for cases that need it. In this run, it achieved the highest macro field accuracy and exact-match accuracy, and perfect routing accuracy, while making five fewer LLM calls than the LLM-only mode.

Hybrid field accuracy by output field:


| Field                      | Accuracy |
| -------------------------- | -------- |
| `topic_constraints`        | 95.65%   |
| `answer_shape`             | 100%     |
| `breadth`                  | 82.61%   |
| `needs_multiple_examples`  | 95.65%   |
| `prefer_concrete_projects` | 91.30%   |
| `user_intent`              | 86.96%   |


The current prompt candidate is Prompt Refinement 02. Compared with the previously reported Prompt Refinement 01 run, it reduced total token usage by approximately 36.4%, with exact-match accuracy unchanged; macro field accuracy was 92.03% versus the previously reported 92.75%. The Prompt Refinement 01 figures were previously reported and have not been independently re-verified against the earlier raw output in this update.

These query-understanding metrics measure interpretation quality, not retrieval relevance. They should be read alongside, rather than combined with, the semantic and hybrid retrieval metrics above.

## Running and reproducing evaluations

Setup instructions, exact commands for running the application and tests, benchmark procedures, prompt version history, evaluation output locations, and reproducibility guidance are maintained in `[evaluation/README.md](evaluation/README.md)`. Refer to that document for the commands; this project README intentionally keeps the high-level architecture and results overview.

## Privacy and reproducibility

Do not publish personal source documents, private chunk text or metadata, saved FAISS indexes, pickle files, API keys, or evaluation outputs containing personal information. The repository should contain the retrieval implementation, evaluation logic, tests, and only reviewed, sanitized benchmark data. Private profile documents, generated chunks containing personal information, saved indexes containing private text or metadata, environment files, credentials, and local evaluation results must remain local.

For a public reproduction, use synthetic or explicitly approved data and matching relevance labels. Prepare an equivalent approved corpus and relevance-labeled evaluation dataset, build the index locally, and follow the procedures documented in `[evaluation/README.md](evaluation/README.md)`.