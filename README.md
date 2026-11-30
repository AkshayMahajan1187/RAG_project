# AI Knowledge Assistant

A multi-agent, agentic RAG (Retrieval-Augmented Generation) system that answers questions over your documents with hybrid retrieval, hallucination detection, and trust scoring — built entirely on free-tier infrastructure.

### 🔗 [Try it live →](https://ragproject-mpe2woeun7h2fezdvkdcnb.streamlit.app/)

No installation needed — upload a PDF and start asking questions.

---

## What it does

Upload PDF documents and ask questions about them. The system doesn't just retrieve and answer — it independently checks whether its own answer is actually supported by the source material, and tells you how much to trust the response.

- **Hybrid retrieval** — combines semantic (vector) search and keyword (BM25) search via Reciprocal Rank Fusion, then re-ranks with a cross-encoder for precision
- **Hallucination detection** — every answer is broken into individual claims and independently fact-checked against the retrieved source text by a separate, stronger judge model
- **Trust scoring** — combines retrieval confidence and hallucination results into a single trust signal (high / medium / low) shown to the user
- **Document comparison** — compares how two different documents discuss the same topic, with a relevance gate to avoid comparing unrelated content
- **Intent routing** — an LLM-driven planner classifies each query (question-answering / document comparison / small talk) and routes it accordingly
- **Conversational memory** — session-isolated memory with pronoun resolution, so follow-up questions like "what about the second one?" work correctly

---

## Architecture

```mermaid
flowchart TD
    A[User Query] --> B[Planner: Intent Router]
    B -->|qa| C[Hybrid Retrieval]
    B -->|compare| D[Document Comparator]
    B -->|smalltalk| E[Direct Response]

    C --> C1[Semantic Search]
    C --> C2[BM25 Search]
    C1 --> C3[Reciprocal Rank Fusion]
    C2 --> C3
    C3 --> C4[Cross-Encoder Reranker]
    C4 --> F[Answer Generator]

    D --> D1[Relevance Gate]
    D1 --> D2[Per-Document Hybrid Retrieval]
    D2 --> F

    F --> G[Hallucination Checker]
    G -->|claim-level check vs source| H[Trust Assessor]
    H --> I[Final Answer + Citations + Trust Score]

    J[(ChromaDB Vector Store)] --> C1
    J --> D2
    K[Conversation Memory] --> B
    K --> F
```

---

## Tech Stack

| Component | Technology |
|---|---|
| LLM (generation) | Groq — `openai/gpt-oss-20b` (override with `LLM_MODEL`) |
| LLM (judge/verifier) | Groq — `openai/gpt-oss-120b` (override with `VERIFIER_LLM_MODEL`) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector store | ChromaDB |
| Keyword search | BM25 (`rank_bm25`) |
| Reranking | Cross-encoder |
| Backend | FastAPI |
| Frontend | Streamlit |
| PDF parsing | PyMuPDF (`fitz`) |

Runs entirely on free-tier APIs — no paid infrastructure, developed and tested on a CPU-only laptop (AMD Ryzen 3, 8GB RAM).

---

## Evaluation

Rather than assuming the architecture choices (hybrid search, reranking) actually improve results, I built a benchmark framework to measure it directly.

**Benchmark:** 56 question-answer pairs, semi-automatically generated (LLM-assisted, human spot-checked) from 6 source documents across 3 subjects (compiler design, computer networks, NLP) — chosen to test retrieval across genuinely different domains, not just one subject repeated.

**Metrics measured per pipeline variant:**
- **Answer Accuracy** — LLM-as-judge comparison against expected answers
- **Faithfulness** — claim-level grounding check (reuses the production hallucination checker)
- **Context Precision (MRR)** — how highly the correct source chunk ranked in retrieval
- **Retrieval Recall@1/3/5** — whether the correct chunk was found within the top-K results
- **Latency** — end-to-end time per query

**Results (like-for-like on the 30 questions all 4 variants were run on):**

| Variant | Accuracy | Faithfulness | Precision (MRR) | Recall@1 | Recall@3 | Recall@5 |
|---|---|---|---|---|---|---|
| Vector-only | 98.3% | 93.3% | 0.652 | 50.0% | 76.7% | 83.3% |
| BM25-only | 98.3% | 100.0% | 0.504 | 33.3% | 66.7% | 70.0% |
| Hybrid | 96.7% | 90.9% | 0.619 | 46.7% | 70.0% | 83.3% |
| **Hybrid + Reranker** | **100.0%** | 90.0% | **0.706** | **53.3%** | **90.0%** | **90.0%** |

On the full 56-question benchmark (run for Hybrid + Reranker only) it scores MRR 0.771, Recall@1 64.3%, Recall@3/5 91.1%, faithfulness 91.1%. The three baselines were cut short at 30 questions by the Groq daily token limit (see Engineering Notes), so only the 30-question table is a fair comparison. Regenerate it from the saved results with `python tests/compare_matched.py` (no API key needed).

**Takeaway:** Hybrid+Reranker gives the best retrieval: the highest MRR and the highest recall at every cutoff (90% chance the correct source is in the top 3, vs 67–77% for the simpler methods). Answer accuracy is 97–100% for every variant, so on this benchmark it doesn't separate them; the questions are LLM-generated from the same documents and graded by an 8B judge, and a harder benchmark would be needed to measure answer-quality differences. Faithfulness is similar across variants (~90–93%), except BM25-only at 100% despite the weakest retrieval — a useful illustration that "faithful to retrieved context" and "retrieved the right context" are different things worth measuring separately. Hybrid+Reranker is the pipeline used in production.

> Note: these numbers were measured with the earlier Llama models (Groq retired them in 2026) and before the evidence-confidence fix. Re-running all 56 questions for all variants with the current models is the next step.

**Re-running the benchmark.** The runner is resumable, because a full run (56 questions × 4 variants × 3 LLM calls) doesn't fit in one day of Groq's free tier:
```bash
# once: load the 6 benchmark PDFs for the local "default" user
python ingest_documents.py data/uploaded_docs/test.pdf data/uploaded_docs/test2.pdf data/uploaded_docs/NLP_Notes.pdf data/uploaded_docs/unit4.pdf data/uploaded_docs/cn_notes.pdf data/uploaded_docs/nlp_assignment3.pdf

python tests/run_pipeline_eval.py --limit 3     # optional smoke test (~9 LLM calls)
python tests/run_pipeline_eval.py               # run again each day until all variants are complete
python tests/compare_matched.py                 # like-for-like table
```
Results are saved after every question. When the daily token limit is hit the run stops, and the same command continues from where it stopped once the limit resets. Short per-minute limits are waited out automatically. Questions where an LLM call failed are recorded as failures and retried, instead of being scored as wrong answers. Saved progress is reused only if it was produced with the same models; use `--variant <name>` to run one variant and `--fresh` to start a variant over.

---

## Engineering Notes

- **Groq free-tier daily token limit (100k tokens/day on the 70b judge model):** running the full evaluation (56 questions × 4 pipeline variants × 2 LLM-judge calls each) exceeded the daily quota partway through the first full run, breaking faithfulness results for the last-tested variant. Diagnosed from the actual API error rather than guessing, then fixed two ways: moved the simpler accuracy-grading task to a smaller model to reduce load on the daily-limited model, and added the ability to re-run a single pipeline variant in isolation — so the affected variant was re-measured the next day without repeating the full comparison. Later, the runner was made fully resumable (saved after every question, stops cleanly on the daily limit), and it now detects LLM errors that the pipeline returns as text, which had previously been scored as wrong or ungrounded answers.
- **Corrupted / image-only PDFs:** discovered that PDF corruption can be introduced by opening binary files directly in a text-oriented editor; also found that some "text-looking" PDFs are actually rendered as flattened images with no extractable text layer at all (confirmed via character-count checks, not assumption).
- **PPT-derived PDF noise:** slide-converted PDFs introduced stray control characters and thin/low-content pages (title slides, link-only slides); handled with a general control-character stripping function and a minimum-word-count filter, rather than patching each symptom individually.

---

## Known Limitations / Future Work

- **Scanned/image-only PDFs are not supported** — no OCR step currently. Identified as a clear extension point, scoped out of this iteration.
- **Single-language (English) support only**
- **YouTube/web article ingestion** — not yet implemented; would extend the existing loader pattern to new source types with the retrieval/generation pipeline unchanged
- **Deployment**: currently on Streamlit Community Cloud (merged single-app version); Render deployment was attempted but hit the platform's 512MB memory limit against the embedding model's ~1-2GB requirement

---

## Running Locally

The live demo above is the easiest way to try this. If you want to run it yourself or read through the code locally:

```bash
git clone https://github.com/AkshayMahajan1187/RAG_project.git
cd RAG_project
pip install -r requirements.txt
```

Create a `.env` file:
```
GROQ_API_KEY=your_key_here
```

There are two ways to run it:

**Option A — single app (same as the live demo).** Upload PDFs from the sidebar; each browser gets its own private document space.
```bash
streamlit run streamlit_app_deploy.py
```

**Option B — FastAPI backend + Streamlit frontend.** Ingest documents from the command line (they go to the `default` user, which the local frontend uses), then start both processes in separate terminals:
```bash
python ingest_documents.py data/uploaded_docs/cn_notes.pdf data/uploaded_docs/NLP_Notes.pdf
uvicorn api.main:app --port 8000
streamlit run streamlit_app.py
```

Every API endpoint is scoped to the `user_id` in the request (default: `default`). There is no login, so a `user_id` acts like a bearer token — use a random UUID for anything beyond local testing, and add real authentication before exposing the API publicly.

### Tests

The unit tests run offline in a few seconds — LLMs, the embedder, the cross-encoder and the vector store are replaced by fakes, so no API key or model download is needed:
```bash
pip install -r requirements-dev.txt
pytest
```
They also run on every push and pull request via GitHub Actions. For a live end-to-end check against the real models (needs `GROQ_API_KEY`, spends tokens):
```bash
python scripts/smoke_pipeline.py data/uploaded_docs/test.pdf data/uploaded_docs/test2.pdf
```

---

## Author

Akshay Mahajan — B.Tech CSE (Data Science), Vishwakarma Institute of Information Technology, Pune
