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

**Benchmark:** 52 question-answer pairs, semi-automatically generated (LLM-assisted, human spot-checked) from 4 documents across 3 subjects (compiler design, computer networks, NLP) — chosen to test retrieval across genuinely different domains, not just one subject repeated. Each question records the chunk that answers it, plus a fingerprint of that chunk's text.

**Metrics measured per pipeline variant:**
- **Answer Accuracy** — LLM-as-judge comparison against expected answers, graded by the larger verifier model rather than the model that wrote the answer
- **Faithfulness** — claim-level grounding check (reuses the production hallucination checker)
- **Context Precision (MRR)** — how highly the correct source chunk ranked in retrieval
- **Retrieval Recall@1/3/5** — whether the correct chunk was found within the top-K results
- **Latency** — end-to-end time per query

**Retrieval after the BM25 tokenizer fix** (all 52 questions, `--retrieval-only`, no LLM calls; "before" is the old tokenizer on the same store):

| Variant | Precision (MRR) | Recall@1 | Recall@3 | Recall@5 |
|---|---|---|---|---|
| Vector-only (unchanged) | 0.818 | 71.2% | 90.4% | 96.2% |
| BM25-only | 0.723 → **0.839** | 61.5% → **76.9%** | 82.7% → **86.5%** | 86.5% → **96.2%** |
| Hybrid | 0.815 → **0.872** | 71.2% → **78.8%** | 86.5% → **92.3%** | 94.2% → **98.1%** |
| **Hybrid + Reranker** | 0.878 → **0.918** | 80.8% → **84.6%** | 94.2% → **98.1%** | 98.1% → **100%** |

The "before" numbers match the full run below exactly, so the retrieval-only mode reproduces it. Hybrid search is now clearly better than vector-only, which it wasn't before. With 52 questions each gap is a handful of questions, so read the direction, not the exact size. Accuracy and faithfulness for the BM25 variants still have to be re-measured with the new tokenizer (a full run with LLM calls).

**Full results with the previous BM25 tokenizer** (current models: `openai/gpt-oss-20b` generator and accuracy judge, `openai/gpt-oss-120b` faithfulness checker), like-for-like on the 39 questions all 4 variants had completed:

| Variant | Accuracy | Faithfulness | Precision (MRR) | Recall@1 | Recall@3 | Recall@5 | Latency |
|---|---|---|---|---|---|---|---|
| Vector-only | 97.4% | 71.1% | 0.804 | 69.2% | 87.2% | 94.9% | 6.9s |
| BM25-only | 93.6% | 66.7% | 0.676 | 56.4% | 79.5% | 82.1% | 8.3s |
| Hybrid | 100.0% | 74.4% | 0.791 | 69.2% | 82.1% | 92.3% | 7.7s |
| **Hybrid + Reranker** | **100.0%** | **79.5%** | **0.850** | **76.9%** | **92.3%** | **97.4%** | **4.6s** |

On all 52 questions (BM25-only is still at 39/52 because of the Groq daily token limit), Hybrid + Reranker scores MRR 0.878, Recall@1 80.8%, Recall@3 94.2%, Recall@5 98.1% and faithfulness 80.8%, against MRR 0.818 / 0.815 for Vector-only / Hybrid. Regenerate the like-for-like table from the saved results with `python tests/compare_matched.py` (no API key needed).

**Takeaway:** Hybrid+Reranker gives the best retrieval on every metric: the correct source is ranked first 77% of the time (vs 56–69%) and is in the top 3 92% of the time (vs 80–87%). It is also the most faithful and the fastest, because it passes 5 chunks to the LLM instead of 10. With the previous tokenizer, Hybrid without the reranker was no better than vector-only, because BM25 was the weakest retriever and dragged the fusion down (its whitespace tokenizer kept punctuation, so "TCP?" didn't match "TCP"); the fix above addresses exactly that. Answer accuracy is 94–100% for every variant, so it doesn't separate them (these scores were graded by the 20B generator model itself; the judge is now the 120B model, so they will be re-measured in the next full run): the questions are generated from single chunks and are textbook-like, so the model can often answer even with weaker retrieval. Faithfulness (67–81%) is lower than in earlier runs with the retired Llama models; the 120B checker is a stricter judge. These faithfulness numbers also understate the system: they were measured with a claim splitter that counted markdown list numbers as claims (see Engineering Notes), and they will be re-measured in the next full run. "Faithful to the retrieved context" and "retrieved the right context" are measured separately for exactly this reason. Hybrid+Reranker is the pipeline used in production.

**Re-running the benchmark.** The runner is resumable, because a full run (52 questions × 4 variants × 3 LLM calls) doesn't fit in one day of Groq's free tier:
```bash
# once: load the benchmark PDFs for the local "default" user
python ingest_documents.py data/uploaded_docs/test.pdf data/uploaded_docs/test2.pdf data/uploaded_docs/NLP_Notes.pdf data/uploaded_docs/cn_notes.pdf data/uploaded_docs/nlp_assignment3.pdf

python tests/run_pipeline_eval.py --retrieval-only   # retrieval metrics in ~1 minute, no API key or LLM calls
python tests/run_pipeline_eval.py --limit 3     # optional smoke test (~9 LLM calls)
python tests/run_pipeline_eval.py               # run again each day until all variants are complete
python tests/compare_matched.py                 # like-for-like table
```
Results are saved after every question. When the daily token limit is hit the run stops, and the same command continues from where it stopped once the limit resets. Short per-minute limits are waited out automatically. Questions where an LLM call failed are recorded as failures and retried, instead of being scored as wrong answers. Saved progress is reused only if it was produced with the same models (including the accuracy judge), the same answer prompt and claim splitter versions and, for the three variants that use BM25, the same BM25 tokenizer version; use `--variant <name>` to run one variant and `--fresh` to start a variant over.

Before running, the runner checks that every expected chunk exists in the vector store and still holds the same text (by fingerprint), and refuses to run if not: a missing PDF or a change to chunking or PDF extraction would otherwise make retrieval scores silently wrong. Saved results are always scored against the current answer key; `python tests/run_pipeline_eval.py --rescore` re-applies it without any LLM calls.

---

## Engineering Notes

- **Groq free-tier daily token limit (100k tokens/day on the 70b judge model):** running the full evaluation (56 questions × 4 pipeline variants × 2 LLM-judge calls each) exceeded the daily quota partway through the first full run, breaking faithfulness results for the last-tested variant. Diagnosed from the actual API error rather than guessing, then fixed two ways: moved the simpler accuracy-grading task to a smaller model to reduce load on the daily-limited model (since reversed, see "Independent accuracy judge"), and added the ability to re-run a single pipeline variant in isolation — so the affected variant was re-measured the next day without repeating the full comparison. Later, the runner was made fully resumable (saved after every question, stops cleanly on the daily limit), and it now detects LLM errors that the pipeline returns as text, which had previously been scored as wrong or ungrounded answers.
- **Benchmark answer-key drift:** re-running the benchmark with the current models, retrieval recall dropped by about 25 points. Rather than trusting the number, I traced it to the answer key: one benchmark PDF was a byte-identical copy of another and was (correctly) skipped by the ingestion dedupe, so 11 questions pointed at chunks that no longer existed; and a PyMuPDF upgrade had shifted the chunk numbering of another PDF by one, so 10 more questions pointed at a neighbouring chunk with different text. I re-mapped the answer key (verified against the chunk text), removed 3 resulting duplicate questions and 1 generated from an unreadable handwritten scan, re-scored the saved results without any new LLM calls, and added a fingerprint check so the runner refuses to run if the answer key and the vector store drift apart again.
- **BM25 tokenizer:** the benchmark showed BM25 as the weakest retriever. The cause was the tokenizer, `text.lower().split()`, which keeps punctuation attached, so the query token "tcp?" never matched "tcp," in a chunk. It now splits on non-word characters and drops common stop words, and BM25 results that share no word with the question are no longer passed to fusion. I measured each step separately with the new retrieval-only mode (no LLM calls): the regex alone took BM25 MRR from 0.723 to 0.783, stop words to 0.839, and Hybrid + Reranker went from 0.878 to 0.918. The no-matching-word filter changed nothing on this benchmark (with stop words removed, every question shares content words with at least 10 chunks); it is kept because it does matter for small uploads, and it checks word overlap rather than `score > 0`, since BM25's IDF can be zero or negative in a tiny corpus.
- **Faithfulness error analysis:** instead of tuning prompts blindly, I read all 10 answers the checker flagged as unfaithful (Hybrid + Reranker, 80.8% grounded). All 10 had been judged correct. About 3 flags were a bug in my own claim splitter: it split on `. `, so a markdown list turned "1. **Fetch** ..." into a separate "claim" that was just `1.` or `2.`, which the verifier can't find in the source and marks unsupported. 5 were real: the generator added true but unsourced examples, textbook detail or a closing summary sentence. 1 was a retrieval miss that the tokenizer fix already solves, and 2 were the strict judge rejecting obvious inferences, which I left as they are. The splitter now works line by line (list markers, headings and table pipes removed, no splits after abbreviations like "e.g." or "vs."); on all 195 saved answers it removes 98 junk claims from 32 answers. The answer prompt now forbids unsourced examples and summary sentences. Both carry a version number that the eval runner checks, and each result row now stores every claim's verdict, so the next review needs no re-run.
- **Independent accuracy judge:** to save quota, accuracy used to be graded by the same small model that generated the answers, so the model was marking its own work and could be lenient on its own mistakes. Accuracy is now graded by the 120B verifier model. The cost is more load on that model's daily token limit, which is acceptable because the runner resumes across days. The judge's name is saved with the results, so scores from different judges are never mixed. Both models are from the gpt-oss family, so a judge from another family would be more independent still.
- **Corrupted / image-only PDFs:** discovered that PDF corruption can be introduced by opening binary files directly in a text-oriented editor; also found that some "text-looking" PDFs are actually rendered as flattened images with no extractable text layer at all (confirmed via character-count checks, not assumption).
- **PPT-derived PDF noise:** slide-converted PDFs introduced stray control characters and thin/low-content pages (title slides, link-only slides); handled with a general control-character stripping function at ingestion and a minimum-word-count filter when generating benchmark questions, rather than patching each symptom individually.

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
