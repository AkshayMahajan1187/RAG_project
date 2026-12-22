"""
Run the benchmark dataset through 4 retrieval pipeline variants
(Vector-only, BM25-only, Hybrid, Hybrid+Reranker) and produce a
comparison table with: Answer Accuracy, Faithfulness, Context Precision
(MRR), Retrieval Recall@1/3/5, Latency.

Usage (from the repo root):
    python tests/run_pipeline_eval.py                          # all 4 variants
    python tests/run_pipeline_eval.py --variant Hybrid+Reranker
    python tests/run_pipeline_eval.py --limit 3                # quick smoke test
    python tests/run_pipeline_eval.py --variant Hybrid --fresh # discard saved progress
    python tests/run_pipeline_eval.py --rescore                # re-apply the answer key, no LLM calls
    python tests/run_pipeline_eval.py --retrieval-only         # retrieval metrics only, no LLM calls

Retrieval-only mode runs each variant's retrieval on every question and scores
MRR / Recall@K, with no Groq calls (it still loads the local embedder and
cross-encoder). It takes about a minute, so use it to try a retrieval change
before spending a day of API quota on the full run. Results go to
tests/retrieval_eval_results.json; the full-run results file is not touched.

Answer key: each question names the chunk that answers it (expected_chunk_id)
plus a fingerprint of that chunk's text. Before running, the runner checks
both against the vector store and refuses to run if they have drifted apart
(a PDF not ingested, or chunking / PDF extraction changed), because retrieval
scores would otherwise be silently wrong. Saved rows are always re-scored
against the current answer key.

Resumable — built for the Groq free tier:
- Results are saved to tests/eval_comparison_results.json after EVERY question.
- Re-running the same command skips questions that already finished and
  retries ones that failed, so a run cut off by the daily token limit
  continues where it stopped the next day.
- Saved progress is only reused if it was produced with the same models
  (LLM_MODEL / VERIFIER_LLM_MODEL, and the accuracy judge), the same answer
  prompt and claim splitter versions and, for variants that use BM25, the same
  BM25 tokenizer version; otherwise that variant starts fresh.
- A short rate-limit wait ("try again in 20s") is slept through; a long one
  (the daily limit) stops the run with progress saved.
- The answer generator, the hallucination checker and the accuracy judge all
  swallow LLM errors and return an error string instead of raising. Those
  strings are detected here, so an API failure is recorded as a failed
  question (retried later) instead of being scored as a wrong answer or an
  ungrounded one.

Takes a while: each question makes 3 LLM calls (answer, faithfulness check,
accuracy judge), with a short pause between questions.
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

# Make `config` / `core` importable when run as `python tests/run_pipeline_eval.py`.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import TOP_K_RETRIEVAL, TOP_K_RERANK, LLM_MODEL, VERIFIER_LLM_MODEL
from core.retrieval.vector_store import get_vector_store
from core.retrieval.hybrid_search import (
    semantic_search, bm25_search, hybrid_search,
    build_bm25_index, get_all_chunks, BM25_TOKENIZER_VERSION
)
from core.retrieval.reranker import rerank
from core.agents.generator import generate_answer, GENERATOR_PROMPT_VERSION
from core.agents.hallucination_checker import check_hallucination, CLAIM_SPLITTER_VERSION

from eval_metrics import (
    reciprocal_rank, recall_at_k, reciprocal_rank_ids, recall_at_k_ids,
    judge_answer_accuracy, accuracy_score, get_chunk_id, chunk_fingerprint, JUDGE_LLM_MODEL
)


EVAL_USER_ID = "default"
RESULTS_PATH = ROOT / "tests" / "eval_comparison_results.json"
RETRIEVAL_RESULTS_PATH = ROOT / "tests" / "retrieval_eval_results.json"
DATASET_PATH = ROOT / "tests" / "benchmark_dataset.json"

PAUSE_BETWEEN_QUESTIONS = 2.5   # seconds; gentle on per-minute limits
MAX_RATE_LIMIT_WAIT = 90        # sleep through waits up to this long, stop beyond it
MAX_SHORT_WAIT_RETRIES = 3

# Error prefixes returned (not raised) by the production code on LLM failure.
GENERATION_ERROR_PREFIX = "Failed to generate answer:"
HALLUCINATION_ERROR_PREFIX = "Could not run hallucination check:"
JUDGE_ERROR_PREFIX = "error:"


def vector_only_pipeline(vector_store, query):
    return semantic_search(vector_store, query, EVAL_USER_ID, k=TOP_K_RETRIEVAL)


def bm25_only_pipeline(vector_store, query):
    return bm25_search(query, EVAL_USER_ID, k=TOP_K_RETRIEVAL)


def hybrid_pipeline(vector_store, query):
    return hybrid_search(vector_store, query, EVAL_USER_ID, k=TOP_K_RETRIEVAL)


def hybrid_rerank_pipeline(vector_store, query):
    hybrid_results = hybrid_search(vector_store, query, EVAL_USER_ID, k=TOP_K_RETRIEVAL)
    return rerank(query, hybrid_results)[:TOP_K_RERANK]


PIPELINES = {
    "Vector-only": vector_only_pipeline,
    "BM25-only": bm25_only_pipeline,
    "Hybrid": hybrid_pipeline,
    "Hybrid+Reranker": hybrid_rerank_pipeline,
}

# Variants whose retrieved chunks change when the BM25 tokenizer changes.
BM25_VARIANTS = {"BM25-only", "Hybrid", "Hybrid+Reranker"}


# ---------------------------------------------------------------------
# Rate-limit handling
# ---------------------------------------------------------------------

class RateLimitStop(Exception):
    """A rate limit that won't clear soon (e.g. the daily token limit)."""


_RETRY_AFTER = re.compile(
    r"try again in\s*(?:(?P<h>\d+)h)?\s*(?:(?P<m>\d+)m(?!s))?\s*(?:(?P<s>[\d.]+)s)?\s*(?:(?P<ms>[\d.]+)ms)?",
    re.IGNORECASE,
)


def is_rate_limit_error(message: str) -> bool:
    text = message.lower()
    return "rate_limit" in text or "rate limit" in text or "error code: 429" in text


def retry_after_seconds(message: str) -> Optional[float]:
    """Parse Groq's 'Please try again in 1m30.5s' hint. None if absent."""
    match = _RETRY_AFTER.search(message)
    if not match or not any(match.groupdict().values()):
        return None
    parts = {k: float(v) if v else 0.0 for k, v in match.groupdict().items()}
    return parts["h"] * 3600 + parts["m"] * 60 + parts["s"] + parts["ms"] / 1000


def classify_error(message: str) -> Tuple[str, Optional[float]]:
    """Returns ("wait", seconds), ("stop", None) or ("other", None)."""
    if not is_rate_limit_error(message):
        return "other", None
    wait = retry_after_seconds(message)
    if wait is not None and wait <= MAX_RATE_LIMIT_WAIT:
        return "wait", wait
    return "stop", None


# ---------------------------------------------------------------------
# Evaluating one question
# ---------------------------------------------------------------------

def evaluate_question(item: Dict, pipeline_fn: Callable, vector_store) -> Dict:
    """Runs one benchmark question. Raises RuntimeError on any LLM failure."""
    question = item["question"]
    expected_chunk_id = item["expected_chunk_id"]

    start = time.time()
    retrieved_chunks = pipeline_fn(vector_store, question)
    generated_answer = generate_answer(question, retrieved_chunks)["answer"]
    if generated_answer.startswith(GENERATION_ERROR_PREFIX):
        raise RuntimeError(generated_answer)
    latency = round(time.time() - start, 3)

    halluc = check_hallucination(generated_answer, retrieved_chunks)
    if str(halluc.get("reason", "")).startswith(HALLUCINATION_ERROR_PREFIX):
        raise RuntimeError(halluc["reason"])

    verdict = judge_answer_accuracy(question, item["expected_answer"], generated_answer)
    if verdict.startswith(JUDGE_ERROR_PREFIX):
        raise RuntimeError(f"Accuracy judge failed: {verdict[len(JUDGE_ERROR_PREFIX):].strip()}")

    return {
        "id": item["id"],
        "question": question,
        "expected_answer": item["expected_answer"],
        "generated_answer": generated_answer,
        "expected_chunk_id": expected_chunk_id,
        "retrieved_chunk_ids": [get_chunk_id(c) for c in retrieved_chunks],
        "mrr": reciprocal_rank(retrieved_chunks, expected_chunk_id),
        "recall@1": recall_at_k(retrieved_chunks, expected_chunk_id, 1),
        "recall@3": recall_at_k(retrieved_chunks, expected_chunk_id, 3),
        "recall@5": recall_at_k(retrieved_chunks, expected_chunk_id, 5),
        "faithfulness_grounded": halluc.get("grounded"),
        "faithfulness_coverage": halluc.get("coverage"),
        "faithfulness_reason": halluc.get("reason"),
        # every claim with its verdict, so unfaithful answers can be reviewed
        # without re-running the judge
        "faithfulness_claims": halluc.get("claims"),
        "accuracy_verdict": verdict,
        "accuracy_score": accuracy_score(verdict),
        "latency_seconds": latency,
    }


def evaluate_with_retry(item: Dict, pipeline_fn: Callable, vector_store) -> Dict:
    """Sleeps through short rate-limit waits, raises RateLimitStop on long ones,
    and records any other failure as an error row (retried on the next run)."""
    for attempt in range(MAX_SHORT_WAIT_RETRIES + 1):
        try:
            return evaluate_question(item, pipeline_fn, vector_store)
        except Exception as e:
            message = str(e)
            kind, wait = classify_error(message)
            if kind == "stop":
                raise RateLimitStop(message) from e
            if kind == "wait" and attempt < MAX_SHORT_WAIT_RETRIES:
                print(f"      rate limited, waiting {wait:.0f}s then retrying...")
                time.sleep(wait + 1)
                continue
            print(f"      failed: {message[:150]}")
            return {"id": item["id"], "question": item["question"], "error": message}


# ---------------------------------------------------------------------
# Results file (saved after every question)
# ---------------------------------------------------------------------

def current_run_info(variant: Optional[str] = None) -> Dict:
    """What a saved row depends on. Rows are only reused if this matches."""
    info = {"llm_model": LLM_MODEL, "verifier_model": VERIFIER_LLM_MODEL,
            "accuracy_judge_model": JUDGE_LLM_MODEL,
            "generator_prompt": GENERATOR_PROMPT_VERSION, "claim_splitter": CLAIM_SPLITTER_VERSION}
    if variant in BM25_VARIANTS:
        info["bm25_tokenizer"] = BM25_TOKENIZER_VERSION
    return info


def load_results(path: Path) -> Dict:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = {}
    data.setdefault("detailed_results", {})
    data.setdefault("summary", [])
    data.setdefault("run_info", {})
    return data


def saved_progress(data: Dict, variant: str, run_info: Dict, fresh: bool) -> Dict[str, Dict]:
    """Finished rows for this variant, keyed by question id — only if they were
    produced with the same models. Error rows are dropped so they get retried."""
    if fresh or data["run_info"].get(variant) != run_info:
        return {}
    return {r["id"]: r for r in data["detailed_results"].get(variant, []) if "error" not in r}


def write_results(path: Path, data: Dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)  # atomic: a crash mid-write can't corrupt the results file


def save_variant(path: Path, data: Dict, variant: str, rows: List[Dict], run_info: Dict) -> None:
    data["detailed_results"][variant] = rows
    data["run_info"][variant] = run_info
    data["summary"] = [s for s in data["summary"] if s.get("variant") != variant] + [summarize(variant, rows)]
    write_results(path, data)


def rescore(data: Dict, benchmark: List[Dict]) -> None:
    """Re-apply the current answer key to saved results, with no LLM calls.

    Retrieval metrics are recomputed from each row's saved retrieved_chunk_ids,
    and rows for questions no longer in the benchmark are dropped. Accuracy and
    faithfulness don't depend on the answer key, so they are kept as they are.
    """
    by_id = {item["id"]: item for item in benchmark}
    for variant, rows in data["detailed_results"].items():
        kept = []
        for row in rows:
            item = by_id.get(row["id"])
            if item is None:
                continue
            if "error" not in row and "retrieved_chunk_ids" in row:
                ids, expected = row["retrieved_chunk_ids"], item["expected_chunk_id"]
                row["expected_chunk_id"] = expected
                row["mrr"] = reciprocal_rank_ids(ids, expected)
                for k in (1, 3, 5):
                    row[f"recall@{k}"] = recall_at_k_ids(ids, expected, k)
            kept.append(row)
        data["detailed_results"][variant] = kept
    data["summary"] = [summarize(name, rows) for name, rows in data["detailed_results"].items() if rows]


def answer_key_problems(benchmark: List[Dict], chunks) -> List[str]:
    """Questions whose expected chunk is missing from the vector store, or whose
    chunk id now holds different text. Either means the answer key and the
    ingested documents have drifted apart (a PDF not ingested, or chunking / PDF
    extraction changed), and retrieval scores for those questions would be
    silently wrong."""
    stored = {get_chunk_id(c): chunk_fingerprint(c.page_content) for c in chunks}
    problems = []
    for item in benchmark:
        expected = item["expected_chunk_id"]
        if expected not in stored:
            problems.append(f"{item['id']}: {expected} is not in the vector store")
        elif item.get("expected_chunk_fingerprint") not in (None, stored[expected]):
            problems.append(f"{item['id']}: {expected} now contains different text")
    return problems


def run_variant(variant_name: str, pipeline_fn: Callable, vector_store, benchmark: List[Dict],
                data: Dict, path: Path, fresh: bool = False) -> List[Dict]:
    run_info = current_run_info(variant_name)
    done = saved_progress(data, variant_name, run_info, fresh)
    remaining = [item for item in benchmark if item["id"] not in done]

    print(f"\n{'='*60}\nRunning variant: {variant_name}\n{'='*60}")
    if done:
        print(f"  Resuming: {len(done)} already done, {len(remaining)} to go")

    rows_by_id = dict(done)

    def ordered_rows():
        # keep benchmark order; also keep finished rows outside this run's --limit
        in_benchmark = [rows_by_id[item["id"]] for item in benchmark if item["id"] in rows_by_id]
        benchmark_ids = {item["id"] for item in benchmark}
        extra = [r for qid, r in rows_by_id.items() if qid not in benchmark_ids]
        return in_benchmark + extra

    for i, item in enumerate(benchmark, 1):
        if item["id"] in done:
            continue
        print(f"  [{i}/{len(benchmark)}] {item['question'][:60]}...")
        try:
            row = evaluate_with_retry(item, pipeline_fn, vector_store)
        except RateLimitStop:
            save_variant(path, data, variant_name, ordered_rows(), run_info)
            raise
        rows_by_id[item["id"]] = row
        save_variant(path, data, variant_name, ordered_rows(), run_info)
        time.sleep(PAUSE_BETWEEN_QUESTIONS)

    return ordered_rows()


# ---------------------------------------------------------------------
# Retrieval-only mode (no LLM calls)
# ---------------------------------------------------------------------

def retrieval_row(item: Dict, retrieved_ids: List[str], latency: float) -> Dict:
    expected = item["expected_chunk_id"]
    return {
        "id": item["id"],
        "question": item["question"],
        "expected_chunk_id": expected,
        "retrieved_chunk_ids": retrieved_ids,
        "mrr": reciprocal_rank_ids(retrieved_ids, expected),
        **{f"recall@{k}": recall_at_k_ids(retrieved_ids, expected, k) for k in (1, 3, 5)},
        "latency_seconds": latency,
    }


def evaluate_retrieval(benchmark: List[Dict], pipelines: Dict[str, Callable], vector_store) -> Dict:
    """Run only the retrieval step of each variant and score it. No LLM calls."""
    detailed = {}
    for name, pipeline_fn in pipelines.items():
        print(f"  {name}...")
        rows = []
        for item in benchmark:
            start = time.time()
            retrieved = pipeline_fn(vector_store, item["question"])
            rows.append(retrieval_row(item, [get_chunk_id(c) for c in retrieved],
                                      round(time.time() - start, 3)))
        detailed[name] = rows
    return {
        "run_info": {"bm25_tokenizer": BM25_TOKENIZER_VERSION,
                     "top_k_retrieval": TOP_K_RETRIEVAL, "top_k_rerank": TOP_K_RERANK},
        "summary": [summarize_retrieval(name, rows) for name, rows in detailed.items()],
        "detailed_results": detailed,
    }


def summarize_retrieval(variant_name: str, rows: List[Dict]) -> Dict:
    n = len(rows)

    def avg(key):
        return round(sum(r[key] for r in rows) / n, 3) if n else None

    def pct(key):
        return round(100 * sum(r[key] for r in rows) / n, 1) if n else None

    return {
        "variant": variant_name,
        "n_questions": n,
        "context_precision_mrr": avg("mrr"),
        "recall@1_pct": pct("recall@1"),
        "recall@3_pct": pct("recall@3"),
        "recall@5_pct": pct("recall@5"),
        "avg_retrieval_latency_seconds": avg("latency_seconds"),
    }


def print_retrieval_table(summaries: List[Dict]) -> None:
    print("\n" + "=" * 78)
    print("RETRIEVAL-ONLY COMPARISON (no LLM calls)")
    print("=" * 78)
    print(f"{'Variant':<18}{'N':<6}{'MRR':<9}{'Recall@1':<11}{'Recall@3':<11}{'Recall@5':<11}{'Latency(s)':<11}")
    print("-" * 78)
    for s in summaries:
        print(f"{s['variant']:<18}{s['n_questions']:<6}{s['context_precision_mrr']:<9}"
              f"{str(s['recall@1_pct'])+'%':<11}{str(s['recall@3_pct'])+'%':<11}"
              f"{str(s['recall@5_pct'])+'%':<11}{s['avg_retrieval_latency_seconds']:<11}")
    print("=" * 78)


# ---------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------

def summarize(variant_name: str, results: List[Dict]) -> Dict:
    valid = [r for r in results if "error" not in r]
    n = len(valid)
    if n == 0:
        return {"variant": variant_name, "error": "all questions failed"}

    def avg(key):
        vals = [r[key] for r in valid if r.get(key) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    def pct(key):
        vals = [r[key] for r in valid if r.get(key) is not None]
        return round(100 * sum(vals) / len(vals), 1) if vals else None

    return {
        "variant": variant_name,
        "n_questions": n,
        "n_failed": len(results) - n,
        "answer_accuracy_pct": pct("accuracy_score"),
        "faithfulness_grounded_pct": pct("faithfulness_grounded"),
        "avg_faithfulness_coverage": avg("faithfulness_coverage"),
        "context_precision_mrr": avg("mrr"),
        "recall@1_pct": pct("recall@1"),
        "recall@3_pct": pct("recall@3"),
        "recall@5_pct": pct("recall@5"),
        "avg_latency_seconds": avg("latency_seconds"),
    }


def print_comparison_table(summaries: List[Dict]):
    headers = ["Variant", "Accuracy", "Faithful", "Precision(MRR)", "Recall@1", "Recall@3", "Recall@5", "Latency(s)"]
    print("\n" + "=" * 100)
    print("PIPELINE COMPARISON")
    print("=" * 100)
    print(f"{headers[0]:<18}{headers[1]:<11}{headers[2]:<11}{headers[3]:<16}{headers[4]:<11}{headers[5]:<11}{headers[6]:<11}{headers[7]:<11}")
    print("-" * 100)
    for s in summaries:
        if "error" in s:
            print(f"{s['variant']:<18} FAILED: {s['error']}")
            continue
        print(f"{s['variant']:<18}"
              f"{str(s['answer_accuracy_pct'])+'%':<11}"
              f"{str(s['faithfulness_grounded_pct'])+'%':<11}"
              f"{str(s['context_precision_mrr']):<16}"
              f"{str(s['recall@1_pct'])+'%':<11}"
              f"{str(s['recall@3_pct'])+'%':<11}"
              f"{str(s['recall@5_pct'])+'%':<11}"
              f"{str(s['avg_latency_seconds']):<11}")
    print("=" * 100)


def print_status(data: Dict, total_questions: int) -> None:
    """One line per variant: how far along it is with the current models and code."""
    print("\nProgress with current models "
          f"({LLM_MODEL} / {VERIFIER_LLM_MODEL}):")
    for name in PIPELINES:
        rows = data["detailed_results"].get(name, [])
        if data["run_info"].get(name) != current_run_info(name):
            note = ("not started" if not rows
                    else "not started (saved results are from older models, prompts or retrieval code)")
            print(f"  {name:<18}{note}")
            continue
        ok = sum(1 for r in rows if "error" not in r)
        failed = len(rows) - ok
        status = "complete" if ok >= total_questions else f"{ok}/{total_questions} done"
        print(f"  {name:<18}{status}" + (f", {failed} failed (re-run to retry)" if failed else ""))


# ---------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------

def main(limit: int = None, variant: str = None, fresh: bool = False, path: Path = RESULTS_PATH,
         rescore_only: bool = False, retrieval_only: bool = False,
         retrieval_path: Path = RETRIEVAL_RESULTS_PATH) -> int:
    if variant and variant not in PIPELINES:
        print(f"Unknown variant '{variant}'. Choose from: {list(PIPELINES.keys())}")
        return 1

    print("Loading benchmark dataset...")
    full_benchmark = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    total_questions = len(full_benchmark)
    benchmark = full_benchmark[:limit] if limit else full_benchmark
    print(f"Loaded {len(benchmark)} benchmark questions")

    # Saved rows are always scored against the current answer key.
    data = load_results(path)
    rescore(data, full_benchmark)

    if rescore_only:
        write_results(path, data)
        print("Re-scored saved results against the current answer key (no LLM calls).")
        print_comparison_table(data["summary"])
        print_status(data, total_questions)
        return 0

    print("Loading vector store and building BM25 index...")
    vector_store = get_vector_store()
    all_chunks = get_all_chunks(vector_store, EVAL_USER_ID)
    if not all_chunks:
        print(f"No documents found for user '{EVAL_USER_ID}'. Ingest the benchmark PDFs first, e.g.:\n"
              "  python ingest_documents.py data/uploaded_docs/test.pdf data/uploaded_docs/test2.pdf ...")
        return 1
    problems = answer_key_problems(full_benchmark, all_chunks)
    if problems:
        print(f"The benchmark's answer key doesn't match the vector store ({len(problems)} question(s)):")
        for p in problems[:5]:
            print(f"  {p}")
        print("Ingest exactly the PDFs listed in the README with the current CHUNK_SIZE / CHUNK_OVERLAP.\n"
              "If chunking or PDF extraction changed on purpose, the answer key has to be updated first;\n"
              "otherwise retrieval scores would be silently wrong.")
        return 1
    build_bm25_index(all_chunks, EVAL_USER_ID)

    pipelines_to_run = {variant: PIPELINES[variant]} if variant else PIPELINES

    if retrieval_only:
        print("Retrieval-only run (no LLM calls):")
        results = evaluate_retrieval(benchmark, pipelines_to_run, vector_store)
        write_results(retrieval_path, results)
        print_retrieval_table(results["summary"])
        print(f"\nResults saved to {retrieval_path}")
        return 0

    try:
        for variant_name, pipeline_fn in pipelines_to_run.items():
            run_variant(variant_name, pipeline_fn, vector_store, benchmark, data, path, fresh=fresh)
    except RateLimitStop as e:
        print("\n" + "!" * 60)
        print("Stopped: Groq rate limit that won't clear soon (probably the daily token limit).")
        print(f"Groq said: {str(e)[:300]}")
        print("Progress is saved. Run the same command again after the limit resets;")
        print("it will continue from where it stopped.")
        print("!" * 60)
        print_status(data, total_questions)
        return 2

    print_comparison_table([s for s in data["summary"] if s.get("variant") in pipelines_to_run])
    print_status(data, total_questions)
    print(f"\nResults saved to {path}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Only run first N questions (for a quick test)")
    parser.add_argument("--variant", type=str, default=None,
                        help=f"Only run one variant: {', '.join(PIPELINES)}")
    parser.add_argument("--fresh", action="store_true",
                        help="Ignore saved progress for the variant(s) being run and start over")
    parser.add_argument("--rescore", action="store_true",
                        help="Re-score saved results against the current answer key; no API key or LLM calls")
    parser.add_argument("--retrieval-only", action="store_true",
                        help="Score retrieval only (MRR, Recall@K); no API key or LLM calls")
    args = parser.parse_args()
    sys.exit(main(limit=args.limit, variant=args.variant, fresh=args.fresh, rescore_only=args.rescore,
                  retrieval_only=args.retrieval_only))
