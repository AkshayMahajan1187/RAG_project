"""The benchmark runner must survive Groq free-tier limits: save after every
question, resume where it stopped, and never score an API failure as an answer."""

import json

import pytest

import compare_matched
import run_pipeline_eval as rpe

DAILY_LIMIT = ("Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-120b` "
               "on tokens per day (TPD): Limit 200000, Used 199900, Requested 900. "
               "Please try again in 7m12.5s.', 'code': 'rate_limit_exceeded'}}")
MINUTE_LIMIT = ("Error code: 429 - Rate limit reached on tokens per minute (TPM). "
                "Please try again in 2.1s. rate_limit_exceeded")

BENCHMARK = [
    {"id": f"q{i}", "question": f"question {i}?", "expected_answer": f"answer {i}",
     "expected_chunk_id": f"doc.pdf_page1_chunk{i}"}
    for i in range(1, 6)
]


@pytest.mark.parametrize("message, seconds", [
    ("Please try again in 7m12.5s.", 432.5),
    ("Please try again in 2.1s.", 2.1),
    ("Please try again in 450ms.", 0.45),
    ("Please try again in 1h2m3s.", 3723.0),
    ("no hint here", None),
])
def test_retry_after_seconds(message, seconds):
    assert rpe.retry_after_seconds(message) == (pytest.approx(seconds) if seconds else None)


def test_classify_error():
    assert rpe.classify_error(DAILY_LIMIT) == ("stop", None)
    assert rpe.classify_error(MINUTE_LIMIT)[0] == "wait"
    assert rpe.classify_error("Error code: 429 - rate limit, no retry hint") == ("stop", None)
    assert rpe.classify_error("Connection reset by peer") == ("other", None)


class FakeAPI:
    """Stands in for the three LLM-backed calls. `fail` maps a question to the
    error text one of them should return (the production code returns errors
    as strings instead of raising)."""

    def __init__(self, monkeypatch, fail=None):
        self.fail = dict(fail or {})
        self.generated = []
        self.sleeps = []
        monkeypatch.setattr(rpe, "generate_answer", self.generate)
        monkeypatch.setattr(rpe, "check_hallucination", self.check)
        monkeypatch.setattr(rpe, "judge_answer_accuracy", lambda q, exp, gen: "correct")
        monkeypatch.setattr(rpe.time, "sleep", self.sleeps.append)

    def generate(self, question, chunks):
        self.generated.append(question)
        failure = self.fail.get(question)
        if failure and failure[0] == "generate":
            if failure[2] > 0:
                self.fail[question] = (failure[0], failure[1], failure[2] - 1)
                return {"answer": f"Failed to generate answer: {failure[1]}"}
        return {"answer": f"generated for {question}"}

    def check(self, answer, chunks):
        failure = self.fail.get(answer.replace("generated for ", ""))
        if failure and failure[0] == "check":
            return {"grounded": None, "coverage": 0.0, "reason": f"Could not run hallucination check: {failure[1]}"}
        return {"grounded": True, "coverage": 1.0, "reason": "All 1 claim(s) are supported by the source text."}


def pipeline(vector_store, query):
    i = query.split()[1].rstrip("?")
    from langchain_core.documents import Document
    return [Document(page_content="x", metadata={"chunk_id": f"doc.pdf_page1_chunk{i}"})]


def run(path, fresh=False):
    data = rpe.load_results(path)
    return rpe.run_variant("Hybrid", pipeline, None, BENCHMARK, data, path, fresh=fresh)


def saved(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_daily_limit_stops_and_resume_continues(tmp_path, monkeypatch):
    path = tmp_path / "results.json"
    api = FakeAPI(monkeypatch, fail={"question 3?": ("generate", DAILY_LIMIT, 1)})

    with pytest.raises(rpe.RateLimitStop):
        run(path)

    # progress up to the limit is on disk, and nothing past it was attempted
    assert [r["id"] for r in saved(path)["detailed_results"]["Hybrid"]] == ["q1", "q2"]
    assert api.generated == ["question 1?", "question 2?", "question 3?"]

    api.generated.clear()
    rows = run(path)  # "the next day": the limit has reset

    assert api.generated == ["question 3?", "question 4?", "question 5?"]
    assert [r["id"] for r in rows] == ["q1", "q2", "q3", "q4", "q5"]
    assert all("error" not in r for r in rows)
    summary = saved(path)["summary"]
    assert [s["n_questions"] for s in summary if s["variant"] == "Hybrid"] == [5]


def test_short_rate_limit_is_waited_out(tmp_path, monkeypatch):
    path = tmp_path / "results.json"
    api = FakeAPI(monkeypatch, fail={"question 2?": ("generate", MINUTE_LIMIT, 1)})

    rows = run(path)

    assert all("error" not in r for r in rows)
    assert api.generated.count("question 2?") == 2
    assert pytest.approx(3.1) in api.sleeps  # 2.1s hint + 1s margin


def test_swallowed_api_error_is_not_scored_and_is_retried(tmp_path, monkeypatch):
    """Regression: an LLM failure used to be graded as a wrong / ungrounded answer."""
    path = tmp_path / "results.json"
    FakeAPI(monkeypatch, fail={"question 4?": ("check", "Connection reset by peer", 1)})

    rows = run(path)
    q4 = next(r for r in rows if r["id"] == "q4")
    assert "error" in q4 and "faithfulness_grounded" not in q4
    assert saved(path)["summary"][0]["n_questions"] == 4

    api = FakeAPI(monkeypatch)  # API healthy again
    rows = run(path)
    assert api.generated == ["question 4?"]
    assert all("error" not in r for r in rows)


def test_results_from_other_models_are_not_reused(tmp_path, monkeypatch):
    path = tmp_path / "results.json"
    path.write_text(json.dumps({
        "detailed_results": {"Hybrid": [{"id": "q1", "question": "question 1?", "mrr": 1.0}]},
        "summary": [],
        # no run_info: the old results file, produced with the retired Llama models
    }), encoding="utf-8")
    api = FakeAPI(monkeypatch)

    run(path)
    assert len(api.generated) == 5

    api.generated.clear()
    run(path, fresh=True)
    assert len(api.generated) == 5

    api.generated.clear()
    run(path)
    assert api.generated == []


def stored_chunks(benchmark=BENCHMARK):
    from langchain_core.documents import Document
    return [Document(page_content=f"text of {item['id']}", metadata={"chunk_id": item["expected_chunk_id"]})
            for item in benchmark]


def test_main_returns_2_on_daily_limit_then_finishes(tmp_path, monkeypatch, capsys):
    dataset = tmp_path / "dataset.json"
    dataset.write_text(json.dumps(BENCHMARK), encoding="utf-8")
    results = tmp_path / "results.json"
    monkeypatch.setattr(rpe, "DATASET_PATH", dataset)
    monkeypatch.setattr(rpe, "get_vector_store", lambda: None)
    monkeypatch.setattr(rpe, "get_all_chunks", lambda vs, user: stored_chunks())
    monkeypatch.setattr(rpe, "build_bm25_index", lambda chunks, user: None)
    monkeypatch.setattr(rpe, "PIPELINES", {"Hybrid": pipeline, "BM25-only": pipeline})

    FakeAPI(monkeypatch, fail={"question 2?": ("generate", DAILY_LIMIT, 1)})
    assert rpe.main(path=results) == 2
    assert "Progress is saved" in capsys.readouterr().out

    FakeAPI(monkeypatch)
    assert rpe.main(path=results) == 0
    data = saved(results)
    assert {name: len(rows) for name, rows in data["detailed_results"].items()} == {"Hybrid": 5, "BM25-only": 5}
    # the like-for-like script still reads the new file format
    assert [s["n_questions"] for s in compare_matched.matched_summaries(data["detailed_results"])] == [5, 5]


def test_main_refuses_to_run_without_documents(tmp_path, monkeypatch, capsys):
    dataset = tmp_path / "dataset.json"
    dataset.write_text(json.dumps(BENCHMARK), encoding="utf-8")
    monkeypatch.setattr(rpe, "DATASET_PATH", dataset)
    monkeypatch.setattr(rpe, "get_vector_store", lambda: None)
    monkeypatch.setattr(rpe, "get_all_chunks", lambda vs, user: [])

    assert rpe.main(path=tmp_path / "results.json") == 1
    assert "Ingest the benchmark PDFs first" in capsys.readouterr().out


def test_rescore_applies_new_answer_key_without_llm_calls(tmp_path, monkeypatch):
    path = tmp_path / "results.json"
    api = FakeAPI(monkeypatch, fail={"question 5?": ("check", "Connection reset by peer", 1)})
    run(path)  # q1..q4 scored, q5 is an error row
    data = rpe.load_results(path)
    assert data["detailed_results"]["Hybrid"][0]["mrr"] == 1.0

    # new answer key: q1 now expects a chunk that was never retrieved, q2 was removed
    new_key = [dict(item) for item in BENCHMARK if item["id"] != "q2"]
    new_key[0]["expected_chunk_id"] = "doc.pdf_page2_chunk9"
    api.generated.clear()
    rpe.rescore(data, new_key)

    rows = {r["id"]: r for r in data["detailed_results"]["Hybrid"]}
    assert api.generated == []
    assert set(rows) == {"q1", "q3", "q4", "q5"}
    assert rows["q1"]["mrr"] == 0.0 and rows["q1"]["recall@5"] is False
    assert rows["q1"]["expected_chunk_id"] == "doc.pdf_page2_chunk9"
    assert rows["q1"]["accuracy_score"] == 1.0  # answer scores are untouched
    assert rows["q3"]["mrr"] == 1.0
    assert "error" in rows["q5"]
    summary = data["summary"][0]
    assert summary["n_questions"] == 3 and summary["context_precision_mrr"] == pytest.approx(0.667, abs=1e-3)


def test_answer_key_problems_detects_missing_and_changed_chunks():
    from eval_metrics import chunk_fingerprint
    key = [dict(item) for item in BENCHMARK[:3]]
    chunks = stored_chunks(key[:2])
    key[0]["expected_chunk_fingerprint"] = chunk_fingerprint("text  of\nq1")  # whitespace doesn't matter
    key[1]["expected_chunk_fingerprint"] = chunk_fingerprint("what this chunk used to say")

    problems = rpe.answer_key_problems(key, chunks)

    assert problems == [
        "q2: doc.pdf_page1_chunk2 now contains different text",
        "q3: doc.pdf_page1_chunk3 is not in the vector store",
    ]


def test_main_refuses_to_run_when_answer_key_has_drifted(tmp_path, monkeypatch, capsys):
    dataset = tmp_path / "dataset.json"
    dataset.write_text(json.dumps(BENCHMARK), encoding="utf-8")
    monkeypatch.setattr(rpe, "DATASET_PATH", dataset)
    monkeypatch.setattr(rpe, "get_vector_store", lambda: None)
    monkeypatch.setattr(rpe, "get_all_chunks", lambda vs, user: stored_chunks(BENCHMARK[:4]))
    api = FakeAPI(monkeypatch)

    assert rpe.main(path=tmp_path / "results.json") == 1
    assert "answer key doesn't match the vector store (1 question(s))" in capsys.readouterr().out
    assert api.generated == []


def test_main_rescore_only_needs_no_vector_store(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset.json"
    dataset.write_text(json.dumps(BENCHMARK), encoding="utf-8")
    path = tmp_path / "results.json"
    FakeAPI(monkeypatch)
    run(path)
    monkeypatch.setattr(rpe, "DATASET_PATH", dataset)

    def no_store():
        raise AssertionError("--rescore must not open the vector store")
    monkeypatch.setattr(rpe, "get_vector_store", no_store)

    assert rpe.main(path=path, rescore_only=True) == 0
    assert saved(path)["summary"][0]["n_questions"] == 5


def test_shipped_answer_key_is_well_formed():
    dataset = json.loads((rpe.DATASET_PATH).read_text(encoding="utf-8"))
    ids = [item["id"] for item in dataset]
    assert len(ids) == len(set(ids))
    assert len({item["question"].lower() for item in dataset}) == len(dataset)
    for item in dataset:
        assert item["expected_chunk_id"].startswith(item["expected_filename"] + f"_page{item['expected_page']}_")
        assert len(item["expected_chunk_fingerprint"]) == 12
    # unit4.pdf is a byte-identical copy of test.pdf and gets deduplicated at ingest
    assert not any(item["expected_filename"] == "unit4.pdf" for item in dataset)


def test_bm25_results_from_an_older_tokenizer_are_not_reused(tmp_path, monkeypatch):
    rows = [{"id": "q1", "question": "question 1?", "mrr": 1.0}]
    old_info = rpe.current_run_info("Vector-only")  # same models and prompts, but no tokenizer version
    data = {"detailed_results": {"Hybrid": rows, "Vector-only": rows},
            "run_info": {"Hybrid": old_info, "Vector-only": old_info}, "summary": []}

    assert rpe.saved_progress(data, "Hybrid", rpe.current_run_info("Hybrid"), fresh=False) == {}
    # Vector-only doesn't use BM25, so its saved rows are still valid
    assert set(rpe.saved_progress(data, "Vector-only", rpe.current_run_info("Vector-only"), fresh=False)) == {"q1"}


def test_main_retrieval_only_makes_no_llm_calls(tmp_path, monkeypatch, capsys):
    dataset = tmp_path / "dataset.json"
    dataset.write_text(json.dumps(BENCHMARK), encoding="utf-8")
    results, retrieval = tmp_path / "results.json", tmp_path / "retrieval.json"
    monkeypatch.setattr(rpe, "DATASET_PATH", dataset)
    monkeypatch.setattr(rpe, "get_vector_store", lambda: None)
    monkeypatch.setattr(rpe, "get_all_chunks", lambda vs, user: stored_chunks())
    monkeypatch.setattr(rpe, "build_bm25_index", lambda chunks, user: None)

    def reversed_pipeline(vector_store, query):  # right chunk at rank 2 for q1, missing otherwise
        from langchain_core.documents import Document
        ids = ["doc.pdf_page1_chunk9", "doc.pdf_page1_chunk1"]
        return [Document(page_content="x", metadata={"chunk_id": i}) for i in ids]

    monkeypatch.setattr(rpe, "PIPELINES", {"Hybrid": pipeline, "BM25-only": reversed_pipeline})

    def no_llm(*args, **kwargs):
        raise AssertionError("retrieval-only mode must not call an LLM")

    for name in ("generate_answer", "check_hallucination", "judge_answer_accuracy"):
        monkeypatch.setattr(rpe, name, no_llm)

    assert rpe.main(path=results, retrieval_only=True, retrieval_path=retrieval) == 0
    assert not results.exists()  # the full-run results file is left alone
    out = saved(retrieval)
    summary = {s["variant"]: s for s in out["summary"]}
    assert summary["Hybrid"]["context_precision_mrr"] == 1.0
    assert summary["BM25-only"]["context_precision_mrr"] == 0.1  # 0.5 for q1, 0 for the other 4
    assert summary["BM25-only"]["recall@3_pct"] == 20.0
    assert out["run_info"]["bm25_tokenizer"] == rpe.BM25_TOKENIZER_VERSION
    assert "RETRIEVAL-ONLY COMPARISON" in capsys.readouterr().out


def test_results_from_an_older_answer_prompt_are_not_reused():
    rows = [{"id": "q1", "question": "question 1?", "mrr": 1.0}]
    old_info = {**rpe.current_run_info("Vector-only"), "generator_prompt": rpe.GENERATOR_PROMPT_VERSION - 1}
    data = {"detailed_results": {"Vector-only": rows}, "run_info": {"Vector-only": old_info}, "summary": []}
    assert rpe.saved_progress(data, "Vector-only", rpe.current_run_info("Vector-only"), fresh=False) == {}


def test_accuracy_judge_is_not_the_answer_generator(monkeypatch):
    """Regression: the generator model used to grade its own answers."""
    import config
    import eval_metrics

    created = {}
    monkeypatch.setattr(eval_metrics, "ChatGroq", lambda **kwargs: created.update(kwargs))
    monkeypatch.setattr(eval_metrics, "_judge_llm", None)
    eval_metrics.get_judge_llm()

    assert created["model"] == config.VERIFIER_LLM_MODEL != config.LLM_MODEL
    assert rpe.current_run_info()["accuracy_judge_model"] == created["model"]


def test_results_graded_by_another_judge_are_not_reused():
    rows = [{"id": "q1", "question": "question 1?", "mrr": 1.0}]
    current = rpe.current_run_info("Vector-only")
    old_info = {k: v for k, v in current.items() if k != "accuracy_judge_model"}  # saved before the judge changed
    data = {"detailed_results": {"Vector-only": rows}, "run_info": {"Vector-only": old_info}, "summary": []}
    assert rpe.saved_progress(data, "Vector-only", current, fresh=False) == {}
