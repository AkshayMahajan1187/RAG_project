import pytest

from conftest import FakeLLM
from core.agents import comparator, generator, hallucination_checker as hc, planner, qa_agent
from core.agents.query_rewriter import needs_contextual_rewrite


# --- generator: citations ---------------------------------------------------

def test_citations_use_llm_numbers_and_ignore_out_of_range(make_chunk):
    chunks = [make_chunk(text=f"c{i}", idx=i) for i in range(3)]
    raw = "Answer text.\nSources: [2], [9]"
    nums = generator.extract_citation_numbers(raw)
    assert nums == [2, 9]
    assert generator.clean_answer_text(raw) == "Answer text."
    assert [c["ref"] for c in generator.build_citations(chunks, nums)] == [2]


def test_citations_fall_back_to_all_chunks(make_chunk):
    chunks = [make_chunk(idx=i) for i in range(3)]
    assert [c["ref"] for c in generator.build_citations(chunks, [])] == [1, 2, 3]


def test_answer_prompt_forbids_unsourced_examples_and_summaries(monkeypatch, make_chunk):
    llm = FakeLLM("An answer.\nSources: [1]")
    monkeypatch.setattr(generator, "get_llm", lambda: llm)
    generator.generate_answer("What is X?", [make_chunk()])
    system_prompt = llm.calls[0][0].content
    assert generator.GROUNDING_RULE in system_prompt
    assert "examples" in generator.GROUNDING_RULE and "summary sentence" in generator.GROUNDING_RULE


# --- hallucination checker --------------------------------------------------

def test_split_and_parse_claims():
    assert hc.split_into_claims("One. Two! Three?") == ["One.", "Two!", "Three?"]
    assert hc.parse_claim_verdicts("Claim 1: SUPPORTED\nclaim 2: not supported") == {1: True, 2: False}


def test_numbered_list_markers_are_not_claims():
    # From a real eval answer: the old splitter produced the "claims" "...steps:\n\n1.",
    # "2." and "3.", which the verifier marked NOT SUPPORTED.
    answer = ("The cycle consists of three main steps:\n\n"
              "1. **Fetch** – The CPU retrieves the next instruction from memory.\n"
              "2. **Decode** – The instruction is interpreted.\n"
              "3. **Execute** – The CPU performs the operation.")
    assert hc.split_into_claims(answer) == [
        "The cycle consists of three main steps:",
        "Fetch – The CPU retrieves the next instruction from memory.",
        "Decode – The instruction is interpreted.",
        "Execute – The CPU performs the operation.",
    ]


def test_bullets_headings_and_abbreviations():
    answer = ("## Tests\n"
              "- Distribution (e.g. “John talked to the children” vs. “John talked about drugs”).\n"
              "* Substitution. It can be replaced by a pro-form.")
    assert hc.split_into_claims(answer) == [
        "Distribution (e.g. “John talked to the children” vs. “John talked about drugs”).",
        "Substitution.",
        "It can be replaced by a pro-form.",
    ]


def test_markdown_table_rows_become_claims_without_header_or_separator():
    answer = ("| Component | Meaning |\n"
              "|-----------|---------|\n"
              "| **Terminals** | Actual symbols such as id and + |\n"
              "| Non-terminals | Variables representing structure |")
    assert hc.split_into_claims(answer) == [
        "Terminals – Actual symbols such as id and +",
        "Non-terminals – Variables representing structure",
    ]


def test_check_hallucination_flags_unsupported_claim(monkeypatch, make_chunk):
    monkeypatch.setattr(hc, "get_verifier_llm", lambda: FakeLLM("Claim 1: SUPPORTED\nClaim 2: NOT SUPPORTED"))
    result = hc.check_hallucination("True fact. Made-up fact.", [make_chunk()])
    assert result["grounded"] is False
    assert result["coverage"] == 0.5


def test_check_hallucination_unknown_when_verifier_fails(monkeypatch, make_chunk):
    monkeypatch.setattr(hc, "get_verifier_llm", lambda: FakeLLM(error=RuntimeError("rate limit")))
    assert hc.check_hallucination("A claim.", [make_chunk()])["grounded"] is None


# --- query rewriter ---------------------------------------------------------

@pytest.mark.parametrize("query, expected", [
    ("explain both", True),
    ("why is it used?", True),
    ("What is register allocation?", False),
    ("Define TCP congestion control", False),
])
def test_needs_contextual_rewrite(query, expected):
    assert needs_contextual_rewrite(query, planner_topic=query) is expected


# --- QA agent ---------------------------------------------------------------

@pytest.fixture
def qa_harness(monkeypatch, make_chunk):
    """Patch everything answer_question calls; let tests choose CE scores."""
    state = {"ce": [-9.0], "reformulated": [], "generate_kwargs": []}

    def fake_retrieve(query, vector_store, user_id, k=10):
        score = state["ce"].pop(0) if len(state["ce"]) > 1 else state["ce"][0]
        return [make_chunk(rerank_score=score)]

    def fake_reformulate(q):
        state["reformulated"].append(q)
        return q + " (broader)"

    def fake_generate(**kwargs):
        state["generate_kwargs"].append(kwargs)
        return {"answer": "An answer.", "citations": [], "chunks_used": kwargs["chunks"]}

    monkeypatch.setattr(qa_agent, "retrieve", fake_retrieve)
    monkeypatch.setattr(qa_agent, "reformulate_query", fake_reformulate)
    monkeypatch.setattr(qa_agent, "generate_answer", fake_generate)
    monkeypatch.setattr(qa_agent, "check_hallucination", lambda a, c: {"grounded": True})
    monkeypatch.setattr(qa_agent, "resolve_retrieval_query", lambda user_query, conversation_context, planner_topic: planner_topic)
    return state


def test_low_confidence_triggers_reformulation(qa_harness):
    """Regression: with the old fused-score confidence this branch never ran."""
    qa_harness["ce"] = [-9.0, 7.0]  # first retrieval weak, reformulated one strong
    result = qa_agent.answer_question("register allocation", vector_store=None, user_id="u1")

    assert qa_harness["reformulated"] == ["register allocation"]
    assert result["query_reformulated"] is True
    assert result["confidence"]["level"] == "high"
    assert result["trust"]["trust"] == "high"


def test_strong_retrieval_skips_reformulation(qa_harness):
    qa_harness["ce"] = [8.0]
    result = qa_agent.answer_question("register allocation", vector_store=None, user_id="u1")
    assert qa_harness["reformulated"] == []
    assert result["query_reformulated"] is False


def test_new_question_in_existing_chat_is_not_follow_up(qa_harness):
    qa_harness["ce"] = [8.0]
    qa_agent.answer_question("What is TCP?", vector_store=None, user_id="u1",
                             conversation_context="Q: What is parsing?\nA: ...")
    qa_agent.answer_question("why is it needed?", vector_store=None, user_id="u1",
                             conversation_context="Q: What is parsing?\nA: ...")
    flags = [kw["is_follow_up"] for kw in qa_harness["generate_kwargs"]]
    assert flags == [False, True]


# --- comparator relevance gate ----------------------------------------------

def test_comparator_refuses_when_one_document_is_irrelevant(monkeypatch, make_chunk):
    def fake_scoped(vs, query, source, user_id, k=10):
        return [make_chunk(filename=source)]

    def fake_rerank(query, docs):
        score = 8.0 if docs[0].metadata["filename"] == "a.pdf" else -9.0
        for d in docs:
            d.metadata["rerank_score"] = score
        return docs

    llm = FakeLLM("should not be called")
    monkeypatch.setattr(comparator, "hybrid_search_scoped", fake_scoped)
    monkeypatch.setattr(comparator, "rerank", fake_rerank)
    monkeypatch.setattr(comparator, "get_llm", lambda: llm)

    result = comparator.compare_documents("topic", "a.pdf", "b.pdf", vector_store=None, user_id="u1")

    assert "Document B does not contain sufficient information" in result["answer"]
    assert llm.calls == []


# --- planner fallback -------------------------------------------------------

def test_classify_intent_falls_back_to_keywords(monkeypatch):
    class BrokenStructured:
        def invoke(self, messages):
            raise ValueError("bad json")

    class BrokenLLM:
        def with_structured_output(self, *a, **kw):
            return BrokenStructured()

    monkeypatch.setattr(planner, "get_llm", lambda: BrokenLLM())
    monkeypatch.setattr(planner.time, "sleep", lambda s: None)

    assert planner.classify_intent("compare chapter 1 vs chapter 2").intent == "compare"
    assert planner.classify_intent("what is a lexer").intent == "qa"
