from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from typing import List
import re
from config import GROQ_API_KEY, VERIFIER_LLM_MODEL
from core.agents.generator import build_context

_verifier_llm = None


def get_verifier_llm() -> ChatGroq:
    global _verifier_llm
    if _verifier_llm is None:
        _verifier_llm = ChatGroq(
            api_key=GROQ_API_KEY,
            model=VERIFIER_LLM_MODEL,
            temperature=0  # judge should be consistent, not creative
        )
    return _verifier_llm


# Bump when split_into_claims changes, so the eval runner doesn't mix
# faithfulness scores from the old and new splitter.
CLAIM_SPLITTER_VERSION = 2

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_HEADING = re.compile(r"^#{1,6}\s")
_LIST_MARKER = re.compile(r"^(?:>\s*|[-*+•]\s+|\d+[.)]\s+)")
_TABLE_SEPARATOR = re.compile(r"^\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?$")
_HAS_WORD = re.compile(r"[^\W\d_]{2,}")  # at least one word of 2+ letters
# A sentence ending in one of these is not really finished ("A vs. B").
_ABBREVIATIONS = ("e.g.", "i.e.", "vs.", "etc.", "cf.", "approx.", "fig.", "no.", "dr.", "mr.", "mrs.")


def _sentences(line: str) -> List[str]:
    merged: List[str] = []
    for part in _SENTENCE_END.split(line):
        if merged and merged[-1].lower().endswith(_ABBREVIATIONS):
            merged[-1] += " " + part
        else:
            merged.append(part)
    return merged


def split_into_claims(answer: str) -> List[str]:
    """
    Split an answer into checkable claims, one sentence each.

    Answers are usually markdown, so this works line by line: list markers,
    headings and table pipes are removed first. Splitting the raw text on
    '. ' turned "1. **Fetch** ..." into a separate "claim" that was just "1."
    (or "...three steps:\\n\\n1."), which the verifier can't find in the
    source and marks NOT SUPPORTED, flagging correct answers as hallucinated.
    """
    lines = [line.strip() for line in answer.strip().splitlines()]
    claims = []
    for i, line in enumerate(lines):
        if not line or _TABLE_SEPARATOR.match(line) or _HEADING.match(line):
            continue  # headings are titles, not checkable claims
        if line.startswith("|"):
            following = next((l for l in lines[i + 1:] if l), "")
            if _TABLE_SEPARATOR.match(following):
                continue  # header row ("| Component | Meaning |"), not a claim
            line = " – ".join(cell.strip() for cell in line.strip("|").split("|") if cell.strip())
        line = _LIST_MARKER.sub("", line).replace("**", "")
        for sentence in _sentences(line):
            sentence = sentence.strip()
            if _HAS_WORD.search(sentence):
                claims.append(sentence)
    return claims


def parse_claim_verdicts(raw_output: str) -> dict:
    pattern = re.compile(r"Claim\s*(\d+):\s*(SUPPORTED|NOT SUPPORTED)", re.IGNORECASE)
    matches = pattern.findall(raw_output)
    return {int(num): verdict.upper() == "SUPPORTED" for num, verdict in matches}


def check_hallucination(answer: str, chunks: List[Document]) -> dict:
    if not chunks:
        return {
            "grounded": None,
            "coverage": 0.0,
            "claims": [],
            "reason": "No source chunks were provided to verify against."
        }

    claims = split_into_claims(answer)

    if not claims:
        return {
            "grounded": None,
            "coverage": 0.0,
            "claims": [],
            "reason": "Answer had no checkable claims."
        }

    context = build_context(chunks)
    numbered_claims = "\n".join(f"{i+1}. {c}" for i, c in enumerate(claims))

    system_message = SystemMessage(content=(
        "You are a strict fact-checker. You will be shown source text and a list of "
        "numbered claims that supposedly came from that source text. For EACH claim, "
        "decide if it is directly supported by the source text. Do not use any outside "
        "knowledge of your own — only judge based on the source text given. "
        "Respond with one line per claim, in exactly this format:\n"
        "Claim 1: SUPPORTED or NOT SUPPORTED\n"
        "Claim 2: SUPPORTED or NOT SUPPORTED\n"
        "(and so on for every claim, in order, with no extra commentary)"
    ))

    human_message = HumanMessage(content=f"""Source text:
{context}

Claims to check:
{numbered_claims}""")

    llm = get_verifier_llm()

    try:
        response = llm.invoke([system_message, human_message])
        raw_output = response.content
    except Exception as e:
        return {
            "grounded": None,
            "coverage": 0.0,
            "claims": [],
            "reason": f"Could not run hallucination check: {e}"
        }

    verdicts = parse_claim_verdicts(raw_output)

    claim_results = []
    for i, claim in enumerate(claims, start=1):
        claim_results.append({"claim": claim, "supported": verdicts.get(i)})

    judged = [c for c in claim_results if c["supported"] is not None]
    supported_count = sum(1 for c in judged if c["supported"])
    coverage = round(supported_count / len(judged), 2) if judged else 0.0
    unsupported = [c["claim"] for c in claim_results if c["supported"] is False]

    if not judged:
        grounded = None
        reason = "Could not parse the verifier's response into per-claim verdicts."
    elif unsupported:
        grounded = False
        reason = f"{len(unsupported)} of {len(judged)} claim(s) not supported, e.g.: \"{unsupported[0]}\""
    else:
        grounded = True
        reason = f"All {len(judged)} claim(s) are supported by the source text."

    return {
        "grounded": grounded,
        "coverage": coverage,
        "claims": claim_results,
        "reason": reason
    }