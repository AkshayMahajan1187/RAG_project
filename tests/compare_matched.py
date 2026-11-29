"""
Re-summarize tests/eval_comparison_results.json on ONLY the questions that every
variant answered, so the comparison table is like-for-like.

Why: variants can end up with different question counts (e.g. one variant
re-run on the full benchmark after a rate-limit cut-off while the others stayed
on a 30-question subset). Comparing averages over different question sets is
not a fair comparison.

Usage:
    python tests/compare_matched.py
    python tests/compare_matched.py path/to/eval_comparison_results.json

Needs no API key and makes no LLM calls.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List

DEFAULT_PATH = Path(__file__).parent / "eval_comparison_results.json"


def summarize(variant_name: str, results: List[Dict]) -> Dict:
    # Same maths as run_pipeline_eval.summarize, kept dependency-free on purpose.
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
        "answer_accuracy_pct": pct("accuracy_score"),
        "faithfulness_grounded_pct": pct("faithfulness_grounded"),
        "context_precision_mrr": avg("mrr"),
        "recall@1_pct": pct("recall@1"),
        "recall@3_pct": pct("recall@3"),
        "recall@5_pct": pct("recall@5"),
        "avg_latency_seconds": avg("latency_seconds"),
    }


def matched_summaries(detailed: Dict[str, List[Dict]]) -> List[Dict]:
    shared_ids = set.intersection(*(set(r["id"] for r in rows) for rows in detailed.values()))
    return [
        summarize(name, [r for r in rows if r["id"] in shared_ids])
        for name, rows in detailed.items()
    ]


def main(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    detailed = data["detailed_results"]
    counts = {name: len(rows) for name, rows in detailed.items()}
    print("Questions per variant in file:", counts)

    summaries = matched_summaries(detailed)
    print(f"\nLike-for-like on {summaries[0]['n_questions']} shared questions:\n")
    header = f"{'Variant':<18}{'Acc%':>7}{'Faith%':>8}{'MRR':>7}{'R@1%':>7}{'R@3%':>7}{'R@5%':>7}{'Lat(s)':>8}"
    print(header)
    print("-" * len(header))
    for s in summaries:
        print(f"{s['variant']:<18}{s['answer_accuracy_pct']:>7}{s['faithfulness_grounded_pct']:>8}"
              f"{s['context_precision_mrr']:>7}{s['recall@1_pct']:>7}{s['recall@3_pct']:>7}"
              f"{s['recall@5_pct']:>7}{s['avg_latency_seconds']:>8}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH)
