"""Score the agent against the evaluation set in eval/questions.json.

Three measurements per question:

- retrieval hit: for search questions, did one of the expected source documents
  appear in the top 5 search results for the raw question? This measures the
  retriever on its own, without the model.
- answer correct: does the answer contain every expected fact (any accepted
  wording counts)? For questions the documents can't answer, the answer is
  correct only if it says so instead of guessing.
- citations correct: does the answer cite every expected source document?

Scoring is deterministic string matching, so a run can be repeated and compared
with the previous one. It is strict: an answer that is right but phrased in a
way no accepted wording covers is counted wrong, so failures are worth reading.
"""

import json
import re
import time
from dataclasses import asdict
from pathlib import Path

from .agent import NOT_FOUND

NOT_FOUND_PHRASES = [NOT_FOUND.lower(), "couldn't find", "could not find", "not in the project documents",
                     "documents don't", "documents do not", "no information"]
LIST_QUESTIONS = re.compile(r"\b(which|list)\b.*\b(rfis|submittals)\b", re.IGNORECASE)


def normalize(text: str) -> str:
    text = text.lower().replace("\u2212", "-").replace("\u2013", "-").replace("\u00a0", " ")
    text = re.sub(r"\*\*|`", "", text)  # drop Markdown bold and code marks
    return re.sub(r"\s+", " ", text)


def score_answer(item: dict, answer: str, sources: list[str]) -> dict:
    text = normalize(answer)
    said_not_found = any(p in text for p in NOT_FOUND_PHRASES)
    if not item["answerable"]:
        return {"answer_correct": said_not_found, "missing_facts": [], "citations_correct": None}
    missing = [alts[0] for alts in item["expected_facts"] if not any(a in text for a in alts)]
    cited = all(s in sources for s in item["expected_sources"])
    return {"answer_correct": not missing and not said_not_found, "missing_facts": missing,
            "citations_correct": cited}


def retrieval_hit(store, item: dict, k: int = 5) -> bool | None:
    """None when the question is answered from a log listing rather than search."""
    if not item["answerable"] or LIST_QUESTIONS.search(item["question"]):
        return None
    top_docs = {h.chunk.doc_id for h in store.search(item["question"], top_k=k)}
    return any(s in top_docs for s in item["expected_sources"])


def run_eval(agent, store, questions_path: Path) -> dict:
    items = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    rows = []
    for item in items:
        started = time.perf_counter()
        result = agent.answer(item["question"])
        elapsed = time.perf_counter() - started
        scores = score_answer(item, result.answer, result.sources)
        rows.append({
            "id": item["id"],
            "question": item["question"],
            "answer": result.answer,
            "sources": result.sources,
            "tools_used": [c.name for c in result.tool_calls],
            "retrieval_hit": retrieval_hit(store, item),
            "seconds": round(elapsed, 2),
            **scores,
        })

    def rate(key: str) -> dict:
        values = [r[key] for r in rows if r[key] is not None]
        return {"correct": sum(values), "total": len(values),
                "percent": round(100 * sum(values) / len(values), 1) if values else None}

    return {
        "mode": getattr(agent, "model", None) or "offline baseline",
        "summary": {"answer_accuracy": rate("answer_correct"),
                    "citation_accuracy": rate("citations_correct"),
                    "retrieval_hit_at_5": rate("retrieval_hit")},
        "results": rows,
    }


def write_report(report: dict, out_dir: Path, name: str) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{name}.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    s = report["summary"]
    lines = [f"# Evaluation: {report['mode']}", "",
             "| Metric | Score |", "|---|---|"]
    for label, key in [("Answer accuracy", "answer_accuracy"), ("Citation accuracy", "citation_accuracy"),
                       ("Retrieval hit@5", "retrieval_hit_at_5")]:
        m = s[key]
        lines.append(f"| {label} | {m['correct']}/{m['total']} ({m['percent']}%) |")
    lines += ["", "| # | Question | Correct | Missing facts | Sources cited |", "|---|---|---|---|---|"]
    for r in report["results"]:
        mark = "yes" if r["answer_correct"] else "no"
        lines.append(f"| {r['id']} | {r['question']} | {mark} | {', '.join(r['missing_facts'])} | "
                     f"{', '.join(r['sources'])} |")
    md_path = out_dir / f"{name}.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path
