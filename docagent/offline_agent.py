"""A rule-based baseline that uses the same tools without a language model.

It picks a tool with simple keyword rules, then builds an extractive answer
from the best-matching sentences. It exists for two reasons: it lets the CLI,
tests and evaluation run with no API key, and it gives a baseline score to
compare the LLM agent against.
"""

import re

from .agent import NOT_FOUND, AgentResult, ToolCall, extract_sources
from .embeddings import tokenize
from .tools import Toolbox

DOC_ID = re.compile(r"\b(RFI-\d{3}|SUB-\d{6}-\d{2}|SPEC-\d{6}|MIN-OAC-\d+)\b", re.IGNORECASE)
MIN_SCORE = 0.15  # below this, treat the question as not covered by the documents


class OfflineAgent:
    def __init__(self, toolbox: Toolbox):
        self.toolbox = toolbox

    def answer(self, question: str) -> AgentResult:
        q = question.lower()
        calls: list[ToolCall] = []

        def call(name: str, **kwargs) -> str:
            output = self.toolbox.run(name, kwargs)
            calls.append(ToolCall(name, kwargs, output))
            return output

        if re.search(r"\brfis?\b", q) and re.search(r"\b(open|outstanding|unanswered|overdue)\b", q):
            text = call("list_rfis", status="open")
        elif "submittal" in q and re.search(r"under review|pending|waiting", q):
            text = call("list_submittals", status="under review")
        elif "draft" in q and DOC_ID.search(question):
            text = self._draft(DOC_ID.search(question).group(1).upper(), call)
        else:
            text = self._extract(question, call)

        sources = extract_sources(text, set(self.toolbox.documents))
        return AgentResult(question, text, sources, calls, len(calls), "end_turn", mode="offline")

    def _extract(self, question: str, call) -> str:
        mentioned = DOC_ID.search(question)
        call("search_documents", query=question, doc_type="any")  # recorded for the trace
        hits = self.toolbox.store.search(question, top_k=5)
        if mentioned:
            hits = [h for h in hits if h.chunk.doc_id == mentioned.group(1).upper()] or hits
        if not hits or hits[0].score < MIN_SCORE:
            return NOT_FOUND

        embedder = self.toolbox.store.embedder
        query_terms = set(tokenize(question))
        candidates = []
        for rank, hit in enumerate(hits[:3]):
            for sentence in (x.lstrip("- ").strip() for x in re.split(r"(?<=[.!?])\s+|\n+", hit.chunk.text)):
                terms = set(tokenize(sentence)) & query_terms
                weight = sum(embedder.idf[embedder.vocabulary[t]] for t in terms if t in embedder.vocabulary)
                candidates.append((weight * hit.score / (1 + 0.3 * rank), sentence, hit.chunk.doc_id))
        candidates.sort(key=lambda c: -c[0])
        best = [c for c in candidates[:2] if c[0] > 0]
        if not best:
            return NOT_FOUND
        return " ".join(f"{sentence} [{doc_id}]" for _, sentence, doc_id in best)

    def _draft(self, rfi_id: str, call) -> str:
        rfi = call("get_document", doc_id=rfi_id)
        section = re.search(r"spec_section: ([\d ]+)", rfi)
        spec_id = f"SPEC-{section.group(1).replace(' ', '')}" if section else None
        question = re.search(r"## Question\s+(.*?)\n\n", rfi + "\n\n", re.S)
        lines = [f"DRAFT response to {rfi_id} for the design team to confirm.",
                 f"Question: {question.group(1).strip() if question else 'see RFI'} [{rfi_id}]"]
        if spec_id and spec_id in self.toolbox.documents:
            hits = self.toolbox.store.search(question.group(1) if question else rfi_id, 2, "spec")
            for hit in hits:
                lines.append(f"Relevant requirement: {hit.chunk.text} [{hit.chunk.doc_id}]")
        return "\n".join(lines)
