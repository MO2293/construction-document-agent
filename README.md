# construction-document-agent

An agent that answers questions about construction project documents (RFIs, submittals, spec sections, meeting minutes). It retrieves the relevant passages, calls tools to search or check the RFI and submittal logs, and cites the document ids it used.

The 18 documents in `data/documents/` are for a made-up project (Harbourview Community Health Centre). They aren't from a real project.

## How it works

- **Documents:** Markdown files with a small header (id, type, status, ball in court, dates).
- **Chunking:** split on section headings (Question, Response, 2.1 Hinges...), with a 120-word window as a fallback for long sections. Each chunk gets its doc id, title and section prepended. The header becomes its own "Document details" chunk.
- **Retrieval:** TF-IDF vectors and cosine similarity with numpy, saved to `data/index/`. Construction questions depend on exact terms like "35 MPa", "HW-12" or "W310x39", which keyword weighting handles well, and it runs locally without downloading a model.
- **Agent:** a hand-written tool-use loop on the Claude Messages API. It runs the tools the model asks for, sends back the results, and stops when there's an answer or after 8 steps.
- **Tools:** `search_documents`, `get_document`, `list_rfis`, `list_submittals`. Status questions ("which RFIs are open?") go through the logs, since the word "open" rarely shows up in the text of an open RFI.

Citations are checked against real doc ids, so a made-up id never counts as a source.

## Evaluation

There are 20 questions in `eval/questions.json`: 15 search questions, 2 log questions, 1 draft RFI response and 2 that the documents can't answer, where the right answer is to say so. Scoring is string matching on the expected facts and sources, so a run is repeatable but strict.

| | Answers | Citations | Retrieval hit@5 |
|---|---|---|---|
| Offline baseline (no LLM) | 13/20 | 18/18 | 16/16 |
| Claude agent | 20/20 | 16/18 | 16/16 |

The baseline (`docagent/offline_agent.py`) uses keyword rules and pulls the best-matching sentences. It finds the right document every time but often quotes the wrong sentence from it, and it can't tell when the documents don't have the answer. The Claude agent got all 20 right, including the two unanswerable ones. Two of its answers left out an expected source.

## Running it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

To use an API key, copy `.env.example` to `.env` and put the key in it. The default model is `claude-opus-5-6`; change it with `DOCAGENT_MODEL`.

```bash
python -m docagent ask "What concrete strength is specified for suspended slabs?"
python -m docagent ask -v "Draft a response to RFI-005"   # -v shows tool calls
python -m docagent chat
python -m docagent eval              # writes results/eval-llm.md
python -m docagent eval --offline    # baseline, no API key needed
pytest                               # 22 tests, the agent loop uses a fake client
```

## Layout

```text
data/documents/     sample RFIs, submittals, specs, minutes
docagent/           chunking, embeddings, vector store, tools, agent, offline baseline, eval, CLI
eval/               questions.json
results/            eval reports
tests/
```

## Limitations

- Small, clean corpus. Real RFIs come as PDFs, scans and email threads.
- TF-IDF matches words, not meaning, so paraphrased questions can miss. A neural embedding model or hybrid search would fix that.
- 20 questions with string matching is enough to catch regressions, not to measure accuracy precisely.
- Drafted RFI responses are drafts. The architect or engineer still has to make the call.
- Read-only. It can't create or update RFIs.

## Next

- Neural embeddings and pgvector, with TF-IDF kept as a keyword signal
- PDF loading, and pulling logs from a construction management system's API
- A bigger eval set and an LLM grader
- A small web UI
