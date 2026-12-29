"""Command-line interface.

    python -m docagent index                 build the search index
    python -m docagent ask "question"        answer one question
    python -m docagent chat                  ask questions in a loop
    python -m docagent eval                  run the evaluation set

Add --offline to use the rule-based baseline instead of the LLM agent.
"""

import argparse
import sys

from . import config
from .documents import load_documents
from .evaluate import run_eval, write_report
from .tools import Toolbox
from .vector_store import build_index, load_or_build


def make_agent(offline: bool):
    store = load_or_build(config.DOCUMENTS_DIR, config.INDEX_DIR)
    toolbox = Toolbox(store, load_documents(config.DOCUMENTS_DIR))
    if offline:
        from .offline_agent import OfflineAgent

        return OfflineAgent(toolbox), store
    from .agent import Agent

    return Agent(toolbox), store


def print_result(result, verbose: bool) -> None:
    print(result.answer)
    if result.sources:
        print(f"\nSources: {', '.join(result.sources)}")
    if verbose:
        print("\nTool calls:")
        for call in result.tool_calls:
            print(f"  - {call.name}({call.input}){' [error]' if call.is_error else ''}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="docagent", description="Ask questions about construction documents.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("index", help="build the search index")
    ask = sub.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    chat = sub.add_parser("chat", help="ask questions in a loop")
    ev = sub.add_parser("eval", help="run the evaluation set")
    for p in (ask, chat, ev):
        p.add_argument("--offline", action="store_true", help="use the rule-based baseline (no API key needed)")
    for p in (ask, chat):
        p.add_argument("-v", "--verbose", action="store_true", help="show the tools the agent called")
    args = parser.parse_args(argv)

    if args.command == "index":
        store = build_index(config.DOCUMENTS_DIR, config.INDEX_DIR)
        print(f"Indexed {len(store.chunks)} chunks from {len({c.doc_id for c in store.chunks})} documents.")
        return 0

    try:
        agent, store = make_agent(args.offline)
        if args.command == "ask":
            print_result(agent.answer(args.question), args.verbose)
        elif args.command == "chat":
            print("Ask a question about the project documents. Press Enter on an empty line to quit.")
            while (question := input("\n> ").strip()):
                print_result(agent.answer(question), args.verbose)
        elif args.command == "eval":
            report = run_eval(agent, store, config.EVAL_FILE)
            name = "eval-offline" if args.offline else "eval-llm"
            json_path, md_path = write_report(report, config.RESULTS_DIR, name)
            for label, m in report["summary"].items():
                print(f"{label.replace('_', ' ')}: {m['correct']}/{m['total']} ({m['percent']}%)")
            print(f"\nDetails: {md_path}")
    except Exception as exc:  # show a readable message for missing credentials or network errors
        no_credentials = isinstance(exc, TypeError) and "authentication method" in str(exc)
        if no_credentials or exc.__class__.__module__.startswith("anthropic"):
            print(f"API error: {exc}\n\nSet ANTHROPIC_API_KEY (see .env.example), or run with --offline.",
                  file=sys.stderr)
            return 1
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
