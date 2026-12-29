"""The LLM agent: a tool-use loop on the Claude Messages API.

The loop is written out by hand rather than hidden behind a framework, so each
step is visible:

1. Send the question, the system prompt and the tool schemas to the model.
2. If the model asks for tools, run them locally and send back the results.
3. Repeat until the model gives a final answer, or the step limit is reached.
"""

import re
from dataclasses import dataclass, field

from . import config
from .tools import TOOL_SCHEMAS, Toolbox, ToolError

NOT_FOUND = "I couldn't find this in the project documents."

SYSTEM_PROMPT = f"""You answer questions about the documents of one construction project: RFIs, \
submittals, specification sections and meeting minutes.

Use the tools to find the relevant documents before you answer, and answer only from what they \
contain, not from general construction knowledge. Cite every fact with its document id in square \
brackets, for example [RFI-004] or [SPEC-033000]. If the documents don't answer the question, reply \
"{NOT_FOUND}" and say in one sentence what you looked for.

When asked to draft an RFI response, label it DRAFT, base it on the RFI, the specification section it \
references and any related submittals or minutes, and note that the design team has to confirm it.

Lead with the answer, then add a sentence or two of supporting detail. Keep it short."""

CITATION = re.compile(r"\[([A-Z]{2,}[A-Z0-9-]*\d)\]")


@dataclass
class ToolCall:
    name: str
    input: dict
    output: str
    is_error: bool = False


@dataclass
class AgentResult:
    question: str
    answer: str
    sources: list[str]
    tool_calls: list[ToolCall] = field(default_factory=list)
    steps: int = 0
    stop_reason: str = ""
    mode: str = "llm"


def extract_sources(answer: str, known_ids: set[str]) -> list[str]:
    """Document ids cited in the answer, in order, keeping only ids that exist."""
    seen = []
    for doc_id in CITATION.findall(answer):
        if doc_id in known_ids and doc_id not in seen:
            seen.append(doc_id)
    return seen


class Agent:
    def __init__(self, toolbox: Toolbox, client=None, model: str = config.MODEL, effort: str = config.EFFORT,
                 max_steps: int = config.MAX_AGENT_STEPS):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY or an `ant auth login` profile
        self.client = client
        self.toolbox = toolbox
        self.model = model
        self.effort = effort
        self.max_steps = max_steps

    def _call_model(self, messages: list) -> object:
        return self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=TOOL_SCHEMAS,
            messages=messages,
            output_config={"effort": self.effort},
            # If the model declines a request, the API retries it on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )

    def answer(self, question: str) -> AgentResult:
        messages = [{"role": "user", "content": question}]
        tool_calls: list[ToolCall] = []
        schema_retries = 0

        for step in range(1, self.max_steps + 1):
            response = self._call_model(messages)

            if response.stop_reason == "schema_enforcement_failed" and schema_retries < 1:
                # The model produced tool input that broke the schema; discard and ask again.
                schema_retries += 1
                continue

            if response.stop_reason != "tool_use":
                return self._finish(question, response, tool_calls, step)

            messages.append({"role": "assistant", "content": response.content})
            results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                try:
                    output, is_error = self.toolbox.run(block.name, block.input), False
                except ToolError as exc:
                    output, is_error = f"Error: {exc}", True
                tool_calls.append(ToolCall(block.name, dict(block.input), output, is_error))
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": output,
                                "is_error": is_error})
            # All results for one turn go back in a single message.
            messages.append({"role": "user", "content": results})

        return AgentResult(question, "Stopped: the agent reached its step limit without a final answer.",
                           [], tool_calls, self.max_steps, "step_limit")

    def _finish(self, question: str, response, tool_calls: list[ToolCall], step: int) -> AgentResult:
        if response.stop_reason == "refusal":
            text = "The model declined to answer this request."
        else:
            text = "\n".join(b.text for b in response.content if b.type == "text").strip()
            if response.stop_reason == "max_tokens":
                text += "\n\n(Answer cut off at the output limit.)"
        sources = extract_sources(text, set(self.toolbox.documents))
        return AgentResult(question, text, sources, tool_calls, step, response.stop_reason)
