"""Tests for the tool-use loop, using a fake client in place of the API."""

from types import SimpleNamespace

from docagent.agent import Agent, extract_sources


def text(t):
    return SimpleNamespace(type="text", text=t)


def tool_use(id_, name, input_):
    return SimpleNamespace(type="tool_use", id=id_, name=name, input=input_)


class FakeClient:
    """Returns scripted responses and records every request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.responses.pop(0)


def test_agent_runs_tools_and_returns_cited_answer(toolbox):
    client = FakeClient([
        SimpleNamespace(stop_reason="tool_use", content=[
            text("Checking the RFI log."),
            tool_use("t1", "list_rfis", {"status": "open"}),
            tool_use("t2", "search_documents", {"query": "parapet insulation", "doc_type": "rfi"}),
        ]),
        SimpleNamespace(stop_reason="end_turn", content=[
            text("Three RFIs are open: [RFI-004], [RFI-005] and [RFI-006]. [RFI-999] is not real."),
        ]),
    ])
    result = Agent(toolbox, client=client).answer("Which RFIs are open?")

    assert result.sources == ["RFI-004", "RFI-005", "RFI-006"]
    assert [c.name for c in result.tool_calls] == ["list_rfis", "search_documents"]
    assert result.steps == 2
    # Both tool results go back in one user message, matched to their tool_use ids.
    second = client.requests[1]["messages"]
    assert second[-1]["role"] == "user"
    assert [r["tool_use_id"] for r in second[-1]["content"]] == ["t1", "t2"]
    assert "RFI-004" in second[-1]["content"][0]["content"]


def test_tool_errors_are_returned_to_the_model(toolbox):
    client = FakeClient([
        SimpleNamespace(stop_reason="tool_use", content=[tool_use("t1", "get_document", {"doc_id": "RFI-404"})]),
        SimpleNamespace(stop_reason="end_turn", content=[text("I couldn't find this in the project documents.")]),
    ])
    result = Agent(toolbox, client=client).answer("What does RFI-404 say?")
    result_block = client.requests[1]["messages"][-1]["content"][0]
    assert result_block["is_error"] is True
    assert result.tool_calls[0].is_error


def test_step_limit_stops_a_looping_agent(toolbox):
    looping = SimpleNamespace(stop_reason="tool_use",
                              content=[tool_use("t", "list_rfis", {"status": "all"})])
    client = FakeClient([looping] * 3)
    result = Agent(toolbox, client=client, max_steps=3).answer("Loop forever")
    assert result.stop_reason == "step_limit"
    assert len(client.requests) == 3


def test_refusal_is_reported(toolbox):
    client = FakeClient([SimpleNamespace(stop_reason="refusal", content=[])])
    result = Agent(toolbox, client=client).answer("Anything")
    assert "declined" in result.answer


def test_schema_failure_is_retried_once(toolbox):
    client = FakeClient([
        SimpleNamespace(stop_reason="schema_enforcement_failed", content=[]),
        SimpleNamespace(stop_reason="end_turn", content=[text("Finish 626 [SPEC-087100].")]),
    ])
    result = Agent(toolbox, client=client).answer("What finish?")
    assert result.sources == ["SPEC-087100"]
    assert len(client.requests) == 2


def test_extract_sources_ignores_unknown_ids():
    assert extract_sources("[RFI-001] and [RFI-001] and [FOO-1]", {"RFI-001"}) == ["RFI-001"]
