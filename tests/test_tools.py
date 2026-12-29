import pytest

from docagent.tools import TOOL_SCHEMAS, ToolError


def test_list_open_rfis(toolbox):
    out = toolbox.run("list_rfis", {"status": "open"})
    assert "3 RFIs" in out
    for rfi in ("RFI-004", "RFI-005", "RFI-006"):
        assert rfi in out
    assert "RFI-001" not in out


def test_list_submittals_under_review(toolbox):
    out = toolbox.run("list_submittals", {"status": "under review"})
    assert "SUB-087100-01" in out and "SUB-051200-01" not in out


def test_get_document_is_case_insensitive(toolbox):
    assert "Door 214" in toolbox.run("get_document", {"doc_id": "rfi-005"})


def test_bad_inputs_raise_tool_errors(toolbox):
    with pytest.raises(ToolError):
        toolbox.run("get_document", {"doc_id": "RFI-999"})
    with pytest.raises(ToolError):
        toolbox.run("list_rfis", {"status": "pending"})
    with pytest.raises(ToolError):
        toolbox.run("search_documents", {"query": "x"})  # missing doc_type
    with pytest.raises(ToolError):
        toolbox.run("delete_everything", {})


def test_schemas_are_strict():
    for tool in TOOL_SCHEMAS:
        schema = tool["input_schema"]
        assert tool["strict"] is True
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])
