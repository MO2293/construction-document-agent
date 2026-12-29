"""The tools the agent can call.

Each tool has a JSON schema (sent to the model) and a Python function (run
locally). Tools return plain text, formatted so the model can quote document
ids as sources.
"""

import json

from .documents import Document
from .vector_store import VectorStore

DOC_TYPES = ["any", "rfi", "submittal", "spec", "minutes"]
RFI_STATUSES = ["open", "answered", "closed", "all"]
SUBMITTAL_STATUSES = ["under review", "approved", "approved as noted", "revise and resubmit", "all"]

TOOL_SCHEMAS = [
    {
        "name": "search_documents",
        "description": (
            "Search the project documents (RFIs, submittals, specification sections and "
            "meeting minutes) and return the most relevant passages with their document ids. "
            "Use this for any question about requirements, answers, dates or decisions."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for, in plain words."},
                "doc_type": {
                    "type": "string",
                    "enum": DOC_TYPES,
                    "description": "Limit the search to one kind of document, or 'any'.",
                },
            },
            "required": ["query", "doc_type"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_document",
        "description": "Return the full text of one document by its id, for example RFI-005 or SPEC-087100.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"doc_id": {"type": "string", "description": "The document id."}},
            "required": ["doc_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_rfis",
        "description": (
            "List RFIs from the RFI log with their status, ball in court and due date. "
            "Use this for questions about which RFIs are open, overdue or waiting on someone."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"status": {"type": "string", "enum": RFI_STATUSES}},
            "required": ["status"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_submittals",
        "description": "List submittals from the submittal log with their status, reviewer and dates.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"status": {"type": "string", "enum": SUBMITTAL_STATUSES}},
            "required": ["status"],
            "additionalProperties": False,
        },
    },
]


class ToolError(Exception):
    """Raised for bad tool input; the message is returned to the model."""


class Toolbox:
    def __init__(self, store: VectorStore, documents: list[Document], top_k: int = 5):
        self.store = store
        self.documents = {d.doc_id.upper(): d for d in documents}
        self.top_k = top_k

    # --- tools -----------------------------------------------------------

    def search_documents(self, query: str, doc_type: str = "any") -> str:
        if not query.strip():
            raise ToolError("query must not be empty")
        if doc_type not in DOC_TYPES:
            raise ToolError(f"doc_type must be one of {DOC_TYPES}")
        hits = self.store.search(query, self.top_k, None if doc_type == "any" else doc_type)
        if not hits:
            return "No matching passages."
        blocks = []
        for hit in hits:
            c = hit.chunk
            blocks.append(f"[{c.doc_id}] {c.title} | {c.section} (score {hit.score:.2f})\n{c.text}")
        return "\n\n".join(blocks)

    def get_document(self, doc_id: str) -> str:
        doc = self.documents.get(doc_id.strip().upper())
        if doc is None:
            raise ToolError(f"No document with id {doc_id!r}. Known ids: {', '.join(sorted(self.documents))}")
        header = "\n".join(f"{k}: {v}" for k, v in doc.metadata.items())
        return f"{header}\n\n{doc.body}"

    def list_rfis(self, status: str = "all") -> str:
        return self._list_log("rfi", status, RFI_STATUSES, ["status", "ball_in_court", "date_issued", "date_due"])

    def list_submittals(self, status: str = "all") -> str:
        return self._list_log(
            "submittal", status, SUBMITTAL_STATUSES, ["status", "reviewer", "date_submitted", "date_returned", "date_due"]
        )

    # --- helpers ---------------------------------------------------------

    def _list_log(self, doc_type: str, status: str, allowed: list[str], fields: list[str]) -> str:
        if status not in allowed:
            raise ToolError(f"status must be one of {allowed}")
        rows = []
        for doc in sorted(self.documents.values(), key=lambda d: d.doc_id):
            if doc.doc_type != doc_type:
                continue
            if status != "all" and doc.metadata.get("status") != status:
                continue
            details = ", ".join(f"{f.replace('_', ' ')}: {doc.metadata[f]}" for f in fields if f in doc.metadata)
            rows.append(f"[{doc.doc_id}] {doc.title} | {details}")
        label = "RFIs" if doc_type == "rfi" else "submittals"
        if not rows:
            return f"No {label} with status '{status}'."
        return f"{len(rows)} {label} with status '{status}':\n" + "\n".join(rows)

    def run(self, name: str, tool_input: dict) -> str:
        """Run a tool by name. Raises ToolError for unknown tools or bad input."""
        handlers = {
            "search_documents": self.search_documents,
            "get_document": self.get_document,
            "list_rfis": self.list_rfis,
            "list_submittals": self.list_submittals,
        }
        handler = handlers.get(name)
        if handler is None:
            raise ToolError(f"Unknown tool {name!r}")
        if not isinstance(tool_input, dict):
            raise ToolError("Tool input must be a JSON object")
        schema = next(t for t in TOOL_SCHEMAS if t["name"] == name)["input_schema"]
        missing = [k for k in schema["required"] if k not in tool_input]
        extra = [k for k in tool_input if k not in schema["properties"]]
        if missing or extra:
            raise ToolError(f"Bad input for {name}: missing {missing}, unexpected {extra}; got {json.dumps(tool_input)}")
        return handler(**tool_input)
