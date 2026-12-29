"""Load construction documents from Markdown files with a small front-matter header.

Each file starts with a block like:

    ---
    id: RFI-004
    type: rfi
    status: open
    ---

followed by the document body in Markdown.
"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Document:
    doc_id: str
    doc_type: str  # rfi, submittal, spec or minutes
    title: str
    body: str
    metadata: dict = field(default_factory=dict)
    path: str = ""


def parse_front_matter(text: str) -> tuple[dict, str]:
    """Split a file into (metadata, body). Metadata values are plain strings."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    metadata = {}
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            body = "\n".join(lines[i + 1 :]).strip()
            return metadata, body
        if ":" in line:
            key, value = line.split(":", 1)
            metadata[key.strip()] = value.strip()
    raise ValueError("Front matter block is not closed with '---'")


def load_document(path: Path) -> Document:
    metadata, body = parse_front_matter(path.read_text(encoding="utf-8"))
    for required in ("id", "type", "title"):
        if required not in metadata:
            raise ValueError(f"{path.name}: missing '{required}' in front matter")
    return Document(
        doc_id=metadata["id"],
        doc_type=metadata["type"],
        title=metadata["title"],
        body=body,
        metadata=metadata,
        path=str(path),
    )


def load_documents(directory: Path) -> list[Document]:
    docs = [load_document(p) for p in sorted(Path(directory).glob("*.md"))]
    ids = [d.doc_id for d in docs]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"Duplicate document ids: {sorted(duplicates)}")
    return docs
