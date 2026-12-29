"""Split documents into chunks for retrieval.

Construction documents are already organized into numbered sections
(1.2 Submittals, Question, Response...), so the chunker splits on Markdown
headings first and only falls back to a word window when a section is long.
Every chunk carries a short header with the document id, title and section,
so a chunk still makes sense on its own when it is retrieved.
"""

import re
from dataclasses import dataclass

from .documents import Document

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_type: str
    title: str
    section: str
    text: str  # section text only

    @property
    def text_for_embedding(self) -> str:
        return f"{self.doc_id} {self.title}. {self.section}. {self.text}"


def split_sections(body: str) -> list[tuple[str, str]]:
    """Return (heading, text) pairs. Text before the first sub-heading is 'Overview'."""
    sections: list[tuple[str, list[str]]] = [("Overview", [])]
    for line in body.splitlines():
        match = HEADING.match(line)
        if match and len(match.group(1)) >= 2:
            sections.append((match.group(2).strip(), []))
        elif match:  # top-level title line; already in the chunk header
            continue
        else:
            sections[-1][1].append(line)
    result = []
    for heading, lines in sections:
        text = "\n".join(lines).strip()
        if text:
            result.append((heading, text))
    return result


def window(words: list[str], size: int, overlap: int) -> list[list[str]]:
    if len(words) <= size:
        return [words]
    step = size - overlap
    pieces = []
    for start in range(0, len(words), step):
        pieces.append(words[start : start + size])
        if start + size >= len(words):
            break
    return pieces


def details_text(doc: Document) -> str:
    """Turn front-matter fields (status, ball in court, dates...) into a sentence list."""
    skip = {"id", "type", "title"}
    parts = []
    for key, value in doc.metadata.items():
        if key not in skip:
            parts.append(f"{key.replace('_', ' ').capitalize()}: {value}.")
    return " ".join(parts)


def chunk_document(doc: Document, max_words: int = 120, overlap: int = 20) -> list[Chunk]:
    chunks = []
    sections = split_sections(doc.body)
    details = details_text(doc)
    if details:
        sections.insert(0, ("Document details", details))
    for heading, text in sections:
        pieces = window(text.split(), max_words, overlap)
        for n, piece in enumerate(pieces):
            # Keep the original line breaks (lists, clauses) when the section fits in one chunk.
            chunk_text = text if len(pieces) == 1 else " ".join(piece)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{len(chunks)}",
                    doc_id=doc.doc_id,
                    doc_type=doc.doc_type,
                    title=doc.title,
                    section=heading if n == 0 else f"{heading} (cont.)",
                    text=chunk_text,
                )
            )
    return chunks


def chunk_documents(docs: list[Document], max_words: int = 120, overlap: int = 20) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, max_words, overlap)]
