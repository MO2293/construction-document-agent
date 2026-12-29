"""A small on-disk vector store.

It keeps a matrix of chunk vectors plus the chunk metadata, and answers
nearest-neighbour queries by cosine similarity. At this corpus size (under a
few thousand chunks) a full scan with numpy takes well under a millisecond,
so there is no approximate index. For a larger corpus the same interface
could sit in front of pgvector or Chroma.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .chunking import Chunk, chunk_documents
from .documents import load_documents
from .embeddings import TfidfEmbedder


@dataclass
class SearchHit:
    chunk: Chunk
    score: float


class VectorStore:
    def __init__(self, embedder: TfidfEmbedder, chunks: list[Chunk], vectors: np.ndarray):
        self.embedder = embedder
        self.chunks = chunks
        self.vectors = vectors

    @classmethod
    def build(cls, chunks: list[Chunk]) -> "VectorStore":
        texts = [c.text_for_embedding for c in chunks]
        embedder = TfidfEmbedder().fit(texts)
        return cls(embedder, chunks, embedder.encode(texts))

    def search(self, query: str, top_k: int = 5, doc_type: str | None = None) -> list[SearchHit]:
        query_vector = self.embedder.encode([query])[0]
        scores = self.vectors @ query_vector
        order = np.argsort(-scores)
        hits = []
        for i in order:
            chunk = self.chunks[i]
            if doc_type and chunk.doc_type != doc_type:
                continue
            if scores[i] <= 0:
                break
            hits.append(SearchHit(chunk, float(scores[i])))
            if len(hits) == top_k:
                break
        return hits

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        (directory / "chunks.json").write_text(
            json.dumps([asdict(c) for c in self.chunks], indent=1), encoding="utf-8"
        )
        (directory / "embedder.json").write_text(self.embedder.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "VectorStore":
        directory = Path(directory)
        chunks = [Chunk(**c) for c in json.loads((directory / "chunks.json").read_text("utf-8"))]
        embedder = TfidfEmbedder.from_json((directory / "embedder.json").read_text("utf-8"))
        return cls(embedder, chunks, np.load(directory / "vectors.npy"))


def build_index(documents_dir: Path, index_dir: Path, max_words: int = 120, overlap: int = 20) -> VectorStore:
    docs = load_documents(documents_dir)
    store = VectorStore.build(chunk_documents(docs, max_words, overlap))
    store.save(index_dir)
    return store


def load_or_build(documents_dir: Path, index_dir: Path) -> VectorStore:
    """Load the saved index, rebuilding it if it is missing or older than the documents."""
    index_dir = Path(index_dir)
    marker = index_dir / "vectors.npy"
    newest_doc = max((p.stat().st_mtime for p in Path(documents_dir).glob("*.md")), default=0)
    if marker.exists() and marker.stat().st_mtime >= newest_doc:
        return VectorStore.load(index_dir)
    return build_index(documents_dir, index_dir)
