"""Turn text into vectors.

The default embedder is TF-IDF: each chunk becomes a vector of word weights,
where words that are frequent in a chunk but rare across the corpus get the
highest weight. It runs locally with numpy, needs no model download, and works
well on construction documents, which are full of exact terms (MPa, RSI,
HW-12, W310x39) that matter more than paraphrase.

Anything with the same two methods (fit, encode) can replace it, for example
a neural embedding model, without changing the vector store or the agent.
"""

import json
import math
import re
from collections import Counter

import numpy as np

TOKEN = re.compile(r"[a-z0-9]+(?:[-/.][a-z0-9]+)*")

STOPWORDS = set(
    """a an and are as at be been but by can could do does for from has have how
    if in into is it its may must no not of on or shall should so such than that the
    their then there these this to was were what when where which who will with would
    please confirm""".split()
)


def normalize(word: str) -> str:
    """Very light stemming: drop a plural 's' so 'cylinders' matches 'cylinder'."""
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    tokens = []
    for raw in TOKEN.findall(text.lower()):
        parts = re.split(r"[-/.]", raw)
        candidates = [raw] + parts if len(parts) > 1 else [raw]
        for token in candidates:
            if token and token not in STOPWORDS:
                tokens.append(normalize(token))
    return tokens


class TfidfEmbedder:
    def __init__(self) -> None:
        self.vocabulary: dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0)

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        doc_freq: Counter = Counter()
        for text in texts:
            doc_freq.update(set(tokenize(text)))
        self.vocabulary = {term: i for i, term in enumerate(sorted(doc_freq))}
        n = len(texts)
        self.idf = np.array(
            [math.log((1 + n) / (1 + doc_freq[t])) + 1 for t in sorted(doc_freq)]
        )
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return one L2-normalized row per text, so a dot product is cosine similarity."""
        matrix = np.zeros((len(texts), len(self.vocabulary)))
        for row, text in enumerate(texts):
            for term, count in Counter(tokenize(text)).items():
                col = self.vocabulary.get(term)
                if col is not None:
                    matrix[row, col] = (1 + math.log(count)) * self.idf[col]
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    def to_json(self) -> str:
        return json.dumps({"vocabulary": self.vocabulary, "idf": self.idf.tolist()})

    @classmethod
    def from_json(cls, data: str) -> "TfidfEmbedder":
        loaded = json.loads(data)
        embedder = cls()
        embedder.vocabulary = loaded["vocabulary"]
        embedder.idf = np.array(loaded["idf"])
        return embedder
