from docagent.embeddings import tokenize
from docagent.vector_store import VectorStore


def test_tokenize_keeps_document_ids_and_parts():
    tokens = tokenize("See RFI-006 for the W310x39 beam")
    assert "rfi-006" in tokens and "rfi" in tokens and "006" in tokens
    assert "w310x39" in tokens
    assert "the" not in tokens


def test_search_finds_expected_documents(store):
    assert store.search("How many hinges on a tall door?", 3)[0].chunk.doc_id == "SPEC-087100"
    assert store.search("embed plate EP-2 canopy", 3)[0].chunk.doc_id == "RFI-003"


def test_search_filters_by_type(store):
    hits = store.search("concrete strength", 5, doc_type="rfi")
    assert hits and all(h.chunk.doc_type == "rfi" for h in hits)


def test_index_round_trip(store, tmp_path):
    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    query = "cold weather concrete protection"
    assert [h.chunk.chunk_id for h in loaded.search(query)] == [h.chunk.chunk_id for h in store.search(query)]
