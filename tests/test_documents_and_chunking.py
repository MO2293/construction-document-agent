from docagent.chunking import chunk_document, window
from docagent.documents import Document, parse_front_matter


def test_parse_front_matter():
    meta, body = parse_front_matter("---\nid: RFI-001\ntype: rfi\n---\n\n# Title\n\nText")
    assert meta == {"id": "RFI-001", "type": "rfi"}
    assert body.startswith("# Title")


def test_all_documents_load(documents):
    assert len(documents) == 18
    assert {d.doc_type for d in documents} == {"rfi", "submittal", "spec", "minutes"}


def test_chunks_follow_sections():
    doc = Document("RFI-999", "rfi", "Test", "# RFI-999\n\n## Question\n\nWhy?\n\n## Response\n\nBecause.",
                   {"id": "RFI-999", "type": "rfi", "title": "Test", "status": "open"})
    chunks = chunk_document(doc)
    assert [c.section for c in chunks] == ["Document details", "Question", "Response"]
    assert "Status: open." in chunks[0].text
    assert chunks[0].text_for_embedding.startswith("RFI-999 Test")


def test_window_overlaps_long_text():
    words = [str(i) for i in range(250)]
    pieces = window(words, 120, 20)
    assert len(pieces) == 3
    assert pieces[1][0] == "100"  # 20-word overlap with the first piece
    assert pieces[-1][-1] == "249"
