from docagent.evaluate import score_answer


def test_answer_needs_every_fact_and_source():
    item = {"answerable": True, "expected_facts": [["32 mpa"], ["waterproofing admixture"]],
            "expected_sources": ["RFI-002"]}
    good = score_answer(item, "Use **32 MPa** with a crystalline waterproofing admixture [RFI-002].", ["RFI-002"])
    assert good["answer_correct"] and good["citations_correct"]
    partial = score_answer(item, "Use 32 MPa concrete.", [])
    assert not partial["answer_correct"] and partial["missing_facts"] == ["waterproofing admixture"]
    assert partial["citations_correct"] is False


def test_unanswerable_question_needs_not_found():
    item = {"answerable": False, "expected_facts": [], "expected_sources": []}
    assert score_answer(item, "I couldn't find this in the project documents.", [])["answer_correct"]
    assert not score_answer(item, "The budget is $40M.", [])["answer_correct"]


def test_alternate_wordings_count():
    item = {"answerable": True, "expected_facts": [["minus 5", "-5"]], "expected_sources": []}
    assert score_answer(item, "Allowed down to \u22125 \u00b0C.", [])["answer_correct"]
