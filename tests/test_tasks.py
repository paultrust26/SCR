"""Checks of the scoring rules (Appendix B); no downloads."""

import json

from scr.tasks import entity_f1, gsm_score, ifeval_check, lenient_match, score_task


def test_lenient_match_needs_a_complete_word_sequence():
    assert lenient_match(["The code is C123."], ["C123"]) == 1
    assert lenient_match(["C1234"], ["C123"]) == 0
    assert lenient_match(["Paris, France"], ["paris"]) == 1


def test_entity_f1_pools_over_keys():
    gold = json.dumps({"K1": ["Ann"], "K2": ["Acme", "Rome"]})
    assert entity_f1([gold], [gold]) == 1
    assert entity_f1(['{"K1": ["Ann"], "K2": ["Acme"]}'], [gold]) == 2 * 2 / (2 * 2 + 1)
    assert entity_f1(["not json"], [gold]) == 0


def test_score_strips_the_end_marker_and_trailing_text():
    gold = json.dumps({"K1": ["Ann"]})
    assert score_task("ner", ['{"K1": ["Ann"]}<|im_end|>'], [gold]) == 1
    assert score_task("ner", ['{"K1": ["Ann"]} and then more text {"K1": []}'], [gold]) == 1
    assert score_task("intent", ["C555<|im_end|>"], ["C555"]) == 1


def test_ifeval_checks():
    assert ifeval_check("change_case:english_lowercase", {}, "all lower") is True
    assert ifeval_check("punctuation:no_comma", {}, "a, b") is False
    assert ifeval_check("length_constraints:number_words", {"relation": "less than", "num_words": 3}, "two words")
    assert ifeval_check("unsupported:instruction", {}, "x") is None


def test_gsm_uses_the_last_number():
    items = [{"answer": "steps #### 1,234"}]
    assert gsm_score(["First 12, then 1234."], items) == 1
    assert gsm_score(["1234 then 12"], items) == 0
