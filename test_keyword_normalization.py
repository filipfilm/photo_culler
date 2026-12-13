from keyword_normalization import normalize_keywords
from vision import _clean_keywords

def test_aliases_and_deduplication():
    assert normalize_keywords(["Boy", "CHILD", "children", "outdoor", "outdoors", "ice_cream", "ice-cream", "icecream"]) == ["children", "outdoors", "ice cream"]

def test_supported_literal_phrase():
    assert normalize_keywords(["hand", "holding", "walk", "adult", "people", "background"], "Two adults are holding hands.") == ["holding hands", "walking", "adults"]

def test_no_speculative_phrase():
    assert normalize_keywords(["trees", "park"], "A photograph of a splash pad.") == ["trees", "park"]

def test_preserve_meaning_and_unknown_terms():
    assert normalize_keywords(["man", "woman", "adult", "water play", "playground", "glass", "seawall", "glasses"]) == ["men", "women", "adults", "water play", "playground", "glass", "seawall", "glasses"]

def test_idempotence_and_limit():
    tags=["child", "toy", "truck", "outdoors", "log"]
    desc="A child holds a toy fire truck."
    first=normalize_keywords(tags, desc, limit=4)
    assert first==normalize_keywords(first, desc, limit=4)
    assert len(first)==4
    assert _clean_keywords(tags,description=desc)==normalize_keywords(tags,desc)

def test_names_not_inferred():
    assert normalize_keywords(["child"],"A child called Example Person.")==["children"]
