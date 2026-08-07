#!/usr/bin/env python3
"""Tests for vision model auto-detection.

config.yaml promises to "auto-detect the best installed vision model", but the
selection sorted tags lexicographically, so with qwen3-vl:4b-instruct and
qwen3-vl:8b-instruct installed it picked the 4b -- the weakest one. It happened
to choose correctly with a 30b in the mix only because '3' sorts before '4'.

These tests encode the intended behaviour: family priority first, then prefer
instruct builds, then prefer the largest parameter count. Run with pytest, or
directly: python test_model_selection.py
"""

import sys

try:
    from . import vision
except ImportError:
    import vision


def pick(installed):
    """Run detection against a fixed set of installed models."""
    original = vision.list_installed_models
    vision.list_installed_models = lambda *a, **k: list(installed)
    try:
        return vision.detect_vision_model()
    finally:
        vision.list_installed_models = original


def test_prefers_larger_model_within_a_family():
    # The original bug: lexicographic order picked 4b over 8b.
    assert pick(["qwen3-vl:4b-instruct", "qwen3-vl:8b-instruct"]) == \
        "qwen3-vl:8b-instruct"
    assert pick(["qwen3-vl:8b-instruct", "qwen3-vl:72b-instruct"]) == \
        "qwen3-vl:72b-instruct"


def test_moe_tag_uses_total_not_active_parameters():
    # 30b-a3b is a 30B model with 3B active. It must not be read as 3B and so
    # rank below an 8B.
    assert pick(["qwen3-vl:8b-instruct", "qwen3-vl:30b-a3b-instruct"]) == \
        "qwen3-vl:30b-a3b-instruct"
    assert pick(["qwen3-vl:4b-instruct", "qwen3-vl:8b-instruct",
                 "qwen3-vl:30b-a3b-instruct"]) == "qwen3-vl:30b-a3b-instruct"


def test_instruct_builds_still_win_over_larger_thinking_builds():
    # Existing intent preserved: thinking builds burn tokens reasoning aloud
    # before emitting JSON, so an instruct build wins even when smaller.
    assert pick(["qwen3-vl:30b", "qwen3-vl:8b-instruct"]) == \
        "qwen3-vl:8b-instruct"


def test_family_priority_beats_size():
    # A small qwen3-vl outranks a large gemma4, because family order encodes
    # suitability for this task, not raw capability.
    assert pick(["gemma4:27b-instruct", "qwen3-vl:4b-instruct"]) == \
        "qwen3-vl:4b-instruct"


def test_unparseable_sizes_do_not_crash():
    assert pick(["llava:latest", "llava:13b"]) == "llava:13b"
    assert pick(["llava:latest"]) == "llava:latest"


def test_decimal_sizes_and_name_digits():
    # The digits in the family name ("qwen2.5vl") must not be mistaken for a
    # parameter count -- only the tag after ':' carries the size.
    assert pick(["qwen2.5vl:3b", "qwen2.5vl:7b"]) == "qwen2.5vl:7b"


def test_returns_none_when_nothing_matches():
    assert pick(["llama3:8b", "mistral:7b"]) is None
    assert pick([]) is None


def test_selection_is_deterministic():
    models = ["qwen3-vl:8b-instruct", "qwen3-vl:4b-instruct"]
    assert len({pick(models) for _ in range(5)}) == 1


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as e:
                failures += 1
                print(f"FAIL {name}: {e}")
    sys.exit(1 if failures else 0)
