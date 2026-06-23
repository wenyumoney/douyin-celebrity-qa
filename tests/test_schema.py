"""Tests for dialogue.schema.json validation + business rules + topic_slug().

TDD flow: RED (this file written first, run → fail) → GREEN (schema + rules implemented).
"""

import json
import os
import sys
import tempfile

import jsonschema

# Ensure project root is on path so we can import celebrities
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from celebrities import CELEBRITIES, MODERATOR, topic_slug


# ---------------------------------------------------------------------------
# Schema loading helpers
# ---------------------------------------------------------------------------

def _schema_path() -> str:
    return os.path.join(os.path.dirname(__file__), "..", "schemas", "dialogue.schema.json")


def _load_schema() -> dict:
    with open(_schema_path(), encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Business-rule validator (post JSON Schema)
# ---------------------------------------------------------------------------

def validate_dialogue_rules(dialogue: dict) -> list[str]:
    """Return a list of human-readable violation messages (empty = valid)."""
    rounds = dialogue.get("rounds", [])
    violations: list[str] = []

    # Count non-moderator-intro rounds per speaker
    counts: dict[str, int] = {}
    for r in rounds:
        speaker = r.get("speaker", "")
        if not r.get("is_moderator_intro", False):
            counts[speaker] = counts.get(speaker, 0) + 1

    # (a) each speaker appears ≥ 2 times in non-moderator rounds
    for slug in CELEBRITIES:
        c = counts.get(slug, 0)
        if c < 2:
            violations.append(f"Speaker '{slug}' appears only {c} time(s) in non-moderator rounds (need ≥2)")

    # (b) no speaker appears > 4 times
    for slug, c in counts.items():
        if c > 4:
            violations.append(f"Speaker '{slug}' appears {c} times in non-moderator rounds (max 4)")

    # (c) at least one round has is_moderator_intro: true
    if not any(r.get("is_moderator_intro") for r in rounds):
        violations.append("No round has is_moderator_intro: true (need at least one moderator intro)")

    return violations


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------

def _make_valid_dialogue(topic: str = "Test topic") -> dict:
    """Return a minimal valid dialogue.json that satisfies schema + business rules."""
    speakers = list(CELEBRITIES)
    rounds = [
        {"speaker": MODERATOR, "text": "Welcome everyone.", "text_zh": "欢迎大家。", "is_moderator_intro": True},
    ]
    # Give each speaker exactly 2 rounds → 10 non-moderator rounds, 1 intro = 11 total
    for speaker in speakers:
        for i in range(2):
            rounds.append({
                "speaker": speaker,
                "text": f"This is {speaker} speaking round {i+1}.",
                "text_zh": f"这是{speaker}的第{i+1}轮发言。",
                "is_moderator_intro": False,
            })
    return {"topic": topic, "rounds": rounds}


# ---------------------------------------------------------------------------
# Schema tests
# ---------------------------------------------------------------------------

def test_valid_dialogue():
    """Valid dialogue passes schema + business rules."""
    dialogue = _make_valid_dialogue()
    schema = _load_schema()
    jsonschema.validate(dialogue, schema)
    assert validate_dialogue_rules(dialogue) == []


def test_moderator_intro_constraint():
    """Non-freeman speaker cannot have is_moderator_intro: true."""
    dialogue = _make_valid_dialogue()
    dialogue["rounds"].append({
        "speaker": "trump",
        "text": "I'm intro.",
        "text_zh": "我是开场。",
        "is_moderator_intro": True,
    })
    schema = _load_schema()
    try:
        jsonschema.validate(dialogue, schema)
        assert False, "Expected ValidationError"
    except jsonschema.ValidationError:
        pass  # expected


def test_speaker_max_rounds():
    """Speaker appearing > 4 times in non-moderator rounds triggers business-rule violation."""
    dialogue = _make_valid_dialogue()
    # Add 5 total rounds for trump (already has 2 → need 3 more to reach 5)
    for _ in range(3):
        dialogue["rounds"].append({
            "speaker": "trump",
            "text": "Extra round.",
            "text_zh": "额外出场。",
            "is_moderator_intro": False,
        })
    violations = validate_dialogue_rules(dialogue)
    assert any("trump" in v and "5 times" in v for v in violations)


def test_speaker_min_rounds():
    """Speaker with only 1 non-moderator round triggers violation."""
    dialogue = _make_valid_dialogue()
    # Remove one round for biden (currently has 2 → keep only 1)
    dialogue["rounds"] = [r for r in dialogue["rounds"] if not (r["speaker"] == "biden" and not r.get("is_moderator_intro"))]
    # Add back exactly 1 biden round
    dialogue["rounds"].append({
        "speaker": "biden",
        "text": "Single round.",
        "text_zh": "只有一轮。",
        "is_moderator_intro": False,
    })
    violations = validate_dialogue_rules(dialogue)
    assert any("biden" in v and "1 time" in v for v in violations)


def test_invalid_speaker_enum():
    """Unknown speaker enum value fails JSON Schema validation."""
    dialogue = _make_valid_dialogue()
    dialogue["rounds"].append({
        "speaker": "taylor_swift",
        "text": "Hello.",
        "text_zh": "你好。",
        "is_moderator_intro": False,
    })
    schema = _load_schema()
    try:
        jsonschema.validate(dialogue, schema)
        assert False, "Expected ValidationError for invalid speaker enum"
    except jsonschema.ValidationError:
        pass


def test_insufficient_total_rounds():
    """Fewer than 10 rounds fails JSON Schema validation."""
    dialogue = {"topic": "Short", "rounds": [{
        "speaker": MODERATOR,
        "text": "Welcome.",
        "text_zh": "欢迎。",
        "is_moderator_intro": True,
    }]}
    schema = _load_schema()
    try:
        jsonschema.validate(dialogue, schema)
        assert False, "Expected ValidationError for < 10 rounds"
    except jsonschema.ValidationError:
        pass


# ---------------------------------------------------------------------------
# topic_slug tests
# ---------------------------------------------------------------------------

def test_topic_slug_english():
    assert topic_slug("What will AI look like in 2030?") == "what-will-ai-look-like-in-2030"


def test_topic_slug_chinese():
    result = topic_slug("人工智能的未来")
    # Must be non-empty, only [a-z0-9-], ≤ 64 chars
    assert result
    assert len(result) <= 64
    assert all(c.isascii() and (c.isalnum() or c == "-") for c in result)


def test_topic_slug_special_chars():
    result = topic_slug("AI!!! & Robotics???")
    assert result == "ai-robotics"
