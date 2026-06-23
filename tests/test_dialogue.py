"""Tests for steps/dialogue.py — all HTTP mocked."""

import json, os, sys, tempfile, unittest.mock as mock
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _mk(j, status=200):
    r = mock.MagicMock()
    r.status_code = status
    c = json.dumps(j)
    r.json.return_value = {"choices": [{"message": {"content": c}}], "usage": {"total_tokens": 5000}}
    r.text = c
    return r


_MOD = _mk({"choices": [{"message": {"content": "SAFE"}}]})
_MOD.json.return_value = {"choices": [{"message": {"content": "SAFE"}}], "usage": {"total_tokens": 10}}


def _ref():
    r = mock.MagicMock(); r.status_code = 400
    r.json.return_value = {"error": {"message": "cf", "code": "content_filter"}}
    r.text = "content_filter"; return r


def _bad(): return {"topic": "t", "rounds": []}


def _good():
    from celebrities import CELEBRITIES, MODERATOR
    r = [{"speaker": MODERATOR, "text": "Hi.", "text_zh": "你好。", "is_moderator_intro": True}]
    for s in CELEBRITIES:
        for i in range(2):
            r.append({"speaker": s, "text": f"{s}{i}.", "text_zh": f"{s}{i}。", "is_moderator_intro": False})
    return {"topic": "t", "rounds": r}


def _setup(td, slug="x"):
    os.makedirs(os.path.join(td, "temp", slug), exist_ok=True)
    os.makedirs(os.path.join(td, "prompts"), exist_ok=True)
    with open(os.path.join(td, "prompts", "roundtable_system.md"), "w") as f:
        f.write("{PERSONA_BLOCK}\n\n{TOPIC}")


def test_success():
    from steps.dialogue import generate_dialogue
    d = _good()
    with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "k"}):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch("steps.dialogue._PROJECT_ROOT", td):
                _setup(td)
                with mock.patch("steps.dialogue._load_personas", return_value="p"):
                    with mock.patch("steps.dialogue._validate_dialogue", return_value=[]):
                        with mock.patch("steps.dialogue.requests.post") as mp:
                            mp.side_effect = [_MOD, _mk(d)]
                            with mock.patch("steps.dialogue.topic_slug", return_value="x"):
                                assert generate_dialogue("t") == d
                                assert os.path.isfile(os.path.join(td, "temp", "x", "dialogue.json"))


def test_refusal():
    from steps.dialogue import generate_dialogue
    with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "k"}):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch("steps.dialogue._PROJECT_ROOT", td):
                _setup(td)
                with mock.patch("steps.dialogue.requests.post") as mp:
                    mp.return_value = _ref()
                    with mock.patch("steps.dialogue.topic_slug", return_value="x"):
                        with pytest.raises(SystemExit):
                            generate_dialogue("t")


def test_retry():
    from steps.dialogue import generate_dialogue
    d = _good()
    with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "k"}):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch("steps.dialogue._PROJECT_ROOT", td):
                _setup(td)
                with mock.patch("steps.dialogue._load_personas", return_value="p"):
                    with mock.patch("steps.dialogue._validate_dialogue", side_effect=[["err"], []]):
                        with mock.patch("steps.dialogue.requests.post") as mp:
                            mp.side_effect = [_MOD, _mk(_bad()), _mk(d)]
                            with mock.patch("steps.dialogue.topic_slug", return_value="x"):
                                with mock.patch("steps.dialogue.check_balance_before_retry", return_value=(True, "")):
                                    assert generate_dialogue("t") == d


def test_double_fail():
    from steps.dialogue import generate_dialogue
    with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "k"}):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch("steps.dialogue._PROJECT_ROOT", td):
                _setup(td)
                with mock.patch("steps.dialogue._load_personas", return_value="p"):
                    with mock.patch("steps.dialogue._validate_dialogue", return_value=["err"]):
                        with mock.patch("steps.dialogue.requests.post") as mp:
                            mp.side_effect = [_MOD, _mk(_bad()), _mk(_bad()), _mk(_bad())]
                            with mock.patch("steps.dialogue.topic_slug", return_value="x"):
                                with mock.patch("steps.dialogue.check_balance_before_retry", return_value=(True, "")):
                                    with pytest.raises(SystemExit):
                                        generate_dialogue("t")


def test_budget():
    from steps.dialogue import generate_dialogue
    with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "k"}):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch("steps.dialogue._PROJECT_ROOT", td):
                _setup(td)
                with mock.patch("steps.dialogue._load_personas", return_value="p"):
                    with mock.patch("steps.dialogue._validate_dialogue", return_value=["err"]):
                        with mock.patch("steps.dialogue.requests.post") as mp:
                            mp.side_effect = [_MOD, _mk(_bad())]
                            with mock.patch("steps.dialogue.topic_slug", return_value="x"):
                                with mock.patch("steps.dialogue.check_balance_before_retry", return_value=(False, "x")):
                                    with pytest.raises(SystemExit):
                                        generate_dialogue("t")


def test_save_path():
    from steps.dialogue import generate_dialogue
    d = _good()
    with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "k"}):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch("steps.dialogue._PROJECT_ROOT", td):
                _setup(td, "slug")
                with mock.patch("steps.dialogue._load_personas", return_value="p"):
                    with mock.patch("steps.dialogue._validate_dialogue", return_value=[]):
                        with mock.patch("steps.dialogue.requests.post") as mp:
                            mp.side_effect = [_MOD, _mk(d)]
                            with mock.patch("steps.dialogue.topic_slug", return_value="slug"):
                                generate_dialogue("t")
                                assert os.path.isfile(os.path.join(td, "temp", "slug", "dialogue.json"))


def test_pre_moderation():
    from steps.dialogue import generate_dialogue
    with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "k"}):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch("steps.dialogue._PROJECT_ROOT", td):
                _setup(td)
                with mock.patch("steps.dialogue.requests.post") as mp:
                    mp.return_value = _ref()
                    with mock.patch("steps.dialogue.topic_slug", return_value="x"):
                        with pytest.raises(SystemExit):
                            generate_dialogue("t")


def test_moderation_fail_closed():
    from steps.dialogue import generate_dialogue
    r = mock.MagicMock(); r.status_code = 503
    r.json.return_value = {"error": "Service Unavailable"}
    with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "k"}):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch("steps.dialogue._PROJECT_ROOT", td):
                _setup(td)
                with mock.patch("steps.dialogue.requests.post") as mp:
                    mp.return_value = r
                    with mock.patch("steps.dialogue.topic_slug", return_value="x"):
                        with pytest.raises(SystemExit):
                            generate_dialogue("t")
