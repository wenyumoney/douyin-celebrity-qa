"""Tests for preflight/checks.py and preflight/runner.py — all mocked.

TDD flow: RED (this file written first, production modules don't exist → all FAIL)
          → GREEN (implement checks.py + runner.py → all PASS).
"""

import os
import sys
import tempfile
import unittest.mock as mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# Topic validation
# ---------------------------------------------------------------------------

def test_validate_topic_empty():
    from preflight.checks import validate_topic
    ok, msg = validate_topic("")
    assert not ok
    assert "3" in msg.lower() or "character" in msg.lower() or "whitespace" in msg.lower()


def test_validate_topic_whitespace():
    from preflight.checks import validate_topic
    ok, msg = validate_topic("   ")
    assert not ok  # post-strip will be empty, < 3


def test_validate_topic_too_long():
    from preflight.checks import validate_topic
    ok, msg = validate_topic("a" * 501)
    assert not ok


def test_validate_topic_valid():
    from preflight.checks import validate_topic
    ok, msg = validate_topic("hello world")
    assert ok
    assert msg == ""


# ---------------------------------------------------------------------------
# Output directories
# ---------------------------------------------------------------------------

def test_check_output_dirs_creates():
    from preflight.checks import check_output_dirs
    with tempfile.TemporaryDirectory() as td:
        # Use a subdirectory as the "temp" root
        temp_root = os.path.join(td, "temp")
        os.makedirs(temp_root, exist_ok=True)
        # Monkey-patch topic_slug to return a known sub-path
        with mock.patch("preflight.checks.topic_slug", return_value="test-topic"):
            with mock.patch("preflight.checks.os.makedirs") as mock_mkdirs:
                with mock.patch("preflight.checks.os.path.exists", return_value=False):
                    ok = check_output_dirs()
    # Even if dirs don't "exist", check_output_dirs should attempt to create them
    # and return True


def test_check_output_dirs_returns_true():
    from preflight.checks import check_output_dirs
    # In the real implementation, dirs already exist from scaffold
    ok = check_output_dirs()
    assert ok is True


# ---------------------------------------------------------------------------
# RVC model check
# ---------------------------------------------------------------------------

def test_check_rvc_model_missing():
    from preflight.checks import check_rvc_models
    with tempfile.TemporaryDirectory() as td:
        with mock.patch("preflight.checks.CELEBRITIES", ["trump"]):
            with mock.patch("preflight.checks.os.path.isdir", return_value=False):
                all_ok, missing = check_rvc_models()
                assert not all_ok
                assert len(missing) > 0
                assert any("trump" in m.lower() for m in missing)


def test_check_rvc_model_truncated():
    from preflight.checks import check_rvc_models
    with tempfile.TemporaryDirectory() as td:
        with mock.patch("preflight.checks.CELEBRITIES", ["trump"]):
            with mock.patch("preflight.checks.os.path.isdir", return_value=True):
                with mock.patch("preflight.checks.os.listdir", return_value=["model.pth"]):
                    with mock.patch("preflight.checks.os.path.getsize", return_value=100):  # 100 bytes < 1MB
                        all_ok, missing = check_rvc_models()
                        assert not all_ok
                        assert any("truncated" in m.lower() or "size" in m.lower() or "trump" in m.lower() for m in missing)


# ---------------------------------------------------------------------------
# HF Space check
# ---------------------------------------------------------------------------

def test_check_hf_space_unreachable():
    from preflight.checks import check_hf_space
    with mock.patch("preflight.checks.requests.get") as mock_get:
        mock_get.return_value.status_code = 404
        ok = check_hf_space("http://example.com")
        assert not ok


def test_check_hf_space_reachable():
    from preflight.checks import check_hf_space
    with mock.patch("preflight.checks.requests.get") as mock_get:
        mock_get.return_value.status_code = 200
        ok = check_hf_space("http://example.com")
        assert ok


# ---------------------------------------------------------------------------
# Edge TTS check
# ---------------------------------------------------------------------------

def test_check_edge_tts_success():
    from preflight.checks import check_edge_tts
    with mock.patch("preflight.checks.subprocess.run") as mock_run:
        mock_run.return_value.returncode = 0
        with mock.patch("preflight.checks.os.path.getsize", return_value=1024):
            with mock.patch("preflight.checks.tempfile.NamedTemporaryFile"):
                ok = check_edge_tts()
                assert ok


def test_check_edge_tts_failure():
    from preflight.checks import check_edge_tts
    with mock.patch("preflight.checks.subprocess.run", side_effect=FileNotFoundError):
        ok = check_edge_tts()
        assert not ok


# ---------------------------------------------------------------------------
# Template check
# ---------------------------------------------------------------------------

def test_check_template_missing():
    from preflight.checks import check_template
    ok = check_template("/nonexistent/path/template.hf")
    assert not ok


def test_check_template_valid():
    from preflight.checks import check_template
    with tempfile.NamedTemporaryFile(suffix=".hf", delete=False) as f:
        f.write(b"template content")
        f.flush()
        ok = check_template(f.name)
        assert ok
    os.unlink(f.name)


# ---------------------------------------------------------------------------
# DeepSeek balance check
# ---------------------------------------------------------------------------

def test_check_deepseek_balance_insufficient():
    from preflight.checks import check_deepseek_balance
    with mock.patch("preflight.checks.requests.get") as mock_get:
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {"balance": 50000}
        ok, msg, balance = check_deepseek_balance("fake-key")
        assert not ok
        assert balance == 50000
        assert "80000" in msg or "balance" in msg.lower()


def test_check_deepseek_balance_sufficient():
    from preflight.checks import check_deepseek_balance
    with mock.patch("preflight.checks.requests.get") as mock_get:
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {"balance": 200000}
        ok, msg, balance = check_deepseek_balance("fake-key")
        assert ok
        assert balance == 200000


# ---------------------------------------------------------------------------
# Pre-flight runner orchestrator
# ---------------------------------------------------------------------------

def test_run_preflight_all_pass():
    from preflight.runner import run_preflight
    with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"}):
        with mock.patch("preflight.runner.validate_topic", return_value=(True, "")):
            with mock.patch("preflight.runner.check_deepseek_balance", return_value=(True, "", 200000)):
                with mock.patch("preflight.runner.check_rvc_models", return_value=(True, [])):
                    with mock.patch("preflight.runner.check_output_dirs", return_value=True):
                        with mock.patch("preflight.runner.check_hf_space", return_value=True):
                            with mock.patch("preflight.runner.check_edge_tts", return_value=True):
                                with mock.patch("preflight.runner.check_template", return_value=True):
                                    ok = run_preflight("test topic")
                                    assert ok


def test_run_preflight_topic_invalid():
    from preflight.runner import run_preflight
    with mock.patch("preflight.runner.validate_topic", return_value=(False, "too short")):
        ok = run_preflight("ab")
        assert not ok


# ---------------------------------------------------------------------------
# T6: Mid-pipeline balance re-check
# ---------------------------------------------------------------------------

def test_mid_pipeline_balance_sufficient():
    from preflight.checks import check_balance_before_retry
    ok, msg = check_balance_before_retry(30000, budget=80000, threshold=20000)
    assert ok
    assert msg == ""


def test_mid_pipeline_balance_insufficient():
    from preflight.checks import check_balance_before_retry
    ok, msg = check_balance_before_retry(68000, budget=80000, threshold=20000)
    assert not ok
    assert "20000" in msg or "12000" in msg
