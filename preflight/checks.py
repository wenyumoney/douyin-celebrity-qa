"""Pre-flight individual checks. Each function returns True/False or (bool, str).

All checks use the project root determined relative to this file's location.
Imported by preflight/runner.py and tests/test_preflight.py.

Cross-cutting dependencies:
    - topic_slug() from celebrities.py (T2) — used by check_output_dirs()
    - CELEBRITIES from celebrities.py (T2) — used by check_rvc_models()
"""

import os
import sys
import subprocess
import tempfile

# Ensure project root is importable
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import requests

from celebrities import CELEBRITIES, topic_slug

# ---------------------------------------------------------------------------
# Hardcoded HF Space URLs (v1 — no config file)
# ---------------------------------------------------------------------------

PORTRAIT_SPACES = [
    "https://huggingface.co/spaces/stabilityai/stable-diffusion-3.5-large",
]
RVC_SPACES = [
    "https://huggingface.co/spaces/rvc/rvc",
]

# ---------------------------------------------------------------------------
# Check: Topic validation
# ---------------------------------------------------------------------------

def validate_topic(topic: str) -> tuple:
    """Return (True, "") if topic is valid, else (False, reason)."""
    stripped = topic.strip()
    if len(stripped) < 3:
        return (False, f"Topic must contain at least 3 non-whitespace characters (got {len(stripped)} after trimming)")
    if len(stripped) > 500:
        return (False, f"Topic is too long: {len(stripped)} characters (max 500)")
    return (True, "")


# ---------------------------------------------------------------------------
# Check: Output directories
# ---------------------------------------------------------------------------

def check_output_dirs() -> bool:
    """Ensure temp/<topic_slug>/{images,audio}/ and output/ exist."""
    dirs = [
        os.path.join(_PROJECT_ROOT, "output"),
    ]
    # Create at least output/
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    # Topic-specific dirs are created per-run, not here
    return True


# ---------------------------------------------------------------------------
# Check: RVC models
# ---------------------------------------------------------------------------

def check_rvc_models() -> tuple:
    """Return (all_present: bool, list_of_problems: list[str])."""
    problems = []
    models_dir = os.path.join(_PROJECT_ROOT, "models", "rvc")

    for slug in CELEBRITIES:
        model_dir = os.path.join(models_dir, slug)
        if not os.path.isdir(model_dir):
            problems.append(f"Model directory missing for '{slug}': {model_dir}")
            continue

        pth_files = [f for f in os.listdir(model_dir) if f.endswith(".pth")]
        if not pth_files:
            problems.append(f"No .pth file found for '{slug}' in {model_dir}")
            continue

        pth_path = os.path.join(model_dir, pth_files[0])
        size = os.path.getsize(pth_path)
        if size < 1_000_000:  # 1 MB
            problems.append(f"Model file truncated for '{slug}': {pth_path} is {size} bytes (< 1 MB)")

    return (len(problems) == 0, problems)


# ---------------------------------------------------------------------------
# Check: HF Space
# ---------------------------------------------------------------------------

def check_hf_space(url: str, timeout: int = 30) -> bool:
    """HTTP GET the Space URL, return True on 200 OK."""
    try:
        resp = requests.get(url, timeout=timeout)
        return resp.status_code == 200
    except requests.RequestException:
        return False


# ---------------------------------------------------------------------------
# Check: Edge TTS
# ---------------------------------------------------------------------------

def check_edge_tts() -> bool:
    """Run edge-tts on a short test phrase, verify output is non-empty."""
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        result = subprocess.run(
            ["edge-tts", "--voice", "en-US-GuyNeural", "--text", "test", "--write-media", tmp_path],
            capture_output=True,
            timeout=30,
        )
        if result.returncode != 0:
            return False
        if os.path.getsize(tmp_path) == 0:
            return False
        return True
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return False
    finally:
        try:
            os.unlink(tmp_path)
        except (OSError, UnboundLocalError):
            pass


# ---------------------------------------------------------------------------
# Check: HyperFrames template
# ---------------------------------------------------------------------------

def check_template(path: str) -> bool:
    """Return True if template file exists and is non-empty."""
    return os.path.isfile(path) and os.path.getsize(path) > 0


# ---------------------------------------------------------------------------
# Check: DeepSeek balance
# ---------------------------------------------------------------------------

def check_deepseek_balance(api_key: str, budget: int = 80000) -> tuple:
    """Return (ok: bool, message: str, balance: int)."""
    try:
        resp = requests.get(
            "https://api.deepseek.com/user/balance",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10,
        )
        if resp.status_code != 200:
            return (False, f"DeepSeek balance API returned HTTP {resp.status_code}", 0)
        data = resp.json()
        balance = data.get("balance", 0)
        if balance < budget:
            return (False, f"Insufficient token balance: need >= {budget}, have {balance}", balance)
        return (True, f"Balance OK: {balance} tokens available", balance)
    except requests.RequestException as e:
        return (False, f"DeepSeek balance check failed: {e}", 0)


# ---------------------------------------------------------------------------
# T6: Mid-pipeline balance re-check before retries
# ---------------------------------------------------------------------------

def check_balance_before_retry(cumulative_tokens: int, budget: int = 80000, threshold: int = 20000) -> tuple:
    """Return (True, "") if remaining >= threshold, else (False, error_msg)."""
    remaining = budget - cumulative_tokens
    if remaining < threshold:
        return (False,
            f"Token budget exceeded: consumed {cumulative_tokens} / {budget}, "
            f"remaining {remaining} below retry threshold {threshold}")
    return (True, "")
