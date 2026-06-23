"""Pre-flight orchestrator — runs all checks in order, stops on first failure."""

import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from preflight.checks import (
    validate_topic,
    check_deepseek_balance,
    check_rvc_models,
    check_output_dirs,
    check_hf_space,
    check_edge_tts,
    check_template,
    PORTRAIT_SPACES,
    RVC_SPACES,
)


def run_preflight(topic: str, api_key: str | None = None) -> bool:
    """Run all pre-flight checks. Print first failure to stderr. Return True if all pass."""
    # 1. Topic validation
    ok, msg = validate_topic(topic)
    if not ok:
        print(f"PREFLIGHT FAIL: {msg}", file=sys.stderr)
        return False

    # 2. DeepSeek balance
    key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
    if not key:
        print("PREFLIGHT FAIL: DEEPSEEK_API_KEY not set", file=sys.stderr)
        return False
    ok, msg, balance = check_deepseek_balance(key)
    if not ok:
        print(f"PREFLIGHT FAIL: {msg}", file=sys.stderr)
        return False
    print(f"PREFLIGHT: DeepSeek balance OK ({balance} tokens)")

    # 3. RVC models
    ok, problems = check_rvc_models()
    if not ok:
        for p in problems:
            print(f"PREFLIGHT FAIL: {p}", file=sys.stderr)
        return False
    print("PREFLIGHT: RVC models OK")

    # 4. Output directories
    check_output_dirs()
    print("PREFLIGHT: output directories OK")

    # 5. HF Spaces
    for url in PORTRAIT_SPACES:
        if check_hf_space(url):
            print(f"PREFLIGHT: HF portrait space OK ({url})")
            break
    else:
        print("PREFLIGHT FAIL: No HF portrait space reachable", file=sys.stderr)
        return False

    # 6. Edge TTS
    if not check_edge_tts():
        print("PREFLIGHT FAIL: Edge TTS not available", file=sys.stderr)
        return False
    print("PREFLIGHT: Edge TTS OK (en-US-GuyNeural)")

    # 7. Template
    template_path = os.path.join(_PROJECT_ROOT, "templates", "roundtable.hf")
    if not check_template(template_path):
        print(f"PREFLIGHT FAIL: Template not found or empty: {template_path}", file=sys.stderr)
        return False
    print("PREFLIGHT: template OK")

    print("PREFLIGHT: all checks PASSED")
    return True
