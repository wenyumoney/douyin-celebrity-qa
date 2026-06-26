"""F5-TTS voice synthesis — zero-shot voice cloning (replaces Edge TTS + RVC).

Uses F5-TTS for zero-shot voice cloning. Each speaker needs a reference audio
file (15-30 seconds of clean speech) placed in models/reference/<speaker>.wav.

Usage:
    python scripts/f5_synthesis.py <dialogue.json> <topic_slug>

The script reads dialogue.json, generates each line in the specified celebrity
voice via F5-TTS, and saves outputs to temp/<topic_slug>/audio/.
"""

import json
import os
import subprocess
import sys
import time

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

# F5-TTS model paths
_F5_MODEL_DIR = "D:/projects/f5-tts-models"
_VOCOS_DIR = os.path.join(_F5_MODEL_DIR, "vocos-mel-24khz")

# Reference audio directory
_REF_DIR = os.path.join(_PROJECT_ROOT, "models", "reference")

# HF mirror for model downloads
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def _check_ref_audio(speaker: str) -> str | None:
    """Find reference audio file for a speaker. Returns path or None."""
    # Try speaker name directly
    candidates = [
        os.path.join(_REF_DIR, f"{speaker}.wav"),
        os.path.join(_REF_DIR, f"{speaker}_ref.wav"),
        os.path.join(_REF_DIR, f"{speaker}.mp3"),
        os.path.join(_REF_DIR, f"{speaker}.flac"),
    ]
    # Also search subdirectories
    if os.path.isdir(_REF_DIR):
        for f in os.listdir(_REF_DIR):
            fl = f.lower()
            if speaker.lower() in fl and fl.endswith(('.wav', '.mp3', '.flac')):
                candidates.append(os.path.join(_REF_DIR, f))

    for path in candidates:
        if os.path.isfile(path) and os.path.getsize(path) > 1024:
            return path
    return None


def _generate_f5(text: str, ref_audio: str, out_path: str, ref_text: str = "") -> bool:
    """Generate speech using F5-TTS zero-shot voice cloning.

    Args:
        text: Text to synthesize
        ref_audio: Path to reference audio (15-30s clean speech of target speaker)
        out_path: Output WAV path
        ref_text: Optional transcript of reference audio for better quality
    """
    try:
        out_dir = os.path.dirname(out_path)
        out_file = os.path.basename(out_path)
        cmd = [
            sys.executable, "-m", "f5_tts.infer.infer_cli",
            "--model", "F5TTS_v1_Base",
            "--ref_audio", ref_audio,
            "--gen_text", text,
            "--output_dir", out_dir,
            "--output_file", out_file,
            "--ckpt_file", os.path.join(_F5_MODEL_DIR, "F5TTS_v1_Base", "model_1250000.safetensors"),
            "--load_vocoder_from_local",
            "--device", "cpu",
        ]
        if ref_text:
            cmd.extend(["--ref_text", ref_text])

        # Set HF endpoint for vocos download
        env = os.environ.copy()
        env["HF_ENDPOINT"] = "https://hf-mirror.com"

        result = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=600, env=env)
        if result.stdout:
            for line in result.stdout.strip().split("\n"):
                if line.strip():
                    print(f"    [F5] {line.strip()}")
        if result.returncode != 0:
            print(f"    [F5] ERROR: {result.stderr[:500]}", file=sys.stderr)
            return False

        return os.path.exists(out_path) and os.path.getsize(out_path) > 1024
    except subprocess.TimeoutExpired:
        print(f"    [F5] Timeout generating {os.path.basename(out_path)}", file=sys.stderr)
        return False
    except Exception as e:
        print(f"    [F5] Exception: {e}", file=sys.stderr)
        return False


def synthesize_all(dialogue_path: str, topic_slug: str) -> list[str]:
    """Synthesize all voice clips using F5-TTS zero-shot cloning."""
    with open(dialogue_path, encoding="utf-8") as f:
        dialogue = json.load(f)

    out_dir = os.path.join(_PROJECT_ROOT, "temp", topic_slug, "audio")
    os.makedirs(out_dir, exist_ok=True)
    outputs = []

    # Cache reference audio paths per speaker
    ref_cache = {}

    for idx, round_data in enumerate(dialogue.get("rounds", [])):
        speaker = round_data["speaker"]
        text = round_data["text"]
        out_path = os.path.join(out_dir, f"{speaker}_{idx:03d}.wav")

        # Idempotent skip
        if os.path.isfile(out_path) and os.path.getsize(out_path) > 1024:
            print(f"Voice: skipped {speaker}_{idx:03d} (exists + valid)")
            outputs.append(out_path)
            continue

        # Check reference audio
        if speaker not in ref_cache:
            ref_cache[speaker] = _check_ref_audio(speaker)

        ref_audio = ref_cache[speaker]
        if not ref_audio:
            print(f"Voice: NO REFERENCE AUDIO for '{speaker}' — "
                  f"place {speaker}.wav in models/reference/", file=sys.stderr)
            outputs.append("")
            continue

        print(f"Voice: generating {speaker}_{idx:03d} ({len(text)} chars)...")
        ok = _generate_f5(text, ref_audio, out_path)
        if ok:
            print(f"  -> {out_path}")
            outputs.append(out_path)
        else:
            print(f"  -> FAILED", file=sys.stderr)
            outputs.append("")

    return outputs


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <dialogue.json> <topic_slug>")
        sys.exit(1)

    dialogue_path = sys.argv[1]
    topic_slug = sys.argv[2]
    outputs = synthesize_all(dialogue_path, topic_slug)

    ok = sum(1 for o in outputs if o)
    print(f"\nGenerated {ok}/{len(outputs)} clips")
