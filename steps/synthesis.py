"""Voice synthesis — F5-TTS zero-shot voice cloning (Step 3).

Replaces the old Edge TTS + RVC pipeline. Uses F5-TTS Python API directly
(loads model once, processes all clips) instead of CLI subprocess per clip.

For each round in dialogue.json:
  1. Find reference audio for the speaker
  2. F5-TTS inference → 24kHz WAV
  3. Idempotent skip: if output file exists + valid, skip
"""

import json
import os
import sys
import time

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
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
    candidates = [
        os.path.join(_REF_DIR, f"{speaker}.wav"),
        os.path.join(_REF_DIR, f"{speaker}_ref.wav"),
    ]
    if os.path.isdir(_REF_DIR):
        for f in os.listdir(_REF_DIR):
            fl = f.lower()
            if speaker.lower() in fl and fl.endswith('.wav'):
                candidates.append(os.path.join(_REF_DIR, f))

    for path in candidates:
        if os.path.isfile(path) and os.path.getsize(path) > 1024:
            return path
    return None


def _load_f5_model(device: str = "cpu", nfe_step: int = 16):
    """Load F5-TTS model + vocoder once. Returns (ema_model, vocoder, mel_spec_type)."""
    import numpy as np
    import soundfile as sf
    from hydra.utils import get_class
    from omegaconf import OmegaConf
    from importlib.resources import files

    from f5_tts.infer.utils_infer import (
        load_model,
        load_vocoder,
        preprocess_ref_audio_text,
        infer_process,
    )

    # Vocoder
    print("  Loading vocoder...", flush=True)
    vocoder = load_vocoder(
        vocoder_name="vocos", is_local=True,
        local_path=_VOCOS_DIR, device=device
    )

    # Model
    model_name = "F5TTS_v1_Base"
    model_cfg_path = str(files("f5_tts").joinpath(f"configs/{model_name}.yaml"))
    model_cfg = OmegaConf.load(model_cfg_path)
    model_cls = get_class(f"f5_tts.model.{model_cfg.model.backbone}")
    model_arc = model_cfg.model.arch
    mel_spec_type = model_cfg.model.mel_spec.mel_spec_type

    ckpt_file = os.path.join(_F5_MODEL_DIR, model_name, "model_1250000.safetensors")

    print(f"  Loading model {model_name}...", flush=True)
    ema_model = load_model(
        model_cls, model_arc, ckpt_file,
        mel_spec_type=mel_spec_type, vocab_file="", device=device
    )

    return ema_model, vocoder, mel_spec_type, preprocess_ref_audio_text, infer_process


def synthesize_all(dialogue_path: str, topic_slug: str, nfe_step: int = 32) -> list[str]:
    """Synthesize all voice clips using F5-TTS Python API (single model load).

    Returns list of output WAV paths (empty string for failures).
    """
    import numpy as np
    import soundfile as sf

    with open(dialogue_path, encoding="utf-8") as f:
        dialogue = json.load(f)

    out_dir = os.path.join(_PROJECT_ROOT, "temp", topic_slug, "audio")
    os.makedirs(out_dir, exist_ok=True)
    outputs: list[str] = []

    rounds = dialogue.get("rounds", [])
    if not rounds:
        print("No rounds in dialogue.", file=sys.stderr)
        return outputs

    # Filter out already-generated clips
    pending = []
    ref_cache: dict[str, str | None] = {}
    for idx, round_data in enumerate(rounds):
        speaker = round_data["speaker"]
        text = round_data["text"]
        out_path = os.path.join(out_dir, f"{speaker}_{idx:03d}.wav")

        if os.path.isfile(out_path) and os.path.getsize(out_path) > 1024:
            print(f"Voice: skipped {speaker}_{idx:03d} (exists + valid)")
            outputs.append(out_path)
            continue

        if speaker not in ref_cache:
            ref_cache[speaker] = _check_ref_audio(speaker)

        ref_audio = ref_cache[speaker]
        if not ref_audio:
            print(f"Voice: NO REFERENCE AUDIO for '{speaker}' — "
                  f"place {speaker}.wav in models/reference/", file=sys.stderr)
            outputs.append("")
            continue

        pending.append((idx, speaker, text, out_path, ref_audio))
        outputs.append("")  # placeholder, filled after generation

    if not pending:
        print("All clips already generated.")
        return outputs

    print(f"  {len(pending)} clips to generate (skipped {len(rounds) - len(pending)})")

    # Load model once
    print("Loading F5-TTS model (one-time)...", flush=True)
    t0 = time.time()
    ema_model, vocoder, mel_spec_type, preprocess_ref_audio_text, infer_process = \
        _load_f5_model(device="cpu", nfe_step=nfe_step)
    print(f"  Model loaded in {time.time() - t0:.0f}s", flush=True)

    # Preprocess reference audios (cache after first use per speaker)
    ref_processed: dict[str, tuple] = {}

    for idx, speaker, text, out_path, ref_audio in pending:
        print(f"Voice: generating {speaker}_{idx:03d} ({len(text)} chars)...", flush=True)
        t_start = time.time()

        try:
            # Preprocess ref audio (only once per speaker)
            if speaker not in ref_processed:
                # Use default ref_text to avoid Whisper auto-transcription (needs FFmpeg DLLs)
                ref_audio_proc, ref_text_proc = preprocess_ref_audio_text(
                    ref_audio, "Some call me nature, others call me mother nature."
                )
                ref_processed[speaker] = (ref_audio_proc, ref_text_proc)
            else:
                ref_audio_proc, ref_text_proc = ref_processed[speaker]

            audio_segment, sample_rate, _ = infer_process(
                ref_audio_proc,
                ref_text_proc,
                text,
                ema_model,
                vocoder,
                mel_spec_type=mel_spec_type,
                target_rms=0.15,
                cross_fade_duration=0.15,
                nfe_step=nfe_step,
                cfg_strength=2.0,
                sway_sampling_coef=-1.0,
                speed=1.0,
                fix_duration=None,
                device="cpu",
            )

            # Post-synthesis loudness normalization (target -16 LUFS ≈ -18 dBFS)
            rms = np.sqrt(np.mean(audio_segment.astype(np.float64) ** 2))
            rms_db = 20 * np.log10(rms) if rms > 0 else -100
            target_db = -18.0
            if rms_db < target_db:
                gain = 10 ** ((target_db - rms_db) / 20.0)
                audio_segment = np.clip(audio_segment * gain, -1.0, 1.0)
                new_rms_db = 20 * np.log10(np.sqrt(np.mean(audio_segment.astype(np.float64) ** 2)))
                print(f"    Normalized: {rms_db:.1f} → {new_rms_db:.1f} dBFS (gain {gain:.2f}x)", flush=True)

            sf.write(out_path, audio_segment, sample_rate)
            elapsed = time.time() - t_start
            duration = len(audio_segment) / sample_rate
            print(f"  -> {out_path} ({duration:.1f}s audio, {elapsed:.0f}s real)", flush=True)

            # Update output list at correct position
            outputs[idx] = out_path

        except Exception as e:
            elapsed = time.time() - t_start
            print(f"  -> FAILED after {elapsed:.0f}s: {e}", file=sys.stderr)
            outputs[idx] = ""

    return outputs
