"""MVP diagnostic: test F5-TTS parameters to find root cause of near-silent / poor quality output.

Tests a single short sentence with varying:
  - target_rms (0.15, 0.3, 0.6)
  - nfe_step (16, 32, 64)
  - cfg_strength (1.0, 2.0, 4.0)
  - ref_text (fake vs proper)

Outputs RMS, peak, crest factor for each variant.
"""

import os, sys, time, math, wave, array, json

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

_F5_MODEL_DIR = "D:/projects/f5-tts-models"
_VOCOS_DIR = os.path.join(_F5_MODEL_DIR, "vocos-mel-24khz")
_REF_DIR = os.path.join(_PROJECT_ROOT, "models", "reference")
_OUT_DIR = os.path.join(_PROJECT_ROOT, "temp", "diagnostic")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.makedirs(_OUT_DIR, exist_ok=True)

TEST_TEXT = "Hello, this is a quick test of the voice synthesis system."
TEST_SPEAKER = "obama"  # Has the loudest reference (RMS -15.9 dBFS)

def audio_stats(path):
    """Return dict of audio statistics."""
    with wave.open(path) as w:
        frames = w.readframes(w.getnframes())
        samples = array.array('h', frames)
        rms = math.sqrt(sum(s*s for s in samples) / len(samples))
        peak = max(abs(s) for s in samples)
        db = 20 * math.log10(rms / 32768.0) if rms > 0 else float('-inf')
        peak_db = 20 * math.log10(peak / 32768.0) if peak > 0 else float('-inf')
        return {
            "duration_s": w.getnframes() / w.getframerate(),
            "sample_rate": w.getframerate(),
            "rms": round(rms),
            "dbfs": round(db, 1),
            "peak": peak,
            "peak_dbfs": round(peak_db, 1),
            "crest_factor_db": round(peak_db - db, 1),
            "is_silent": db < -50,
        }

def load_model():
    """Load F5-TTS model once."""
    from hydra.utils import get_class
    from omegaconf import OmegaConf
    from importlib.resources import files
    from f5_tts.infer.utils_infer import load_model, load_vocoder, preprocess_ref_audio_text, infer_process

    print("Loading vocoder...", flush=True)
    vocoder = load_vocoder(vocoder_name="vocos", is_local=True, local_path=_VOCOS_DIR, device="cpu")

    model_name = "F5TTS_v1_Base"
    model_cfg_path = str(files("f5_tts").joinpath(f"configs/{model_name}.yaml"))
    model_cfg = OmegaConf.load(model_cfg_path)
    model_cls = get_class(f"f5_tts.model.{model_cfg.model.backbone}")
    model_arc = model_cfg.model.arch
    mel_spec_type = model_cfg.model.mel_spec.mel_spec_type
    ckpt_file = os.path.join(_F5_MODEL_DIR, model_name, "model_1250000.safetensors")

    print(f"Loading model {model_name}...", flush=True)
    ema_model = load_model(model_cls, model_arc, ckpt_file, mel_spec_type=mel_spec_type, vocab_file="", device="cpu")
    return ema_model, vocoder, mel_spec_type, preprocess_ref_audio_text, infer_process


def run_test(ema_model, vocoder, mel_spec_type, preprocess_ref_audio_text, infer_process,
             ref_audio, ref_text, label, **kwargs):
    """Run one inference test and save/analyze output."""
    import soundfile as sf

    t0 = time.time()
    try:
        ref_audio_proc, ref_text_proc = preprocess_ref_audio_text(ref_audio, ref_text)
        audio_segment, sample_rate, _ = infer_process(
            ref_audio_proc, ref_text_proc, TEST_TEXT,
            ema_model, vocoder, mel_spec_type=mel_spec_type,
            device="cpu", **kwargs,
        )
        out_path = os.path.join(_OUT_DIR, f"{label}.wav")
        sf.write(out_path, audio_segment, sample_rate)
        elapsed = time.time() - t0
        stats = audio_stats(out_path)
        stats["elapsed_s"] = round(elapsed, 1)
        stats["label"] = label
        stats["params"] = kwargs
        stats["ref_text"] = ref_text[:60]
        return stats
    except Exception as e:
        elapsed = time.time() - t0
        return {"label": label, "error": str(e), "elapsed_s": round(elapsed, 1), "is_silent": True}


def main():
    ref_audio = os.path.join(_REF_DIR, f"{TEST_SPEAKER}.wav")
    if not os.path.exists(ref_audio):
        print(f"Reference audio not found: {ref_audio}")
        return

    ref_stats = audio_stats(ref_audio)
    print(f"Reference: {TEST_SPEAKER}.wav — {ref_stats['duration_s']:.1f}s, RMS={ref_stats['dbfs']}dBFS, peak={ref_stats['peak_dbfs']}dBFS\n")

    ema_model, vocoder, mel_spec_type, preprocess_ref_audio_text, infer_process = load_model()
    print(f"\nModel loaded. Running tests on: '{TEST_TEXT}'\n")

    # Reference texts to try
    FAKE_REF = "Some call me nature, others call me mother nature."
    # Actual Obama quote for proper alignment
    REAL_REF = "We are the change that we seek. We are the ones we have been waiting for."

    results = []

    # ---- Test matrix ----
    tests = [
        # (label, ref_text, target_rms, nfe_step, cfg_strength)
        ("baseline",     FAKE_REF, 0.15, 16, 2.0),
        ("rms_0.3",      FAKE_REF, 0.30, 16, 2.0),
        ("rms_0.6",      FAKE_REF, 0.60, 16, 2.0),
        ("nfe_32",       FAKE_REF, 0.15, 32, 2.0),
        ("nfe_64",       FAKE_REF, 0.15, 64, 2.0),
        ("cfg_1.0",      FAKE_REF, 0.15, 16, 1.0),
        ("cfg_4.0",      FAKE_REF, 0.15, 16, 4.0),
        ("real_ref",     REAL_REF, 0.15, 16, 2.0),
        ("real+rms_0.3", REAL_REF, 0.30, 16, 2.0),
        ("real+nfe_32",  REAL_REF, 0.15, 32, 2.0),
        ("loud+fast",    FAKE_REF, 0.50, 16, 3.0),
    ]

    for label, ref_text, target_rms, nfe_step, cfg_strength in tests:
        print(f"  [{label}] rms={target_rms}, nfe={nfe_step}, cfg={cfg_strength}, ref='{ref_text[:40]}...'", flush=True)
        stats = run_test(
            ema_model, vocoder, mel_spec_type, preprocess_ref_audio_text, infer_process,
            ref_audio, ref_text, label,
            target_rms=target_rms, nfe_step=nfe_step, cfg_strength=cfg_strength,
            cross_fade_duration=0.15, sway_sampling_coef=-1.0, speed=1.0, fix_duration=None,
        )
        if "error" in stats:
            print(f"    ERROR: {stats['error']}")
        else:
            print(f"    {stats['duration_s']:.1f}s audio, {stats['elapsed_s']:.0f}s real, "
                  f"RMS={stats['dbfs']}dBFS, peak={stats['peak_dbfs']}dBFS, "
                  f"crest={stats['crest_factor_db']}dB, silent={stats['is_silent']}")
        results.append(stats)

    # Summary table
    print("\n" + "=" * 90)
    print(f"{'Label':<16} {'RMS(dBFS)':>10} {'Peak(dBFS)':>10} {'Crest(dB)':>10} {'Dur(s)':>8} {'Time(s)':>8} {'Silent':>7}")
    print("-" * 90)
    for r in results:
        if "error" in r:
            print(f"{r['label']:<16} {'ERROR: ' + r['error'][:50]}")
        else:
            print(f"{r['label']:<16} {r['dbfs']:>10.1f} {r['peak_dbfs']:>10.1f} {r['crest_factor_db']:>10.1f} {r['duration_s']:>8.1f} {r['elapsed_s']:>8.0f} {str(r['is_silent']):>7}")

    # Recommendation
    print("\n--- Diagnosis ---")
    silent = [r for r in results if r.get('is_silent')]
    quiet = [r for r in results if not r.get('is_silent') and not r.get('error') and r.get('dbfs', 0) < -30]
    normal = [r for r in results if not r.get('is_silent') and not r.get('error') and r.get('dbfs', -100) >= -30]

    if silent:
        print(f"⚠ {len(silent)}/{len(results)} variants are SILENT (< -50 dBFS)")
        for r in silent:
            print(f"  - {r['label']}: RMS={r['dbfs']} dBFS")
    if quiet:
        print(f"⚠ {len(quiet)}/{len(results)} variants are very quiet (< -30 dBFS)")
    if normal:
        print(f"✓ {len(normal)}/{len(results)} variants have normal levels")
        best = max(normal, key=lambda r: r['dbfs'])
        print(f"  Best: {best['label']} (RMS={best['dbfs']} dBFS, nfe={best['params'].get('nfe_step')}, rms={best['params'].get('target_rms')})")

    # Save results
    with open(os.path.join(_OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {_OUT_DIR}/results.json")
    print(f"Audio files saved to {_OUT_DIR}/")


if __name__ == "__main__":
    main()
