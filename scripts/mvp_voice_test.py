"""MVP voice test — one short clip per speaker (nfe_step=32, normalized refs).
Runs in ~10 minutes. Output: temp/mvp_test/<speaker>.wav
"""
import os, sys, time, json, numpy as np, soundfile as sf

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# ============================================================
# CONFIG
# ============================================================
NFE_STEP = 32
TARGET_RMS = 0.15
CFG_STRENGTH = 2.0
TARGET_DBFS = -18.0
_F5_MODEL_DIR = "D:/projects/f5-tts-models"
_VOCOS_DIR = os.path.join(_F5_MODEL_DIR, "vocos-mel-24khz")
_REF_DIR = os.path.join(_PROJECT_ROOT, "models", "reference")
OUT_DIR = os.path.join(_PROJECT_ROOT, "temp", "mvp_test")

# One short sentence per speaker (Chinese, ~5-8 seconds each)
TEST_TEXTS = {
    "freeman": "大家好，我是弗里曼。今天我们来聊聊人工智能的未来发展方向。",
    "trump":   "我是特朗普。我们要让这个国家再次伟大，相信我，没人比我更懂技术。",
    "obama":   "我是奥巴马。变革从来不是容易的事情，但我们必须向前看。",
    "musk":    "我是马斯克。我认为我们应该去火星，这是人类文明必须迈出的一步。",
    "biden":   "我是拜登。听着伙计们，这不是开玩笑的事情，我们必须认真对待这个问题。",
}


def _load_f5_model(device="cpu", nfe_step=32):
    from hydra.utils import get_class
    from omegaconf import OmegaConf
    from importlib.resources import files
    from f5_tts.infer.utils_infer import load_model, load_vocoder, preprocess_ref_audio_text, infer_process

    print("  Loading vocoder...", flush=True)
    vocoder = load_vocoder(vocoder_name="vocos", is_local=True, local_path=_VOCOS_DIR, device=device)

    model_name = "F5TTS_v1_Base"
    model_cfg_path = str(files("f5_tts").joinpath(f"configs/{model_name}.yaml"))
    model_cfg = OmegaConf.load(model_cfg_path)
    model_cls = get_class(f"f5_tts.model.{model_cfg.model.backbone}")
    model_arc = model_cfg.model.arch
    mel_spec_type = model_cfg.model.mel_spec.mel_spec_type

    ckpt_file = os.path.join(_F5_MODEL_DIR, model_name, "model_1250000.safetensors")
    print(f"  Loading model {model_name}...", flush=True)
    ema_model = load_model(model_cls, model_arc, ckpt_file, mel_spec_type=mel_spec_type, vocab_file="", device=device)
    return ema_model, vocoder, mel_spec_type, preprocess_ref_audio_text, infer_process


def find_ref(speaker):
    candidates = [os.path.join(_REF_DIR, f"{speaker}.wav"), os.path.join(_REF_DIR, f"{speaker}_ref.wav")]
    if os.path.isdir(_REF_DIR):
        for f in os.listdir(_REF_DIR):
            if speaker.lower() in f.lower() and f.lower().endswith('.wav'):
                candidates.append(os.path.join(_REF_DIR, f))
    for p in candidates:
        if os.path.isfile(p) and os.path.getsize(p) > 1024:
            return p
    return None


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Check refs
    print("=== Checking reference audio ===")
    speakers_ok = []
    for spk in TEST_TEXTS:
        ref = find_ref(spk)
        if ref:
            info = sf.info(ref)
            audio, sr = sf.read(ref)
            rms = np.sqrt(np.mean(audio.astype(np.float64) ** 2))
            rms_db = 20 * np.log10(rms) if rms > 0 else -100
            print(f"  {spk}: {ref}  sr={sr}  dur={info.duration:.1f}s  RMS={rms_db:.1f} dBFS")
            speakers_ok.append(spk)
        else:
            print(f"  {spk}: NO REFERENCE FOUND — skipping")

    if not speakers_ok:
        print("FATAL: No reference audio found!", file=sys.stderr)
        return

    # Load model once
    print(f"\n=== Loading F5-TTS (nfe_step={NFE_STEP}) ===")
    t0 = time.time()
    ema_model, vocoder, mel_spec_type, preprocess_ref_audio_text, infer_process = _load_f5_model("cpu", NFE_STEP)
    print(f"  Loaded in {time.time() - t0:.0f}s\n")

    # Generate per speaker
    results = {}
    ref_processed = {}
    total_start = time.time()

    for spk in speakers_ok:
        text = TEST_TEXTS[spk]
        out_path = os.path.join(OUT_DIR, f"{spk}.wav")
        ref_audio = find_ref(spk)

        print(f"--- {spk} ({len(text)} chars) ---", flush=True)
        t1 = time.time()

        try:
            if spk not in ref_processed:
                ref_audio_proc, ref_text_proc = preprocess_ref_audio_text(
                    ref_audio, "Some call me nature, others call me mother nature."
                )
                ref_processed[spk] = (ref_audio_proc, ref_text_proc)
            else:
                ref_audio_proc, ref_text_proc = ref_processed[spk]

            audio_segment, sample_rate, _ = infer_process(
                ref_audio_proc, ref_text_proc, text,
                ema_model, vocoder,
                mel_spec_type=mel_spec_type,
                target_rms=TARGET_RMS,
                cross_fade_duration=0.15,
                nfe_step=NFE_STEP,
                cfg_strength=CFG_STRENGTH,
                sway_sampling_coef=-1.0,
                speed=1.0,
                fix_duration=None,
                device="cpu",
            )

            # Post-normalization
            rms = np.sqrt(np.mean(audio_segment.astype(np.float64) ** 2))
            rms_db = 20 * np.log10(rms) if rms > 0 else -100
            if rms_db < TARGET_DBFS:
                gain = 10 ** ((TARGET_DBFS - rms_db) / 20.0)
                audio_segment = np.clip(audio_segment * gain, -1.0, 1.0)
                new_rms_db = 20 * np.log10(np.sqrt(np.mean(audio_segment.astype(np.float64) ** 2)))
                print(f"  Normalized: {rms_db:.1f} → {new_rms_db:.1f} dBFS (x{gain:.2f})", flush=True)
            else:
                new_rms_db = rms_db
                print(f"  Already loud: {rms_db:.1f} dBFS", flush=True)

            sf.write(out_path, audio_segment, sample_rate)
            elapsed = time.time() - t1
            duration = len(audio_segment) / sample_rate
            print(f"  -> {out_path}  ({duration:.1f}s, {elapsed:.0f}s real, {new_rms_db:.1f} dBFS)", flush=True)
            results[spk] = {"path": out_path, "duration": duration, "rms_db": new_rms_db}

        except Exception as e:
            print(f"  -> FAILED: {e}", file=sys.stderr)
            results[spk] = {"error": str(e)}

    # Summary
    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"MVP TEST COMPLETE — {total_elapsed:.0f}s total")
    print(f"Output: {OUT_DIR}/")
    for spk, r in results.items():
        if "error" in r:
            print(f"  {spk}: FAILED — {r['error']}")
        else:
            print(f"  {spk}: {r['duration']:.1f}s  {r['rms_db']:.1f} dBFS  -> {r['path']}")
    print(f"\nListen: start {OUT_DIR.replace(chr(92), '/')}/")


if __name__ == "__main__":
    main()
