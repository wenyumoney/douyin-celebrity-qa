"""GPU-accelerated F5-TTS synthesis — designed for cloud instances (AutoDL etc.).
Usage: python synthesis_gpu.py <dialogue.json> <topic_slug> [--nfe 32]
"""
import argparse, json, os, sys, time, numpy as np, soundfile as sf

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

MODEL_DIR = os.environ.get("F5_MODEL_DIR", os.path.expanduser("~/f5-tts-models"))
REF_DIR = os.environ.get("REF_DIR", os.path.expanduser("~/celebrity-qa/models/reference"))
OUT_BASE = os.environ.get("OUT_DIR", os.path.expanduser("~/celebrity-qa/temp"))

VOCOS_DIR = os.path.join(MODEL_DIR, "vocos-mel-24khz")
TARGET_DBFS = -18.0


def find_ref(speaker):
    candidates = [os.path.join(REF_DIR, f"{speaker}.wav"), os.path.join(REF_DIR, f"{speaker}_ref.wav")]
    if os.path.isdir(REF_DIR):
        for f in os.listdir(REF_DIR):
            if speaker.lower() in f.lower() and f.lower().endswith('.wav'):
                candidates.append(os.path.join(REF_DIR, f))
    for p in candidates:
        if os.path.isfile(p) and os.path.getsize(p) > 1024:
            return p
    return None


def load_model(device="cuda", nfe_step=32):
    from hydra.utils import get_class
    from omegaconf import OmegaConf
    from importlib.resources import files
    from f5_tts.infer.utils_infer import load_model as f5_load, load_vocoder

    print(f"Loading vocoder from {VOCOS_DIR}...", flush=True)
    vocoder = load_vocoder(vocoder_name="vocos", is_local=True, local_path=VOCOS_DIR, device=device)

    model_name = "F5TTS_v1_Base"
    model_cfg = OmegaConf.load(str(files("f5_tts").joinpath(f"configs/{model_name}.yaml")))
    model_cls = get_class(f"f5_tts.model.{model_cfg.model.backbone}")
    mel_spec_type = model_cfg.model.mel_spec.mel_spec_type
    ckpt = os.path.join(MODEL_DIR, model_name, "model_1250000.safetensors")

    print(f"Loading {model_name} ({'GPU' if device == 'cuda' else device})...", flush=True)
    ema = f5_load(model_cls, model_cfg.model.arch, ckpt, mel_spec_type=mel_spec_type, vocab_file="", device=device)
    return ema, vocoder, mel_spec_type


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dialogue", help="Path to dialogue.json")
    parser.add_argument("topic_slug", help="Topic slug (output subdirectory)")
    parser.add_argument("--nfe", type=int, default=32, help="nfe_step (default 32)")
    parser.add_argument("--device", default="cuda", help="Device: cuda or cpu")
    parser.add_argument("--target-rms", type=float, default=0.15)
    parser.add_argument("--cfg", type=float, default=2.0, help="cfg_strength")
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()

    with open(args.dialogue, encoding="utf-8") as f:
        dialogue = json.load(f)

    out_dir = os.path.join(OUT_BASE, args.topic_slug, "audio")
    os.makedirs(out_dir, exist_ok=True)

    rounds = dialogue.get("rounds", [])
    if not rounds:
        print("No rounds found.", file=sys.stderr)
        return

    # Check refs
    ref_map = {}
    for rd in rounds:
        spk = rd["speaker"]
        if spk not in ref_map:
            ref_map[spk] = find_ref(spk)
            if ref_map[spk]:
                a, sr = sf.read(ref_map[spk])
                rms = 20 * np.log10(np.sqrt(np.mean(a.astype(np.float64)**2)) + 1e-10)
                print(f"  Ref [{spk}]: {ref_map[spk]}  sr={sr}  RMS={rms:.1f} dBFS")
            else:
                print(f"  Ref [{spk}]: NOT FOUND!", file=sys.stderr)

    # Load model
    t0 = time.time()
    ema, vocoder, mel_type = load_model(args.device, args.nfe)
    from f5_tts.infer.utils_infer import preprocess_ref_audio_text, infer_process
    print(f"Model ready in {time.time()-t0:.0f}s\n", flush=True)

    # Generate
    ref_cache = {}
    total_start = time.time()
    for idx, rd in enumerate(rounds):
        spk = rd["speaker"]
        text = rd["text"]
        out_path = os.path.join(out_dir, f"{spk}_{idx:03d}.wav")

        if os.path.isfile(out_path) and os.path.getsize(out_path) > 1024:
            print(f"[{idx+1}/{len(rounds)}] SKIP {spk}_{idx:03d} (exists)")
            continue

        ref_path = ref_map.get(spk)
        if not ref_path:
            print(f"[{idx+1}/{len(rounds)}] FAIL {spk}_{idx:03d}: no reference", file=sys.stderr)
            continue

        print(f"[{idx+1}/{len(rounds)}] {spk}_{idx:03d} ({len(text)} chars)...", flush=True)
        t1 = time.time()

        try:
            if spk not in ref_cache:
                ra, rt = preprocess_ref_audio_text(ref_path, "Some call me nature, others call me mother nature.")
                ref_cache[spk] = (ra, rt)
            else:
                ra, rt = ref_cache[spk]

            audio, sample_rate, _ = infer_process(
                ra, rt, text, ema, vocoder,
                mel_spec_type=mel_type,
                target_rms=args.target_rms,
                cross_fade_duration=0.15,
                nfe_step=args.nfe,
                cfg_strength=args.cfg,
                sway_sampling_coef=-1.0,
                speed=args.speed,
                fix_duration=None,
                device=args.device,
            )

            # Post-normalize
            rms = np.sqrt(np.mean(audio.astype(np.float64)**2))
            rms_db = 20 * np.log10(rms) if rms > 0 else -100
            if rms_db < TARGET_DBFS:
                gain = 10 ** ((TARGET_DBFS - rms_db) / 20.0)
                audio = np.clip(audio * gain, -1.0, 1.0)
                new_db = 20 * np.log10(np.sqrt(np.mean(audio.astype(np.float64)**2)))
                print(f"  Norm: {rms_db:.1f} → {new_db:.1f} dBFS (x{gain:.2f})", flush=True)

            sf.write(out_path, audio, sample_rate)
            dur = len(audio) / sample_rate
            print(f"  -> {out_path}  ({dur:.1f}s, {time.time()-t1:.0f}s)", flush=True)

        except Exception as e:
            print(f"  -> FAILED: {e}", file=sys.stderr)

    total = time.time() - total_start
    total_dur = sum(len(rd["text"]) for rd in rounds)
    print(f"\n=== Done: {len(rounds)} clips in {total:.0f}s ({total/60:.1f}min) ===")
    print(f"Output: {out_dir}/")


if __name__ == "__main__":
    main()
