#!/usr/bin/env python3
"""F5-TTS CPU synthesis for cloud instance."""
import json, os, sys, time, numpy as np, soundfile as sf
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

MODEL_DIR = "/root/f5-tts-models"
REF_DIR = "/root/celebrity-qa/models/reference"
OUT_BASE = "/root/celebrity-qa/temp"
VOCOS_DIR = os.path.join(MODEL_DIR, "vocos-mel-24khz")
TARGET_DBFS = -18.0
NFE = 32
TOPIC = "should-ai-development-be-paused-for-safety"
DEVICE = "cpu"  # Use CPU (RTX 5090 needs sm_120 not in pre-built torch)

# Load dialogue
dialogue_path = os.path.join(OUT_BASE, TOPIC, "dialogue.json")
with open(dialogue_path, encoding="utf-8") as f:
    dialogue = json.load(f)
rounds = dialogue["rounds"]
print(f"Loaded {len(rounds)} rounds")

out_dir = os.path.join(OUT_BASE, TOPIC, "audio")
os.makedirs(out_dir, exist_ok=True)

# Check refs
ref_map = {}
for rd in rounds:
    spk = rd["speaker"]
    if spk not in ref_map:
        ref_path = os.path.join(REF_DIR, f"{spk}.wav")
        if os.path.isfile(ref_path):
            ref_map[spk] = ref_path
            a, sr = sf.read(ref_path)
            rms = 20 * np.log10(np.sqrt(np.mean(a.astype(np.float64)**2)) + 1e-10)
            print(f"  Ref [{spk}]: OK (RMS={rms:.1f} dBFS)")

# Load model
from hydra.utils import get_class
from omegaconf import OmegaConf
from importlib.resources import files
from f5_tts.infer.utils_infer import load_model, load_vocoder, preprocess_ref_audio_text, infer_process

print("Loading vocoder...", flush=True)
vocoder = load_vocoder(vocoder_name="vocos", is_local=True, local_path=VOCOS_DIR, device=DEVICE)

model_name = "F5TTS_v1_Base"
model_cfg = OmegaConf.load(str(files("f5_tts").joinpath(f"configs/{model_name}.yaml")))
model_cls = get_class(f"f5_tts.model.{model_cfg.model.backbone}")
mel_spec_type = model_cfg.model.mel_spec.mel_spec_type
ckpt = os.path.join(MODEL_DIR, model_name, "model_1250000.safetensors")
print(f"Loading model from {ckpt}...", flush=True)
ema = load_model(model_cls, model_cfg.model.arch, ckpt, mel_spec_type=mel_spec_type, vocab_file="", device=DEVICE)
print("Model ready!", flush=True)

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
        print(f"[{idx+1}/{len(rounds)}] FAIL {spk}_{idx:03d}: no ref")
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
            mel_spec_type=mel_spec_type,
            target_rms=0.15,
            cross_fade_duration=0.15,
            nfe_step=NFE,
            cfg_strength=2.0,
            sway_sampling_coef=-1.0,
            speed=1.0,
            fix_duration=None,
            device=DEVICE,
        )

        # Post-normalize
        rms = np.sqrt(np.mean(audio.astype(np.float64)**2))
        rms_db = 20 * np.log10(rms) if rms > 0 else -100
        if rms_db < TARGET_DBFS:
            gain = 10 ** ((TARGET_DBFS - rms_db) / 20.0)
            audio = np.clip(audio * gain, -1.0, 1.0)
            new_db = 20 * np.log10(np.sqrt(np.mean(audio.astype(np.float64)**2)))
            print(f"  Norm: {rms_db:.1f} -> {new_db:.1f} dBFS")

        sf.write(out_path, audio, sample_rate)
        dur = len(audio) / sample_rate
        print(f"  -> {out_path} ({dur:.1f}s, {time.time()-t1:.0f}s)")

    except Exception as e:
        print(f"  -> FAILED: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()

total = time.time() - total_start
print(f"\n=== Done: {len(rounds)} clips in {total:.0f}s ({total/60:.1f}min) ===")
print(f"Output: {out_dir}/")
