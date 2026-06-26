"""RVC inference script — matches the original RVC WebUI pipeline exactly.

Key design decisions (from original infer/modules/vc/pipeline.py):
  - All feature/F0 extraction at 16kHz (sr=16000, window=160 → 100Hz F0)
  - High-pass Butterworth filter (48Hz cutoff) before processing
  - HuBERT features extracted via fairseq-compatible model (50Hz) → upsampled 2x
  - F0 extracted at 100Hz → aligned with upsampled features
  - FAISS index retrieval with low blend rate (0.2) for voice identity
  - Model generates at its native sample rate (model_sr)

Uses fairseq HuBERT weights loaded into a compatible PyTorch model.
No fairseq import needed at runtime.

Usage:
    python scripts/rvc_infer.py <input.wav> <output.wav> <model.pth> <index_file> [f0_method]
"""

import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import signal
from scipy.io import wavfile

# Add project root and RVC WebUI to path
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, "D:/projects/rvc-webui")

from hubert_fairseq import load_hubert as load_fairseq_hubert
from infer.lib.infer_pack.models import (
    SynthesizerTrnMs256NSFsid,
    SynthesizerTrnMs256NSFsid_nono,
    SynthesizerTrnMs768NSFsid,
    SynthesizerTrnMs768NSFsid_nono,
)

# ── Constants (matching original pipeline.py) ──────────────────────────
SR = 16000          # HuBERT input sample rate
WINDOW = 160        # samples per frame → 100Hz F0 rate
F0_MIN = 50
F0_MAX = 1100
F0_MEL_MIN = 1127 * np.log(1 + F0_MIN / 700)
F0_MEL_MAX = 1127 * np.log(1 + F0_MAX / 700)

# High-pass filter (matching original: butter N=5, Wn=48, highpass, fs=16000)
_BH, _AH = signal.butter(N=5, Wn=48, btype="high", fs=SR)

# Lazy-loaded fairseq HuBERT model
_fairseq_hubert = None


# ── F0 extraction (matching original get_f0 / cache_harvest_f0) ────────

def get_f0(wav_16k: np.ndarray, method: str = "harvest") -> np.ndarray:
    """Extract F0 from 16kHz audio. Returns f0_coarse (int32, 1-255) and f0bak (float Hz).

    Matches original pipeline.py get_f0() + cache_harvest_f0():
      - Uses pyworld.harvest at 16kHz with 10ms frame_period
      - stonemask for voiced/unvoiced detection
      - Converts to mel-scale, quantizes to 256 levels (1-255)
    """
    import pyworld

    wav_double = wav_16k.astype(np.double)

    if method == "harvest":
        f0, t = pyworld.harvest(
            wav_double,
            fs=SR,
            f0_ceil=F0_MAX,
            f0_floor=F0_MIN,
            frame_period=10,  # 10ms at 16kHz = 100Hz
        )
        f0 = pyworld.stonemask(wav_double, f0, t, SR)
    elif method == "dio":
        f0, t = pyworld.dio(
            wav_double,
            fs=SR,
            f0_ceil=F0_MAX,
            f0_floor=F0_MIN,
            frame_period=10,
        )
        f0 = pyworld.stonemask(wav_double, f0, t, SR)
    else:
        raise ValueError(f"Unknown F0 method: {method}")

    f0bak = f0.copy().astype(np.float32)

    # Convert to mel-scale coarse (1-255), matching original exactly
    f0_mel = 1127 * np.log(1 + f0 / 700)
    f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - F0_MEL_MIN) * 254 / (F0_MEL_MAX - F0_MEL_MIN) + 1
    f0_mel[f0_mel <= 1] = 1
    f0_mel[f0_mel > 255] = 255
    f0_coarse = np.rint(f0_mel).astype(np.int32)

    return f0_coarse, f0bak


# ── Model loading ──────────────────────────────────────────────────────

def load_rvc_model(model_path: str, device: str = "cpu"):
    """Load an RVC voice conversion model from .pth file."""
    cpt = torch.load(model_path, map_location="cpu", weights_only=False)
    version = cpt.get("version", "v1")
    if_f0 = cpt.get("f0", 1)
    tgt_sr = cpt["config"][-1]

    cfg = list(cpt["config"])
    cfg[-3] = cpt["weight"]["emb_g.weight"].shape[0]  # n_spk

    synthesizer_class = {
        ("v1", 1): SynthesizerTrnMs256NSFsid,
        ("v1", 0): SynthesizerTrnMs256NSFsid_nono,
        ("v2", 1): SynthesizerTrnMs768NSFsid,
        ("v2", 0): SynthesizerTrnMs768NSFsid_nono,
    }

    net_g = synthesizer_class.get(
        (version, if_f0), SynthesizerTrnMs256NSFsid
    )(*cfg, is_half=False)

    del net_g.enc_q  # Remove unused encoder
    net_g.load_state_dict(cpt["weight"], strict=False)
    net_g = net_g.float().to(device)
    net_g.eval()

    return net_g, version, if_f0, tgt_sr


# ── Main conversion (matching original pipeline + vc methods) ──────────

def convert(
    input_path: str,
    output_path: str,
    model_pth: str,
    index_path: str = "",
    f0_method: str = "harvest",
    f0_up_key: int = 0,
    index_rate: float = 0.2,
):
    """Run voice conversion following the original RVC pipeline.

    Uses fairseq-compatible HuBERT for feature extraction (exact match with
    the FAISS indices and RVC model training distribution).
    """
    global _fairseq_hubert
    device = "cpu"
    t_start = time.time()

    # ── 1. Load fairseq HuBERT (lazy, once) ──
    if _fairseq_hubert is None:
        hubert_path = os.path.join(_PROJECT_ROOT, "models", "hubert", "hubert_base.pt")
        _fairseq_hubert = load_fairseq_hubert(hubert_path, device)
    hubert = _fairseq_hubert

    # ── 2. Load audio, resample to 16kHz ──
    import librosa
    wav16k, _ = librosa.load(input_path, sr=SR)
    print(f"[rvc] Loaded audio: {len(wav16k)/SR:.1f}s @ 16kHz")

    # ── 3. High-pass filter (matching original pipeline.py line 318) ──
    wav16k = signal.filtfilt(_BH, _AH, wav16k).astype(np.float32)

    # ── 4. Extract fairseq-compatible HuBERT features ──
    feats_np = hubert.extract_features(wav16k, output_layer=12)  # [T, 768]
    feats = torch.from_numpy(feats_np).float().unsqueeze(0)      # [1, T, 768]
    print(f"[rvc]   HuBERT feats: {feats.shape}, mean={feats.mean():.4f}, std={feats.std():.4f}")

    # ── 5. Load RVC model ──
    print(f"[rvc] Loading model: {model_pth}")
    net_g, version, if_f0, model_sr = load_rvc_model(model_pth, device)
    print(f"[rvc]   version={version}, f0={if_f0}, model_sr={model_sr}")

    # ── 6. FAISS index retrieval (matching original vc() lines 223-245) ──
    has_index = index_path and os.path.exists(index_path) and index_rate > 0
    if has_index:
        import faiss
        try:
            index = faiss.read_index(index_path)
            big_npy = index.reconstruct_n(0, index.ntotal)
            npy = feats_np.astype("float32")
            score, ix = index.search(npy, k=8)
            weight = np.square(1 / score)
            weight /= weight.sum(axis=1, keepdims=True)
            npy = np.sum(big_npy[ix] * np.expand_dims(weight, axis=2), axis=1)
            feats = (
                torch.from_numpy(npy).unsqueeze(0).float() * index_rate
                + (1 - index_rate) * feats
            )
            print(f"[rvc]   FAISS index applied (rate={index_rate}, dist_mean={score.mean():.1f})")
        except Exception as e:
            print(f"[rvc]   FAISS index failed: {e}")
    else:
        print(f"[rvc]   FAISS index skipped")

    # ── 7. Upsample features 50Hz → 100Hz (matching original line 247) ──
    feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)

    # ── 8. F0 extraction ──
    audio_pad = np.pad(wav16k, (WINDOW // 2, WINDOW // 2), mode="reflect")
    p_len = audio_pad.shape[0] // WINDOW

    pitch = None
    pitchf = None
    if if_f0 == 1:
        pitch_coarse, pitchf_raw = get_f0(audio_pad, f0_method)
        pitchf_raw = pitchf_raw * (2 ** (f0_up_key / 12))
        pitch_coarse = pitch_coarse[:p_len]
        pitchf_raw = pitchf_raw[:p_len]
        pitch = torch.tensor(pitch_coarse, device=device).unsqueeze(0).long()
        pitchf = torch.tensor(pitchf_raw.astype(np.float32), device=device).unsqueeze(0).float()
        print(f"[rvc]   F0 frames: {pitch.shape[1]} (non-zero: {(pitch_coarse > 1).sum()})")

    # ── 9. Align p_len with upsampled features ──
    if feats.shape[1] < p_len:
        p_len = feats.shape[1]
        if pitch is not None:
            pitch = pitch[:, :p_len]
            pitchf = pitchf[:, :p_len]

    # ── 10. Run inference ──
    p_len_tensor = torch.tensor([p_len], dtype=torch.long)
    sid_tensor = torch.tensor([0], dtype=torch.long)

    print(f"[rvc] Running inference (p_len={p_len})...")
    with torch.no_grad():
        if pitch is not None and pitchf is not None:
            result = net_g.infer(feats, p_len_tensor, pitch, pitchf, sid_tensor)
        else:
            result = net_g.infer(feats, p_len_tensor, sid_tensor)

    while isinstance(result, (tuple, list)):
        result = result[0]
    audio_out = result[0, 0].cpu().float().numpy()

    # ── 11. Normalize and save output ──
    audio_max = np.abs(audio_out).max() / 0.99
    max_int16 = 32768
    if audio_max > 1:
        max_int16 /= audio_max
    audio_int16 = (audio_out * max_int16).astype(np.int16)

    import soundfile as sf
    sf.write(output_path, audio_int16, model_sr, subtype='PCM_16')
    duration = len(audio_out) / model_sr
    elapsed = time.time() - t_start
    print(f"[rvc] Done: {output_path} ({duration:.1f}s @ {model_sr}Hz, {elapsed:.1f}s elapsed)")
    return True


if __name__ == "__main__":
    if len(sys.argv) < 5:
        print(
            f"Usage: {sys.argv[0]} <input.wav> <output.wav> <model.pth> <index_file> [f0_method]",
            file=sys.stderr,
        )
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]
    model_pth = sys.argv[3]
    index_path = sys.argv[4]
    f0_method = sys.argv[5] if len(sys.argv) > 5 else "harvest"

    for p in [input_path, model_pth]:
        if not os.path.exists(p):
            print(f"ERROR: File not found: {p}", file=sys.stderr)
            sys.exit(1)

    if index_path and not os.path.exists(index_path):
        print(f"WARNING: Index not found, proceeding without: {index_path}", file=sys.stderr)
        index_path = ""

    try:
        convert(input_path, output_path, model_pth, index_path, f0_method)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
