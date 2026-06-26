"""Extract HuBERT features using fairseq (Python 3.11 required).

This script must be run with Python 3.11 where fairseq is installed.
It produces features compatible with RVC FAISS indices and models.

Usage:
    python3.11 scripts/fairseq_hubert.py <input_16k.wav> <output.npy>
"""

import sys
import numpy as np
import torch

from fairseq.checkpoint_utils import load_model_ensemble_and_task


def load_hubert(model_path: str, device: str = "cpu"):
    """Load fairseq HuBERT model. Matches RVC WebUI's get_hubert.py."""
    models, _, _ = load_model_ensemble_and_task([model_path], suffix="")
    hubert_model = models[0]
    hubert_model = hubert_model.to(device)
    hubert_model.eval()
    return hubert_model


def extract_features(hubert_model, wav_16k: np.ndarray, output_layer: int = 12):
    """Extract HuBERT features from 16kHz audio.

    Matches RVC WebUI pipeline.py vc() method:
      - Passes raw audio through fairseq HuBERT
      - Returns features at specified layer
      - Final layer output [T, 768] for v2 models
    """
    device = next(hubert_model.parameters()).device
    source = torch.from_numpy(wav_16k).float().unsqueeze(0).to(device)
    padding_mask = torch.zeros(source.shape, dtype=torch.bool, device=device)

    with torch.no_grad():
        result = hubert_model.extract_features(
            source=source,
            padding_mask=padding_mask,
            output_layer=output_layer,
        )
        # fairseq returns (features, padding_mask) tuple
        feats = result[0]  # [1, T, 768]

    return feats.squeeze(0).cpu().numpy()  # [T, 768]


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <input_16k.wav> <output.npy> [output_layer]")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]
    output_layer = int(sys.argv[3]) if len(sys.argv) > 3 else 12

    # Load audio
    import librosa
    wav, sr = librosa.load(input_path, sr=16000)
    wav = wav.astype(np.float32)

    # Load HuBERT model
    import os
    model_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(model_dir, "models", "hubert", "hubert_base.pt")
    hubert = load_hubert(model_path)

    # Extract features
    feats = extract_features(hubert, wav, output_layer)

    # Save
    np.save(output_path, feats)
    print(f"[fairseq_hubert] {input_path} → {output_path} ({feats.shape})")
