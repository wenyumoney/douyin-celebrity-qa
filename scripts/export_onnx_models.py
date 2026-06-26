"""Convert all RVC .pth models to .onnx for ONNX Runtime inference.

This script uses the RVC WebUI's models_onnx.py to export each celebrity's
.pth file to .onnx format. Requires PyTorch and the RVC WebUI repo at
D:/projects/rvc-webui/.

Usage: python scripts/export_onnx_models.py [--force]
"""

import os
import sys

import torch

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_RVC_WEBUI = "D:/projects/rvc-webui"
sys.path.insert(0, _RVC_WEBUI)

from infer.lib.infer_pack.models_onnx import SynthesizerTrnMsNSFsidM

MODELS = {
    "trump": "models/rvc/trump/trump.pth",
    "obama": "models/rvc/obama/obama.pth",
    "musk": "models/rvc/musk/ElonMusk_90s.pth",
    "freeman": "models/rvc/freeman/Morgan-Freeman.pth",
    "biden": "models/rvc/biden/biden.pth",
}


def export_model(pth_path: str, onnx_path: str) -> dict:
    """Export a single .pth model to .onnx. Returns model metadata."""
    cpt = torch.load(pth_path, map_location="cpu", weights_only=False)
    version = cpt.get("version", "v1")
    f0 = cpt.get("f0", 1)
    sr = cpt.get("sr", cpt["config"][-1])
    cfg = cpt["config"].copy()
    cfg[-3] = cpt["weight"]["emb_g.weight"].shape[0]  # n_spk

    hubert_dim = cpt["weight"]["enc_p.emb_phone.weight"].shape[1]

    net_g = SynthesizerTrnMsNSFsidM(*cfg, version=version, is_half=False)
    net_g.load_state_dict(cpt["weight"], strict=False)
    net_g.eval()

    # Create dummy inputs matching the model's expected dimensions
    batch_size, seq_len = 1, 200
    test_phone = torch.rand(batch_size, seq_len, hubert_dim)
    test_phone_lengths = torch.tensor([seq_len]).long()
    test_pitch = torch.randint(size=(1, seq_len), low=5, high=255)
    test_pitchf = torch.rand(1, seq_len)
    test_ds = torch.LongTensor([0])
    test_rnd = torch.rand(1, 192, seq_len)

    torch.onnx.export(
        net_g,
        (test_phone, test_phone_lengths, test_pitch, test_pitchf, test_ds, test_rnd),
        onnx_path,
        dynamic_axes={
            "phone": [1],
            "pitch": [1],
            "pitchf": [1],
            "rnd": [2],
        },
        do_constant_folding=False,
        opset_version=16,
        input_names=["phone", "phone_lengths", "pitch", "pitchf", "ds", "rnd"],
        output_names=["audio"],
    )

    return {
        "version": version,
        "f0": f0,
        "sr": sr,
        "hubert_dim": hubert_dim,
        "inter_channels": cfg[2],
    }


def main():
    force = "--force" in sys.argv
    for name, rel_path in MODELS.items():
        pth_path = os.path.join(_PROJECT_ROOT, rel_path)
        onnx_path = pth_path.replace(".pth", ".onnx")

        if os.path.exists(onnx_path) and not force:
            size_mb = os.path.getsize(onnx_path) / 1024 / 1024
            print(f"[skip] {name}: {onnx_path} exists ({size_mb:.1f} MB)")
            continue

        if not os.path.exists(pth_path):
            print(f"[MISS] {name}: {pth_path} not found")
            continue

        print(f"[export] {name}: {pth_path} → {onnx_path}")
        try:
            meta = export_model(pth_path, onnx_path)
            size_mb = os.path.getsize(onnx_path) / 1024 / 1024
            print(f"  OK: {size_mb:.1f} MB, version={meta['version']}, "
                  f"sr={meta['sr']}, hubert_dim={meta['hubert_dim']}")
        except Exception as e:
            print(f"  FAILED: {e}")
            # Remove partial file
            if os.path.exists(onnx_path):
                os.remove(onnx_path)


if __name__ == "__main__":
    main()
