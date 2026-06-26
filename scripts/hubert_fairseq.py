"""Minimal fairseq-compatible HuBERT model for feature extraction.

Reproduces the exact fairseq TransformerEncoder architecture so that
the pretrained fairseq HuBERT weights produce identical features.
No fairseq import needed — pure PyTorch.

Usage:
    from hubert_fairseq import load_hubert
    model = load_hubert("models/hubert/hubert_base.pt")
    feats = model.extract_features(wav_16k)  # [T, 768] numpy array
"""

import pickle
import types
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Safe unpickler for loading fairseq checkpoints ──────────────────────

class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith(("fairseq", "hydra", "omegaconf")):
            return type(name, (object,), {})
        return super().find_class(module, name)


def _safe_torch_load(path: str):
    """Load a fairseq checkpoint without importing fairseq."""
    safe_pickle = types.ModuleType("safe_pickle")
    safe_pickle.Unpickler = _SafeUnpickler
    safe_pickle.load = lambda f: _SafeUnpickler(f).load()
    return torch.load(path, map_location="cpu", pickle_module=safe_pickle)


# ── Fairseq-compatible Transformer components ───────────────────────────

class FairseqTransformerEncoderLayer(nn.Module):
    """Matches fairseq's TransformerEncoderLayer exactly.

    Uses: self_attn (q_proj,k_proj,v_proj,out_proj), fc1, fc2,
          self_attn_layer_norm, final_layer_norm.
    """
    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.self_attn = nn.ModuleDict({
            "q_proj": nn.Linear(embed_dim, embed_dim, bias=True),
            "k_proj": nn.Linear(embed_dim, embed_dim, bias=True),
            "v_proj": nn.Linear(embed_dim, embed_dim, bias=True),
            "out_proj": nn.Linear(embed_dim, embed_dim, bias=True),
        })
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, ffn_dim, bias=True)
        self.fc2 = nn.Linear(ffn_dim, embed_dim, bias=True)
        self.final_layer_norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor, self_attn_padding_mask: Optional[torch.Tensor] = None):
        """x: T x B x C (fairseq convention). Uses POST-norm matching fairseq defaults."""
        # Self-attention (post-norm: attn → residual → norm)
        T, B, C = x.shape
        q = self.self_attn["q_proj"](x).view(T, B, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        k = self.self_attn["k_proj"](x).view(T, B, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        v = self.self_attn["v_proj"](x).view(T, B, self.num_heads, self.head_dim).permute(1, 2, 0, 3)

        attn_mask = None
        if self_attn_padding_mask is not None:
            attn_mask = self_attn_padding_mask.unsqueeze(1).unsqueeze(2)
            attn_mask = attn_mask.expand(-1, self.num_heads, T, -1)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.permute(2, 0, 1, 3).contiguous().view(T, B, C)
        out = self.self_attn["out_proj"](out)
        x = self.self_attn_layer_norm(x + out)

        # FFN (post-norm: ffn → residual → norm)
        out = F.relu(self.fc1(x))
        out = self.fc2(out)
        x = self.final_layer_norm(x + out)
        return x


class FairseqTransformerEncoder(nn.Module):
    """Matches fairseq's TransformerEncoder for HuBERT."""
    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([
            FairseqTransformerEncoderLayer(embed_dim, num_heads, ffn_dim)
            for _ in range(num_layers)
        ])
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.pos_conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=128,
                                   padding=64, groups=16, bias=False)
        self.layer_norm_first = False  # HuBERT uses post-norm

    def forward(self, x: torch.Tensor, padding_mask: Optional[torch.Tensor] = None):
        """x: B x T x C"""
        # Add positional information via convolution
        T_in = x.shape[1]
        x_conv = self.pos_conv(x.transpose(1, 2)).transpose(1, 2)
        # Trim pos_conv output to match input length (fairseq uses 'same' padding)
        if x_conv.shape[1] > T_in:
            x_conv = x_conv[:, :T_in, :]
        x = x + x_conv
        x = self.layer_norm(x)
        x = F.dropout(x, p=0.0, training=False)

        # B x T x C -> T x B x C (fairseq convention)
        x = x.transpose(0, 1)
        if padding_mask is not None:
            padding_mask = padding_mask.transpose(0, 1)  # B x T -> T x B

        # Pass through layers
        layer_results = []
        for i, layer in enumerate(self.layers):
            x = layer(x, self_attn_padding_mask=padding_mask)
            layer_results.append(x)

        # T x B x C -> B x T x C
        x = x.transpose(0, 1)
        return x, layer_results


# ── HuBERT Feature Extractor (CNN frontend) ─────────────────────────────

class FairseqHubertFeatureExtractor(nn.Module):
    """Matches fairseq's Wav2Vec2/HuBERT feature extractor."""
    def __init__(self, conv_layers):
        super().__init__()
        self.conv_layers = conv_layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: B x T (raw waveform) -> B x T' x C (features)"""
        x = x.unsqueeze(1)  # B x 1 x T
        for conv in self.conv_layers:
            x = conv(x)
        x = x.transpose(1, 2)  # B x T' x C
        return x


def _build_conv_layers():
    """Build the 7-layer CNN feature extractor matching HuBERT Base."""
    layers = nn.ModuleList()
    dims = [1, 512, 512, 512, 512, 512, 512, 512]
    kernels = [10, 3, 3, 3, 3, 2, 2]
    strides = [5, 2, 2, 2, 2, 2, 2]

    for i in range(7):
        layers.append(nn.Sequential(
            nn.Conv1d(dims[i], dims[i+1], kernels[i], stride=strides[i], bias=False),
            nn.Dropout(p=0.0),
            nn.GroupNorm(1, dims[i+1]),
            nn.GELU(),
        ))
    return layers


# ── Full HuBERT model ───────────────────────────────────────────────────

class FairseqHubertModel(nn.Module):
    """Minimal fairseq-compatible HuBERT model for feature extraction.

    Loads pretrained fairseq HuBERT weights and extracts features identically
    to the original fairseq implementation.
    """
    def __init__(self, state_dict: dict):
        super().__init__()

        # Build feature extractor (CNN, outputs 512 dim)
        conv_layers = _build_conv_layers()
        self.feature_extractor = FairseqHubertFeatureExtractor(conv_layers)

        # Post-CNN layers (matching fairseq: layer_norm → post_extract_proj → dropout)
        self.layer_norm = nn.LayerNorm(512)  # Applied after CNN, before projection
        self.post_extract_proj = nn.Linear(512, 768, bias=True)  # 512 → 768
        self.dropout = nn.Dropout(p=0.0)

        # Build encoder (12 layers, 768 dim, 12 heads, 3072 ffn)
        self.encoder = FairseqTransformerEncoder(
            embed_dim=768, num_heads=12, ffn_dim=3072, num_layers=12
        )

        # Load weights
        self.load_state_dict_from_fairseq(state_dict)

    def load_state_dict_from_fairseq(self, fs_state: dict):
        """Load weights from fairseq state dict, handling naming differences."""
        own_state = self.state_dict()

        # Map fairseq keys to our keys
        mapping = {}
        for fs_key, fs_val in fs_state.items():
            if not isinstance(fs_val, torch.Tensor):
                continue

            # feature_extractor mapping
            # fairseq: feature_extractor.conv_layers.X.0.weight -> our: feature_extractor.conv_layers.X.0.weight
            # fairseq: feature_extractor.conv_layers.X.2.weight -> our: feature_extractor.conv_layers.X.3.weight
            if 'conv_layers' in fs_key:
                parts = fs_key.split('.')
                layer_idx = int(parts[2])
                sub_idx = parts[3]
                param = parts[4]

                if sub_idx == '0':  # conv → Conv1d (idx 0)
                    our_key = f'feature_extractor.conv_layers.{layer_idx}.0.{param}'
                elif sub_idx == '2':  # layer_norm → GroupNorm (idx 2 in Sequential)
                    our_key = f'feature_extractor.conv_layers.{layer_idx}.2.{param}'
                else:
                    continue
                mapping[our_key] = (fs_key, fs_val)
                continue

            # layer_norm (fairseq top-level) → our layer_norm (after CNN, 512-dim)
            if fs_key.startswith('layer_norm.'):
                param = fs_key[len('layer_norm.'):]
                mapping[f'layer_norm.{param}'] = (fs_key, fs_val)
                continue

            # post_extract_proj (fairseq) → our post_extract_proj
            if fs_key.startswith('post_extract_proj.'):
                param = fs_key[len('post_extract_proj.'):]
                mapping[f'post_extract_proj.{param}'] = (fs_key, fs_val)
                continue

            # encoder.pos_conv (fairseq uses weight_norm: weight_g, weight_v, bias)
            if fs_key == 'encoder.pos_conv.0.weight_g':
                # weight_g: [1, 1, 128] — per-kernel-position scale
                # Store for later processing
                mapping['_pos_conv_weight_g'] = (fs_key, fs_val)
                continue
            if fs_key == 'encoder.pos_conv.0.weight_v':
                mapping['_pos_conv_weight_v'] = (fs_key, fs_val)
                continue
            if fs_key == 'encoder.pos_conv.0.bias':
                mapping['encoder.pos_conv.bias'] = (fs_key, fs_val)
                continue

            # encoder.layer_norm (768-dim, NOT layer-specific)
            if fs_key.startswith('encoder.layer_norm.'):
                param = fs_key[len('encoder.layer_norm.'):]
                mapping[f'encoder.layer_norm.{param}'] = (fs_key, fs_val)
                continue

            # encoder.layers
            if fs_key.startswith('encoder.layers.'):
                parts = fs_key.split('.')
                # encoder.layers.X.module.param
                layer_idx = int(parts[2])
                module = parts[3]
                param = parts[4]

                if module == 'self_attn':
                    sub = parts[4]  # q_proj, k_proj, v_proj, out_proj, or self_attn_layer_norm
                    if sub in ('q_proj', 'k_proj', 'v_proj', 'out_proj'):
                        rest = '.'.join(parts[5:])
                        our_key = f'encoder.layers.{layer_idx}.self_attn.{sub}.{rest}'
                        mapping[our_key] = (fs_key, fs_val)
                    elif sub == 'self_attn_layer_norm':
                        rest = '.'.join(parts[5:])
                        our_key = f'encoder.layers.{layer_idx}.self_attn_layer_norm.{rest}'
                        mapping[our_key] = (fs_key, fs_val)
                elif module in ('fc1', 'fc2', 'final_layer_norm'):
                    rest = '.'.join(parts[4:])
                    our_key = f'encoder.layers.{layer_idx}.{module}.{rest}'
                    mapping[our_key] = (fs_key, fs_val)

        # Reconstruct pos_conv weight from weight_norm parameters
        if '_pos_conv_weight_g' in mapping and '_pos_conv_weight_v' in mapping:
            weight_g = mapping['_pos_conv_weight_g'][1]  # [1, 1, 128]
            weight_v = mapping['_pos_conv_weight_v'][1]  # [768, 48, 128]
            # weight_norm with dim=(0,1): norm over (out_channels, in_groups)
            # g: [1, 1, 128] means one scale per kernel position
            norm = weight_v.norm(dim=(0, 1), keepdim=True)   # [1, 1, 128]
            pos_weight = weight_g * weight_v / (norm + 1e-7)  # [768, 48, 128]
            mapping['encoder.pos_conv.weight'] = ('_pos_conv_reconstructed', pos_weight)
            del mapping['_pos_conv_weight_g']
            del mapping['_pos_conv_weight_v']

        # Apply mapping
        loaded = 0
        for our_key in own_state:
            if our_key in mapping:
                fs_key, fs_val = mapping[our_key]
                if own_state[our_key].shape == fs_val.shape:
                    own_state[our_key] = fs_val
                    loaded += 1
                else:
                    print(f"  Shape mismatch {our_key}: {own_state[our_key].shape} vs {fs_val.shape}")

        self.load_state_dict(own_state)
        print(f"  Loaded {loaded}/{len(own_state)} weights from fairseq checkpoint")

    def extract_features(self, wav_16k: np.ndarray,
                         output_layer: int = 12) -> np.ndarray:
        """Extract HuBERT features from 16kHz audio.

        Args:
            wav_16k: Float32 numpy array at 16kHz
            output_layer: Transformer layer to extract from (12 for v2, 9 for v1)

        Returns:
            Numpy array [T, 768] of features at 50Hz
        """
        self.eval()
        x = torch.from_numpy(wav_16k).float().unsqueeze(0)  # B x T

        with torch.no_grad():
            # Feature extraction (CNN) → B x T' x 512
            x = self.feature_extractor(x)

            # Post-CNN processing (matching fairseq exactly)
            x = self.layer_norm(x)
            x = self.post_extract_proj(x)  # 512 → 768
            x = self.dropout(x)

            # Encoder → B x T' x 768
            feats, layer_results = self.encoder(x)

            # Return specified layer
            if output_layer <= len(layer_results):
                result = layer_results[output_layer - 1]  # 1-indexed layers
            else:
                result = feats

            # layer_results are in T x B x C format, convert to B x T x C
            result = result.transpose(0, 1)  # T x B x C → B x T x C

        return result.squeeze(0).cpu().numpy()  # [T, 768]


def load_hubert(checkpoint_path: str = "models/hubert/hubert_base.pt",
                device: str = "cpu") -> FairseqHubertModel:
    """Load fairseq HuBERT model from checkpoint."""
    print(f"Loading fairseq HuBERT from {checkpoint_path}")
    data = _safe_torch_load(checkpoint_path)
    model = FairseqHubertModel(data["model"])
    model = model.to(device)
    model.eval()
    return model
