#!/bin/bash
# AutoDL RTX 3090 cloud setup — F5-TTS synthesis
# Run this after SSH into the instance: bash cloud_setup.sh

set -e
echo "=== F5-TTS Cloud Setup ==="

# 1. Install Python deps (PyTorch should be pre-installed in the AutoDL image)
pip install f5-tts soundfile numpy hydra-core omegaconf --quiet

# 2. Download vocoder (~50MB)
mkdir -p ~/f5-tts-models/vocos-mel-24khz
python -c "
from f5_tts.infer.utils_infer import load_vocoder
# This will auto-download the vocoder
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
"

# 3. Download F5-TTS v1 Base model (~1.3GB) via HF mirror
export HF_ENDPOINT=https://hf-mirror.com
python -c "
from huggingface_hub import snapshot_download
snapshot_download('SWivid/F5-TTS', local_dir='~/f5-tts-models/F5TTS_v1_Base', allow_patterns=['F5TTS_v1_Base/*'])
"

# 4. Create project structure
mkdir -p ~/celebrity-qa/models/reference
mkdir -p ~/celebrity-qa/temp

echo "=== Setup complete ==="
echo "Next: upload reference WAV files to ~/celebrity-qa/models/reference/"
echo "      upload synthesis script"
echo "      run: python run_synthesis.py"
