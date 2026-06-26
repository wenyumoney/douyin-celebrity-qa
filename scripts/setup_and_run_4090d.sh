#!/bin/bash
set -e
echo "=== Setup for F5-TTS on RTX 4090D ==="

# Install ALL deps (using --no-deps for speed, we know the exact list)
DEPS=(
    soundfile numpy hydra-core omegaconf huggingface_hub safetensors
    einops transformers tokenizers regex matplotlib torchaudio sympy
    vocos encodec scipy x-transformers loguru torch_einops_utils einx
    frozendict librosa lazy_loader soxr numba llvmlite joblib decorator
    pydub rjieba pypinyin platformdirs pooch msgpack torchdiffeq wandb
    pydantic pydantic_core protobuf annotated_types typing_inspection
    typing_extensions requests urllib3 charset_normalizer certifi idna
    accelerate ema_pytorch datasets multiprocess pandas pytz pyarrow dill
    xxhash f5-tts
)

for dep in "${DEPS[@]}"; do
    pip3 install --no-deps "$dep" 2>/dev/null | grep -E "Successfully|already" && echo "  $dep: OK" || echo "  $dep: skip"
done

echo "=== All deps done ==="

# Download models
export HF_ENDPOINT=https://hf-mirror.com
mkdir -p /root/f5-tts-models/vocos-mel-24khz /root/f5-tts-models/F5TTS_v1_Base

echo "=== Downloading vocoder ==="
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('charactr/vocos-mel-24khz', local_dir='/root/f5-tts-models/vocos-mel-24khz')
print('vocoder done')
"

echo "=== Downloading F5-TTS model ==="
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('SWivid/F5-TTS', local_dir='/root/f5-tts-models/F5TTS_v1_Base', allow_patterns=['F5TTS_v1_Base/*'])
print('model done')
"

# Fix model path if nested
if [ -d /root/f5-tts-models/F5TTS_v1_Base/F5TTS_v1_Base ]; then
    mv /root/f5-tts-models/F5TTS_v1_Base/F5TTS_v1_Base/* /root/f5-tts-models/F5TTS_v1_Base/
    rmdir /root/f5-tts-models/F5TTS_v1_Base/F5TTS_v1_Base
fi

echo "=== Models ready ==="
ls -lh /root/f5-tts-models/F5TTS_v1_Base/
ls -lh /root/f5-tts-models/vocos-mel-24khz/

echo "=== Running synthesis ==="
# Fix the run_syn.py to use GPU
sed -i 's/DEVICE = "cpu"/DEVICE = "cuda"/g' /root/run_syn.py
python3 /root/run_syn.py

echo "=== DONE ==="
ls -lh /root/output/
