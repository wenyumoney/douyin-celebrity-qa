"""Download models and run synthesis on GPU."""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# Ensure directories
os.makedirs("/root/f5-tts-models/vocos-mel-24khz", exist_ok=True)
os.makedirs("/root/f5-tts-models/F5TTS_v1_Base", exist_ok=True)

# Download vocoder
print("=== Downloading vocoder ===", flush=True)
from huggingface_hub import snapshot_download
snapshot_download("charactr/vocos-mel-24khz", local_dir="/root/f5-tts-models/vocos-mel-24khz")
print("Vocoder done")

# Download F5-TTS model
print("=== Downloading F5-TTS model ===", flush=True)
snapshot_download(
    "SWivid/F5-TTS",
    local_dir="/root/f5-tts-models/F5TTS_v1_Base",
    allow_patterns=["F5TTS_v1_Base/*"]
)
print("Model done")

# Fix nested dir
nested = "/root/f5-tts-models/F5TTS_v1_Base/F5TTS_v1_Base"
if os.path.isdir(nested):
    import shutil
    for f in os.listdir(nested):
        shutil.move(os.path.join(nested, f), "/root/f5-tts-models/F5TTS_v1_Base/")
    os.rmdir(nested)
    print("Fixed model path")

# Verify models
print("\n=== Models ===")
for f in os.listdir("/root/f5-tts-models/F5TTS_v1_Base"):
    path = os.path.join("/root/f5-tts-models/F5TTS_v1_Base", f)
    print(f"  {f}: {os.path.getsize(path)/1024/1024:.0f}MB")
for f in os.listdir("/root/f5-tts-models/vocos-mel-24khz"):
    if f.endswith('.bin'):
        path = os.path.join("/root/f5-tts-models/vocos-mel-24khz", f)
        print(f"  {f}: {os.path.getsize(path)/1024/1024:.0f}MB")

# Fix device to GPU in run script
print("\n=== Running GPU synthesis ===", flush=True)
with open("/root/run_syn.py") as f:
    content = f.read()
content = content.replace('DEVICE = "cpu"', 'DEVICE = "cuda"')
with open("/root/run_syn.py", "w") as f:
    f.write(content)

print("Starting synthesis...", flush=True)
import subprocess
result = subprocess.run(["python3", "/root/run_syn.py"], capture_output=False)
print(f"\nDone. Exit code: {result.returncode}")

# Show output
audio_dir = "/root/celebrity-qa/temp/should-ai-development-be-paused-for-safety/audio"
if os.path.isdir(audio_dir):
    files = sorted([f for f in os.listdir(audio_dir) if f.endswith('.wav')])
    print(f"\nGenerated {len(files)} WAV files:")
    for f in files:
        sz = os.path.getsize(os.path.join(audio_dir, f))
        print(f"  {f}: {sz} bytes")
