"""Generate short talking head videos for all 5 celebrities using LivePortrait."""
import json, os, subprocess

AUDIO_DIR = "/root/audio_output_v2"
MODEL_DIR = "/root/autodl-tmp/LivePortrait"
PHOTO_DIR = "/root/autodl-tmp/real_photos"
OUT_DIR = "/root/autodl-tmp/talking_heads"
DRIVING_VIDEO = f"{MODEL_DIR}/assets/examples/driving/d10.mp4"  # 15s, natural talking
VENV_PYTHON = "/root/autodl-tmp/liveportrait_venv/bin/python"

os.makedirs(OUT_DIR, exist_ok=True)

# Output subdirectory per driving video
DRIVING_NAME = os.path.splitext(os.path.basename(DRIVING_VIDEO))[0]  # "d10"

celebrities = ["trump", "obama", "musk", "freeman", "biden"]
for celeb in celebrities:
    photo = os.path.join(PHOTO_DIR, f"{celeb}.jpg")
    if not os.path.exists(photo):
        print(f"  SKIP {celeb}: no photo")
        continue

    out_dir = os.path.join(OUT_DIR, celeb, DRIVING_NAME)
    os.makedirs(out_dir, exist_ok=True)
    cmd = [VENV_PYTHON, f"{MODEL_DIR}/inference.py", "-s", photo, "-d", DRIVING_VIDEO, "-o", out_dir]
    print(f"  Processing {celeb} (d10)...")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode == 0:
        for f in sorted(os.listdir(out_dir)):
            if f.endswith(".mp4"):
                size = os.path.getsize(os.path.join(out_dir, f)) // 1024
                dur = float(subprocess.run(
                    ["ffprobe","-v","error","-show_entries","format=duration",
                     "-of","default=noprint_wrappers=1:nokey=1",
                     os.path.join(out_dir, f)],
                    capture_output=True, text=True).stdout.strip() or 0)
                print(f"    {f}: {dur:.1f}s, {size}KB")
    else:
        print(f"    FAIL: {result.stderr[-300:]}")

print("\nAll talking heads (d10) generated!")
for celeb in celebrities:
    d = os.path.join(OUT_DIR, celeb, DRIVING_NAME)
    if os.path.isdir(d):
        for f in sorted(os.listdir(d)):
            print(f"  {d}/{f}")
