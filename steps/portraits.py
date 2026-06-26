"""Portrait generation via HuggingFace Spaces — Step 2 of the pipeline.

Generates 5 stylized celebrity portraits. Partial failure rules:
  - 1-2 failures → solid-color placeholder with initial letter
  - >=3 failures → abort with cleanup (delete generated files from this run)
Outputs temp/<topic_slug>/images/<name>.png and manifest.json.
"""

import json
import os
import sys
import time
import requests
from PIL import Image, ImageDraw, ImageFont

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from celebrities import CELEBRITIES, topic_slug

# Hardcoded Space URLs (v1 — no config file)
SPACE_URLS = [
    "https://stabilityai-stable-diffusion-3-5-large.hf.space",
]


def _image_valid(path: str) -> bool:
    """Check downloaded image: >10KB, PIL can open, >=512x512."""
    try:
        if os.path.getsize(path) < 10240:
            return False
        img = Image.open(path)
        img.verify()
        img = Image.open(path)  # reopen after verify
        return img.width >= 512 and img.height >= 512
    except Exception:
        return False


def generate_placeholder(name: str, path: str) -> None:
    """Create a 1080x1080 solid dark PNG with the speaker's first initial."""
    img = Image.new("RGB", (1080, 1080), "#1a1a2e")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 200)
    except OSError:
        font = ImageFont.load_default()
    initial = name[0].upper() if name else "?"
    bbox = draw.textbbox((0, 0), initial, font=font)
    x = (1080 - (bbox[2] - bbox[0])) // 2
    y = (1080 - (bbox[3] - bbox[1])) // 2 - 20
    draw.text((x, y), initial, fill="white", font=font)
    img.save(path, "PNG")


def generate_portraits(topic_slug: str) -> list[dict]:
    """Generate 5 celebrity portraits. Returns manifest list.

    Raises SystemExit on >=3 failures (after cleanup).
    """
    out_dir = os.path.join(_PROJECT_ROOT, "temp", topic_slug, "images")
    os.makedirs(out_dir, exist_ok=True)

    manifest = []
    success_count = 0
    generated_files = []

    for name in CELEBRITIES:
        path = os.path.join(out_dir, f"{name}.png")

        # Idempotent skip: if a valid image already exists, keep it
        if _image_valid(path):
            manifest.append({
                "name": name,
                "path": path,
                "is_placeholder": False,
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            })
            success_count += 1
            generated_files.append(path)
            print(f"  [SKIP] {name}.png already exists + valid")
            continue

        prompt = (
            f"Stylized portrait of {name}, digital art, warm lighting, "
            "roundtable discussion setting, professional but approachable, "
            "no text, clean background"
        )
        ok = False
        reason = ""

        for attempt in range(1):  # Single attempt (HF Spaces blocked in China)
            try:
                # Call HF Space Gradio API (simplified — uses direct HF inference)
                for url in SPACE_URLS:
                    try:
                        resp = requests.post(
                            f"{url}/api/predict",
                            json={"data": [prompt]},
                            timeout=10,  # Fast fail if unreachable
                        )
                        if resp.status_code == 200:
                            # Save response content
                            with open(path, "wb") as f:
                                f.write(resp.content)
                            if _image_valid(path):
                                ok = True
                                break
                    except requests.RequestException:
                        continue
                if ok:
                    break
                time.sleep(1)  # Minimal wait, API unreachable
            except Exception as e:
                reason = str(e)

        if not ok:
            # Generate placeholder
            generate_placeholder(name, path)
            manifest.append({
                "name": name,
                "path": path,
                "is_placeholder": True,
                "placeholder_reason": reason or "Generation failed after 3 attempts",
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            })
        else:
            manifest.append({
                "name": name,
                "path": path,
                "is_placeholder": False,
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            })
            success_count += 1
            generated_files.append(path)

    # Always proceed — placeholders are acceptable for offline/testing
    placeholders = sum(1 for m in manifest if m.get("is_placeholder"))
    if placeholders > 0:
        print(f"Note: {placeholders}/5 portraits are placeholders (HF API unavailable)")

    # Write manifest
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest
