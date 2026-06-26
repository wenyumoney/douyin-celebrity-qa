"""Download 30-second reference audio clips for all 5 celebrities.

Uses yt-dlp to search YouTube and download clean speech clips.
Requires VPN/proxy access to YouTube.

Run with proxy:
    set HTTP_PROXY=http://127.0.0.1:7890
    set HTTPS_PROXY=http://127.0.0.1:7890
    python scripts/download_reference_audio.py

Output: models/reference/<speaker>.wav (5 files, ~30s each, 24kHz mono)
"""

import os
import subprocess
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REF_DIR = os.path.join(_PROJECT_ROOT, "models", "reference")

# Celebrity search queries and output filenames
CELEBRITIES = [
    {
        "name": "trump",
        "search": "Donald Trump speech clip clean no music official",
        "description": "Trump campaign/rally speech, 30 sec",
    },
    {
        "name": "obama",
        "search": "Barack Obama speech excerpt clean audio no music official",
        "description": "Obama official speech, 30 sec",
    },
    {
        "name": "musk",
        "search": "Elon Musk interview clip clean speech no music TED",
        "description": "Musk interview/presentation, 30 sec",
    },
    {
        "name": "biden",
        "search": "Joe Biden official speech clean audio no music White House",
        "description": "Biden official address, 30 sec",
    },
    {
        "name": "freeman",
        "search": "Morgan Freeman narration speech clean no music interview",
        "description": "Freeman narration/interview, 30 sec",
    },
]


def download_reference(name: str, search: str) -> bool:
    """Download a single reference audio clip from YouTube."""
    out_template = os.path.join(_REF_DIR, f"{name}.%(ext)s")
    final_path = os.path.join(_REF_DIR, f"{name}.wav")

    if os.path.isfile(final_path) and os.path.getsize(final_path) > 10000:
        print(f"  [SKIP] {final_path} exists ({(os.path.getsize(final_path)/1024):.0f}KB)")
        return True

    cmd = [
        "yt-dlp",
        "--extract-audio",
        "--audio-format", "wav",
        "--postprocessor-args", "ffmpeg:-ac 1 -ar 24000 -sample_fmt s16",
        "--max-filesize", "20M",
        "--match-filter", "duration < 180",
        "-o", out_template,
        f"ytsearch:{search}",
    ]

    try:
        print(f"  Searching: {search}")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120, cwd=_REF_DIR)
        if result.returncode != 0:
            print(f"  ERROR: {result.stderr[-300:]}")
            return False

        # Find the downloaded file and rename to standard name
        for f in os.listdir(_REF_DIR):
            if f.startswith(name) and f.endswith('.wav') and f != f"{name}.wav":
                src = os.path.join(_REF_DIR, f)
                os.rename(src, final_path)
                size_kb = os.path.getsize(final_path) // 1024
                print(f"  [OK] {final_path} ({size_kb}KB)")
                return True

        print(f"  [WARN] No output file found for {name}")
        return False
    except subprocess.TimeoutExpired:
        print(f"  [TIMEOUT] Download took too long")
        return False


def main():
    os.makedirs(_REF_DIR, exist_ok=True)

    print("=" * 60)
    print("Downloading Celebrity Reference Audio (YouTube)")
    print(f"Output: {_REF_DIR}")
    print("=" * 60)

    success = 0
    for celeb in CELEBRITIES:
        print(f"\n[{celeb['name']}] {celeb['description']}")
        if download_reference(celeb["name"], celeb["search"]):
            success += 1

    print(f"\n{'=' * 60}")
    print(f"Downloaded {success}/{len(CELEBRITIES)} reference audio files")
    print(f"Check: {_REF_DIR}")
    if success < len(CELEBRITIES):
        print(f"Missing: {len(CELEBRITIES) - success} files — retry with VPN/proxy")
    print("=" * 60)


if __name__ == "__main__":
    main()
