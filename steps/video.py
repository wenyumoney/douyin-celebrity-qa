"""Video composition — PIL text rendering + FFmpeg encoding (Step 4).

Uses PIL/Pillow to render text onto frames (avoids FFmpeg drawtext segfault),
then FFmpeg for fast video encoding and concat.

Output: 1080x1920 (9:16 vertical) MP4 for Douyin.
"""

import json
import os
import subprocess
import sys
import tempfile
from textwrap import fill

from PIL import Image, ImageDraw, ImageFont

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

CANVAS_W = 1080
CANVAS_H = 1920
BG_COLOR = (10, 10, 26)

SPEAKER_LABELS = {
    "trump": "Donald Trump",
    "obama": "Barack Obama",
    "musk": "Elon Musk",
    "freeman": "Morgan Freeman",
    "biden": "Joe Biden",
}

SPEAKER_COLORS = {
    "trump": (255, 107, 53),
    "obama": (77, 166, 255),
    "musk": (176, 176, 176),
    "freeman": (255, 215, 0),
    "biden": (76, 175, 80),
}

FONT_TTF = "C:/Windows/Fonts/calibri.ttf"
FONT_CN_TTF = "C:/Windows/Fonts/msyh.ttc"  # Microsoft YaHei — supports Chinese


def _load_fonts():
    """Load font handles. Returns (title_font, body_font, cn_font, small_font)."""
    try:
        title = ImageFont.truetype(FONT_TTF, 48)
        body = ImageFont.truetype(FONT_TTF, 28)
        cn = ImageFont.truetype(FONT_CN_TTF, 40)
        small = ImageFont.truetype(FONT_TTF, 24)
    except OSError:
        title = body = cn = small = ImageFont.load_default()
    return title, body, cn, small


def _render_frame(speaker: str, text_en: str, text_zh: str,
                  portrait_path: str) -> Image.Image:
    """Render a single frame with portrait, speaker name, and subtitles."""
    img = Image.new("RGB", (CANVAS_W, CANVAS_H), BG_COLOR)
    draw = ImageDraw.Draw(img)
    title_font, body_font, cn_font, small_font = _load_fonts()

    color = SPEAKER_COLORS.get(speaker, (255, 255, 255))
    label = SPEAKER_LABELS.get(speaker, speaker)

    # Portrait (centered, y=150, max 900x900)
    try:
        portrait = Image.open(portrait_path).convert("RGB")
        portrait = portrait.resize((900, 900), Image.LANCZOS)
        img.paste(portrait, ((CANVAS_W - 900) // 2, 150))
    except Exception:
        pass

    # Speaker label at y=1100
    label_w = draw.textlength(label, font=title_font)
    draw.text(((CANVAS_W - label_w) // 2, 1100), label, fill=color, font=title_font)

    # English text — positioned below speaker label, with adaptive spacing
    en_lines = fill(text_en, width=55)
    en_bbox = draw.multiline_textbbox((0, 0), en_lines, font=body_font)
    en_w, en_h = en_bbox[2] - en_bbox[0], en_bbox[3] - en_bbox[1]
    en_y = 1180
    draw.multiline_text(
        ((CANVAS_W - en_w) // 2, en_y),
        en_lines, fill=(255, 255, 255), font=body_font,
        align="center",
    )

    # Chinese text — placed below English with safe bottom margin
    if text_zh:
        zh_font = ImageFont.truetype(FONT_CN_TTF, 36) if os.path.exists(FONT_CN_TTF) else cn_font
        zh_lines = fill(text_zh, width=32)
        zh_bbox = draw.multiline_textbbox((0, 0), zh_lines, font=zh_font)
        zh_w, zh_h = zh_bbox[2] - zh_bbox[0], zh_bbox[3] - zh_bbox[1]
        # Place Chinese text 60px below the bottom of English text
        zh_y = en_y + en_h + 60
        # Safety: if Chinese text would overflow the bottom, move it up
        max_zh_y = CANVAS_H - zh_h - 60
        if zh_y + zh_h > CANVAS_H - 60:
            zh_y = max_zh_y
        draw.multiline_text(
            ((CANVAS_W - zh_w) // 2, zh_y),
            zh_lines, fill=(255, 221, 87), font=zh_font,
            align="center",
        )

    return img


def _render_title_card(topic: str) -> Image.Image:
    """Render the title card frame."""
    img = Image.new("RGB", (CANVAS_W, CANVAS_H), BG_COLOR)
    draw = ImageDraw.Draw(img)
    t_font, b_font, _, s_font = _load_fonts()

    title_text = "AI 圆桌沙龙"
    tw = draw.textlength(title_text, font=ImageFont.truetype(FONT_TTF, 72))
    draw.text(((CANVAS_W - tw) // 2, 400), title_text,
              fill=(255, 255, 255),
              font=ImageFont.truetype(FONT_TTF, 72) if os.path.exists(FONT_TTF) else t_font)

    topic_short = topic[:80]
    top_w = draw.textlength(topic_short, font=b_font)
    draw.text(((CANVAS_W - top_w) // 2, 560), topic_short,
              fill=(204, 204, 204), font=b_font)

    disc = "AI 生成 仅供娱乐"
    dw = draw.textlength(disc, font=s_font)
    draw.text(((CANVAS_W - dw) // 2, 740), disc,
              fill=(136, 136, 136), font=s_font)

    return img


def _render_end_card() -> Image.Image:
    """Render the end card frame."""
    img = Image.new("RGB", (CANVAS_W, CANVAS_H), BG_COLOR)
    draw = ImageDraw.Draw(img)
    t_font, _, _, _ = _load_fonts()
    end_text = "— End —"
    ew = draw.textlength(end_text, font=t_font)
    draw.text(((CANVAS_W - ew) // 2, 900), end_text,
              fill=(136, 136, 136), font=t_font)
    return img


def _generate_placeholder_portrait(speaker: str, out_path: str) -> None:
    """Generate a 1080x1080 placeholder portrait for a speaker."""
    img = Image.new("RGB", (1080, 1080), (26, 26, 46))
    draw = ImageDraw.Draw(img)
    color = SPEAKER_COLORS.get(speaker, (255, 255, 255))

    initial = speaker[0].upper()
    try:
        font_big = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 400)
    except OSError:
        font_big = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), initial, font=font_big)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((1080 - tw) // 2, (1080 - th) // 2 - 50),
              initial, fill=color, font=font_big)

    label = SPEAKER_LABELS.get(speaker, speaker)
    try:
        font_name = ImageFont.truetype("C:/Windows/Fonts/calibri.ttf", 50)
    except OSError:
        font_name = font_big
    bbox2 = draw.textbbox((0, 0), label, font=font_name)
    nw, nh = bbox2[2] - bbox2[0], bbox2[3] - bbox2[1]
    draw.text(((1080 - nw) // 2, 900), label, fill=color, font=font_name)

    img.save(out_path, "PNG")


def compose_video(dialogue_path: str, topic_slug: str, audio_dir: str,
                  portrait_dir: str) -> str:
    """Compose the final video from dialogue + audio + portraits."""
    with open(dialogue_path, encoding="utf-8") as f:
        dialogue = json.load(f)

    rounds = dialogue.get("rounds", [])
    topic = dialogue.get("topic", "AI Roundtable")
    out_dir = os.path.join(_PROJECT_ROOT, "output")
    os.makedirs(out_dir, exist_ok=True)
    output_path = os.path.join(out_dir, f"{topic_slug}.mp4")

    if not rounds:
        print("Video: no dialogue rounds", file=sys.stderr)
        return ""

    # 1. Generate portraits
    os.makedirs(portrait_dir, exist_ok=True)
    for speaker in set(r["speaker"] for r in rounds):
        p_path = os.path.join(portrait_dir, f"{speaker}.png")
        if not os.path.exists(p_path):
            print(f"  Portrait: {speaker}")
            _generate_placeholder_portrait(speaker, p_path)

    # 2. Render title card
    tmpdir = tempfile.mkdtemp(prefix=f"rvc_video_{topic_slug}_")
    title_img_path = os.path.join(tmpdir, "title.png")
    _render_title_card(topic).save(title_img_path, "PNG")

    # 3. Build each segment as image + audio → MP4 segment
    segment_files = []
    for idx, round_data in enumerate(rounds):
        speaker = round_data["speaker"]
        audio_file = os.path.join(audio_dir, f"{speaker}_{idx:03d}.wav")
        portrait_file = os.path.join(portrait_dir, f"{speaker}.png")

        if not os.path.exists(audio_file):
            print(f"  SKIP: no audio for {speaker}_{idx:03d}", file=sys.stderr)
            continue

        # Render frame image
        frame_path = os.path.join(tmpdir, f"frame_{idx:03d}.png")
        _render_frame(
            speaker,
            round_data["text"],
            round_data.get("text_zh", ""),
            portrait_file,
        ).save(frame_path, "PNG")

        seg_file = os.path.join(tmpdir, f"seg_{idx:03d}.mp4")
        result = subprocess.run([
            "ffmpeg", "-y",
            "-loop", "1", "-i", frame_path,
            "-i", audio_file,
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "96k", "-ar", "24000",
            "-shortest",
            seg_file,
        ], capture_output=True, timeout=120)

        if os.path.exists(seg_file) and os.path.getsize(seg_file) > 1024:
            segment_files.append(seg_file)
            dur = float(subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", audio_file],
                capture_output=True, text=True,
            ).stdout.strip() or 0)
            print(f"  Segment {idx+1}/{len(rounds)}: {speaker} ({dur:.1f}s)")
        else:
            print(f"  FAILED segment {idx}: {result.stderr.decode()[:200]}", file=sys.stderr)

    # 4. End card
    end_img_path = os.path.join(tmpdir, "end.png")
    _render_end_card().save(end_img_path, "PNG")
    end_seg = os.path.join(tmpdir, "end.mp4")
    subprocess.run([
        "ffmpeg", "-y",
        "-loop", "1", "-i", end_img_path,
        "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "96k", "-ar", "24000",
        "-t", "2.0",
        "-shortest",
        end_seg,
    ], capture_output=True, timeout=30)

    # 5. Title segment
    title_seg = os.path.join(tmpdir, "title.mp4")
    subprocess.run([
        "ffmpeg", "-y",
        "-loop", "1", "-i", title_img_path,
        "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "96k", "-ar", "24000",
        "-t", "2.5",
        "-shortest",
        title_seg,
    ], capture_output=True, timeout=30)

    # 6. Concat all segments
    all_segs = []
    if os.path.exists(title_seg):
        all_segs.append(title_seg)
    all_segs.extend(segment_files)
    if os.path.exists(end_seg):
        all_segs.append(end_seg)

    concat_list = os.path.join(tmpdir, "concat.txt")
    with open(concat_list, "w") as f:
        for seg in all_segs:
            f.write(f"file '{seg}'\n")

    print(f"  Concatenating {len(all_segs)} segments...")
    result = subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", concat_list,
        "-c", "copy",
        output_path,
    ], capture_output=True, timeout=300)

    # Cleanup
    import shutil
    shutil.rmtree(tmpdir, ignore_errors=True)

    if result.returncode != 0 or not os.path.exists(output_path):
        print(f"Video: concat failed", file=sys.stderr)
        return ""

    size_mb = os.path.getsize(output_path) / 1024 / 1024
    print(f"Video: {output_path} ({size_mb:.1f} MB)")
    return output_path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic-slug", required=True)
    parser.add_argument("--dialogue")
    parser.add_argument("--audio-dir")
    args = parser.parse_args()

    slug = args.topic_slug
    dialogue_path = args.dialogue or os.path.join(
        _PROJECT_ROOT, "temp", slug, "dialogue.json"
    )
    audio_dir = args.audio_dir or os.path.join(_PROJECT_ROOT, "temp", slug, "audio")
    portrait_dir = os.path.join(_PROJECT_ROOT, "temp", slug, "images")

    compose_video(dialogue_path, slug, audio_dir, portrait_dir)
