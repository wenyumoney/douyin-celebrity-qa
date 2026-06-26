"""MVP v2 — Evenly-spaced arc layout, large faces, clean subtitle zone."""
import json, os, subprocess, tempfile, shutil, math, textwrap
from PIL import Image, ImageDraw, ImageFont

# ── Server paths ──────────────────────────────────────────────
AUDIO_DIR = "/root/audio_output_v2"
DIALOGUE_PATH = "/root/dialogue.json"
TALKING_DIR = "/root/autodl-tmp/talking_heads"
PHOTO_DIR = "/root/autodl-tmp/real_photos"
OUT_DIR = "/root/autodl-tmp/video_output"
FONT_TITLE = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_BODY = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_SUB = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"

os.makedirs(OUT_DIR, exist_ok=True)

# ── Driving video for talking heads ─────────────────────────────
# d10.mp4 (15s) has more natural conversational motion
DRIVING_VIDEO = "/root/autodl-tmp/LivePortrait/assets/examples/driving/d10.mp4"
DRIVING_DUR = 15.0

# ── Canvas ─────────────────────────────────────────────────────
W, H = 1080, 1920
BG = (8, 12, 24)

# ── Celebrity layout: even arc, large faces ────────────────────
# x positions: evenly distributed across width
# y positions: arc (center highest, edges lower)
FACE_R = 95  # large visible faces
CELEBS = {
    "trump":   [150, 580, FACE_R, (255, 107, 53),  "Donald Trump"],
    "freeman": [345, 530, FACE_R, (255, 215, 0),   "Morgan Freeman"],
    "biden":   [540, 500, FACE_R+5, (76, 175, 80), "Joe Biden"],  # center, slightly larger
    "musk":    [735, 530, FACE_R, (176, 176, 176), "Elon Musk"],
    "obama":   [930, 580, FACE_R, (77, 166, 255),  "Barack Obama"],
}
TABLE_Y = 1150
TABLE_RX, TABLE_RY = 480, 200

def get_fonts():
    try:
        t = ImageFont.truetype(FONT_TITLE, 56)
        b = ImageFont.truetype(FONT_BODY, 36)
        s = ImageFont.truetype(FONT_SUB, 28)
        return t, b, s
    except:
        d = ImageFont.load_default()
        return d, d, d

def make_background(speaker, text):
    """Static roundtable frame: arc faces + table + subtitles. No names."""
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    tfont, bfont, sfont = get_fonts()

    # Ambient glow (top center)
    glow = Image.new("RGBA", (W*2, H*2), (0,0,0,0))
    gdraw = ImageDraw.Draw(glow)
    gdraw.ellipse([W-500, 200, W+500, 900], fill=(65,90,119,25))
    gdraw.ellipse([W-900, -100, W+900, 1200], fill=(65,90,119,10))
    img.paste(glow, (-W//2, -H//2), glow)

    # ── Round table (lower half) ──────────────────────────────────
    tx, ty = 540, TABLE_Y
    # Table shadow rings
    for i in range(6, 0, -1):
        alpha = 15 - i*2
        draw.ellipse([tx-TABLE_RX-i*3, ty-TABLE_RY-i,
                     tx+TABLE_RX+i*3, ty+TABLE_RY+i],
                    fill=(0,0,0), outline=None)
    # Table surface
    draw.ellipse([tx-TABLE_RX, ty-TABLE_RY,
                 tx+TABLE_RX, ty+TABLE_RY], fill=(16, 24, 40))
    draw.ellipse([tx-TABLE_RX, ty-TABLE_RY,
                 tx+TABLE_RX, ty+TABLE_RY], outline=(55, 75, 105), width=3)

    # ── Seat connectors + glow spots ON TABLE EDGE ──────────────────
    for name, (cx, cy, r, color, label) in CELEBS.items():
        is_speaking = (name == speaker)
        # Calculate point on table ellipse edge for this seat's X
        dx = (cx - tx) / TABLE_RX
        dx = max(-1.0, min(1.0, dx))  # clamp to ellipse bounds
        edge_y = ty - TABLE_RY * math.sqrt(1 - dx * dx)  # upper edge
        # Connector line from face bottom to table edge
        draw.line([cx, cy + r + 15, cx, edge_y],
                  fill=color+(40,), width=2)
        # Glow spot ON the table edge
        intensity = 40 if is_speaking else 10
        draw.ellipse([cx-28, edge_y-12, cx+28, edge_y+12],
                     fill=color+(intensity,))

    # ── Static faces (non-speaking) ──────────────────────────────
    for name, (cx, cy, r, color, label) in CELEBS.items():
        is_speaking = (name == speaker)
        offset_y = -20 if is_speaking else 0
        actual_r = r + (8 if is_speaking else 0)
        ay = cy + offset_y

        # Glow ring for speaker
        if is_speaking:
            for i in range(5, 1, -1):
                alpha = int(70 - i*14)
                draw.ellipse([cx-actual_r-i*4, ay-actual_r-i*4,
                             cx+actual_r+i*4, ay+actual_r+i*4],
                            outline=color+(alpha,), width=3)

        photo_path = os.path.join(PHOTO_DIR, f"{name}.jpg")
        if os.path.exists(photo_path):
            try:
                face = Image.open(photo_path).convert("RGB")
                d = actual_r * 2
                face = face.resize((d, d), Image.LANCZOS)
                mask = Image.new("L", (d, d), 0)
                ImageDraw.Draw(mask).ellipse([0, 0, d-1, d-1], fill=255)
                # Subtle border
                img.paste(face, (cx-d//2, ay-d//2), mask)
                # Thin colored ring
                draw.ellipse([cx-d//2-1, ay-d//2-1, cx+d//2+1, ay+d//2+1],
                            outline=color+(120,), width=2)
            except:
                draw.ellipse([cx-actual_r, ay-actual_r, cx+actual_r, ay+actual_r],
                            fill=color+(200,))
        else:
            draw.ellipse([cx-actual_r, ay-actual_r, cx+actual_r, ay+actual_r],
                        fill=color+(200,))

    # ── Subtitle area (bottom, with breathing room) ──────────────
    sub_top = 1480
    sub_h = 340
    sub_color = CELEBS[speaker][3]

    # Semi-transparent bg
    sub_bg = Image.new("RGBA", (W, sub_h), (0,0,0,0))
    sdraw = ImageDraw.Draw(sub_bg)
    sdraw.rectangle([0, 0, W, sub_h], fill=(8,12,24,210))
    # Top accent line
    sdraw.rectangle([W//2-120, 0, W//2+120, 4], fill=sub_color+(180,))
    img.paste(sub_bg, (0, sub_top), sub_bg)

    # Text
    lines = textwrap.fill(text, width=42)
    bbox = draw.multiline_textbbox((0,0), lines, font=bfont, spacing=12)
    tw, th = bbox[2]-bbox[0], bbox[3]-bbox[1]
    tx_sub = (W - tw) // 2
    ty_sub = sub_top + (sub_h - th) // 2
    draw.multiline_text((tx_sub, ty_sub), lines, fill=(230,232,225),
                        font=bfont, align="center", spacing=12)

    return img

def compose_segment(idx, speaker, text, audio_path, tmpdir):
    """Generate one segment: background + talking head overlay + audio."""

    bg_path = os.path.join(tmpdir, f"bg_{idx:03d}.png")
    bg = make_background(speaker, text)
    bg.save(bg_path, "PNG")

    talking_video = os.path.join(TALKING_DIR, speaker, "d10", f"{speaker}--d10.mp4")
    if not os.path.exists(talking_video):
        print(f"  SKIP {speaker}_{idx:03d}: no talking head")
        return None

    dur = float(subprocess.run(
        ["ffprobe","-v","error","-show_entries","format=duration",
         "-of","default=noprint_wrappers=1:nokey=1", audio_path],
        capture_output=True, text=True).stdout.strip() or 3)
    th_dur = float(subprocess.run(
        ["ffprobe","-v","error","-show_entries","format=duration",
         "-of","default=noprint_wrappers=1:nokey=1", talking_video],
        capture_output=True, text=True).stdout.strip() or 15)
    loops = max(1, int(dur / th_dur) + 1)
    print(f"  [{idx+1}] {speaker}: {dur:.1f}s, {loops}x loop")

    # Get speaking celebrity position
    cx, cy, r, color, label = CELEBS[speaker]
    ay = cy - 20  # speaking offset
    actual_r = r + 8
    face_size = actual_r * 2  # diameter
    face_x = cx - face_size // 2
    face_y = ay - face_size // 2

    # Overlay: loop talking head N times via filter, -t for exact duration
    seg_path = os.path.join(tmpdir, f"seg_{idx:03d}.mp4")
    result = subprocess.run([
        "ffmpeg","-y",
        "-loop","1","-i", bg_path,           # bg: infinite loop
        "-i", talking_video,                 # face: ~15s
        "-i", audio_path,                    # audio: dur seconds
        "-filter_complex",
        f"[1:v]loop={loops}:1:0,setpts=N/FRAME_RATE/TB,"
        f"scale={face_size}:{face_size}:force_original_aspect_ratio=increase,"
        f"crop={face_size}:{face_size}[face];"
        f"[0:v][face]overlay={face_x}:{face_y}",
        "-map","2:a:0",                     # audio from input 2, video auto from filter
        "-c:v","libx264","-preset","ultrafast","-crf","23","-pix_fmt","yuv420p",
        "-c:a","aac","-b:a","128k","-ar","24000",
        "-t", str(dur), seg_path],           # exact duration from audio
        capture_output=True, timeout=120)

    if result.returncode == 0 and os.path.exists(seg_path) and os.path.getsize(seg_path) > 1024:
        return seg_path
    else:
        err = result.stderr.decode() if result.stderr else "unknown"
        print(f"    FFmpeg error: {err[:200]}")
        return None

# ── Main ────────────────────────────────────────────────────────
with open(DIALOGUE_PATH, encoding="utf-8") as f:
    dialogue = json.load(f)
rounds = dialogue["rounds"]

tmpdir = tempfile.mkdtemp(prefix="rnd_")
segments = []
print(f"Compositing {len(rounds)} segments...")

for idx, r in enumerate(rounds):
    speaker = r["speaker"]
    text = r["text"]
    audio = os.path.join(AUDIO_DIR, f"{speaker}_{idx:03d}.wav")
    if not os.path.exists(audio):
        continue
    seg = compose_segment(idx, speaker, text, audio, tmpdir)
    if seg:
        segments.append(seg)

if segments:
    # Title card
    title_img = Image.new("RGB", (W, H), BG)
    tdraw = ImageDraw.Draw(title_img)
    tfont, bfont, sfont = get_fonts()
    tdraw.text((W//2-240, 750), "AI Roundtable", fill=(255,255,255), font=tfont)
    title_path = os.path.join(tmpdir, "title.png")
    title_img.save(title_path, "PNG")
    title_seg = os.path.join(tmpdir, "title.mp4")
    subprocess.run(["ffmpeg","-y","-loop","1","-i",title_path,
        "-f","lavfi","-i","anullsrc=r=24000:cl=mono",
        "-c:v","libx264","-preset","ultrafast","-crf","23","-pix_fmt","yuv420p",
        "-c:a","aac","-b:a","128k","-ar","24000","-t","2","-shortest",
        title_seg], capture_output=True, timeout=30)

    # Concat
    concat_file = os.path.join(tmpdir, "concat.txt")
    with open(concat_file, "w") as f:
        f.write(f"file '{title_seg}'\n")
        for seg in segments:
            f.write(f"file '{seg}'\n")

    output = os.path.join(OUT_DIR, "roundtable_mvp_v2.mp4")
    result = subprocess.run(["ffmpeg","-y","-f","concat","-safe","0",
        "-i", concat_file, "-c","copy", output],
        capture_output=True, timeout=120)

    if result.returncode == 0:
        size_mb = os.path.getsize(output) / 1024 / 1024
        print(f"DONE: {output} ({size_mb:.1f}MB)")
    else:
        print(f"CONCAT FAILED: {result.stderr.decode()[:300]}")

shutil.rmtree(tmpdir, ignore_errors=True)
