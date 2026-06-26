"""PIL 2.5D Roundtable — pseudo-3D roundtable video via PIL frames + FFmpeg."""
import json, os, subprocess, sys, tempfile, shutil
from textwrap import fill
from PIL import Image, ImageDraw, ImageFont

# Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "do-we-really-need-smarter-ai-or-is-it-good-enough-already"
AUDIO_DIR = os.path.join(PROJECT_ROOT, "temp", SLUG, "audio_f5_v2")
DIALOGUE_PATH = os.path.join(PROJECT_ROOT, "temp", SLUG, "dialogue.json")
OUT_DIR = os.path.join(PROJECT_ROOT, "output")
os.makedirs(OUT_DIR, exist_ok=True)

# Canvas
W, H = 1080, 1920
BG = (10, 14, 26)

# Celebrity config: [x, y, radius, depth_scale, color, label]
CELEBS = {
    "biden":   [540, 1060, 80, 1.0, (76, 175, 80),   "Joe Biden"],
    "freeman": [230, 980,  72, 0.88,(255, 215, 0),   "Morgan Freeman"],
    "musk":    [850, 980,  72, 0.88,(176, 176, 176), "Elon Musk"],
    "trump":   [310, 860,  62, 0.75,(255, 107, 53),  "Donald Trump"],
    "obama":   [770, 860,  62, 0.75,(77, 166, 255),  "Barack Obama"],
}

# Depth shading: closer = brighter
def shade(color, depth):
    return tuple(int(c * (0.55 + 0.45 * depth)) for c in color)

# Fonts
def get_fonts():
    for path in ["C:/Windows/Fonts/calibri.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if os.path.exists(path):
            try:
                return (ImageFont.truetype(path, size) for size in [56, 34, 28, 24, 400])
            except:
                break
    d = ImageFont.load_default()
    return d, d, d, d, d

def render_frame(speaker, text, frame_path):
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    tfont, bfont, sfont, nfont, bigfont = get_fonts()

    # Background radial glow
    glow = Image.new("RGBA", (W*2, H*2), (0,0,0,0))
    gdraw = ImageDraw.Draw(glow)
    gdraw.ellipse([W-400, 300, W+400, 800], fill=(65,90,119,40))
    gdraw.ellipse([W-800, 0, W+800, 1000], fill=(65,90,119,15))
    img.paste(glow, (-W//2, -H//2), glow)

    # Perspective table (ellipse)
    table_x, table_y, table_rx, table_ry = 540, 1260, 370, 160
    # Table shadow
    for i in range(8, 0, -1):
        alpha = 20 - i*2
        draw.ellipse([table_x-table_rx-i, table_y-table_ry-i//2,
                     table_x+table_rx+i, table_y+table_ry+i//2],
                    fill=(0,0,0), outline=None)
    # Table surface
    draw.ellipse([table_x-table_rx, table_y-table_ry,
                 table_x+table_rx, table_y+table_ry],
                fill=(20, 30, 48))
    # Table rim
    draw.ellipse([table_x-table_rx, table_y-table_ry,
                 table_x+table_rx, table_y+table_ry],
                outline=(65, 90, 119), width=3)
    # Table inner highlight
    draw.ellipse([table_x-table_rx+40, table_y-table_ry+20,
                 table_x+table_rx-40, table_y+table_ry-10],
                outline=(65, 90, 119, 80), width=1)

    # Seat connectors (vertical lines from avatar to table)
    for name, (cx, cy, r, depth, color, label) in CELEBS.items():
        dcolor = shade(color, depth)
        # Line from avatar bottom to table
        table_contact_y = table_y - table_ry + (cx - (table_x - table_rx)) / (2*table_rx) * 2*table_ry * 0.3
        draw.line([cx, cy + r, cx, cy + r + 40], fill=dcolor+(60,), width=2)

    # Table glow spots for each seat
    for name, (cx, cy, r, depth, color, label) in CELEBS.items():
        spot_y = table_y - table_ry*0.3
        spot_intensity = 30 if name == speaker else 8
        dcolor = shade(color, depth)
        draw.ellipse([cx-25, spot_y-10, cx+25, spot_y+10], fill=dcolor+(spot_intensity,))

    # Avatars
    for name, (cx, cy, r, depth, color, label) in CELEBS.items():
        is_speaking = (name == speaker)
        dcolor = shade(color, depth)
        offset_y = -25 if is_speaking else 0
        actual_r = int(r + (6 if is_speaking else 0))

        # Glow ring when speaking
        if is_speaking:
            for i in range(6, 1, -1):
                alpha = int(60 - i*10)
                draw.ellipse([cx-actual_r-i*3, cy+offset_y-actual_r-i*3,
                             cx+actual_r+i*3, cy+offset_y+actual_r+i*3],
                            outline=color+(alpha,), width=2)

        # Avatar circle
        draw.ellipse([cx-actual_r, cy+offset_y-actual_r,
                     cx+actual_r, cy+offset_y+actual_r],
                    fill=color+(220,))
        # Inner highlight
        draw.ellipse([cx-actual_r+10, cy+offset_y-actual_r+10,
                     cx+actual_r-10, cy+offset_y+actual_r-10],
                    fill=(255,255,255,25))

        # Initial letter
        letter = name[0].upper()
        lbox = draw.textbbox((0,0), letter, font=bigfont)
        lw, lh = lbox[2]-lbox[0], lbox[3]-lbox[1]
        draw.text((cx-lw//2, cy+offset_y-lh//2), letter,
                 fill=(255,255,255), font=bigfont)
        # Name label
        nbox = draw.textbbox((0,0), label, font=nfont)
        nw, nh = nbox[2]-nbox[0], nbox[3]-nbox[1]
        draw.text((cx-nw//2, cy+offset_y+actual_r+15), label,
                 fill=(255,255,255,200), font=nfont)

    # Subtitle bar
    sub_color = CELEBS[speaker][4]
    sub_bg = Image.new("RGBA", (W, 280), (0,0,0,0))
    sdraw = ImageDraw.Draw(sub_bg)
    sdraw.rectangle([40, 0, W-40, 280], fill=(10,14,26,200))
    sdraw.rectangle([40, 0, W-40, 280], outline=sub_color+(100,), width=2)
    img.paste(sub_bg, (0, H-300), sub_bg)

    # Speaker name
    spk_name = CELEBS[speaker][5]
    snbox = draw.textbbox((0,0), spk_name, font=tfont)
    snw = snbox[2]-snbox[0]
    draw.text(((W-snw)//2, H-280), spk_name, fill=sub_color, font=tfont)

    # Dialogue text
    lines = fill(text, width=48)
    draw.multiline_text((100, H-220), lines, fill=(224,225,221),
                        font=bfont, align="center")

    img.save(frame_path, "PNG")

# Main
with open(DIALOGUE_PATH, encoding="utf-8") as f:
    dialogue = json.load(f)
rounds = dialogue["rounds"]
topic = dialogue.get("topic", "AI Roundtable")

tmpdir = tempfile.mkdtemp(prefix="r25d_")
segments = []
print(f"{len(rounds)} rounds")

# Title card
title_img = Image.new("RGB", (W, H), BG)
tdraw = ImageDraw.Draw(title_img)
tfont, bfont, _, _, _ = get_fonts()
tdraw.text((W//2-200, 600), "AI Roundtable", fill=(255,255,255), font=tfont)
tdraw.text((W//2-350, 720), topic[:60], fill=(119,141,169), font=bfont)
title_path = os.path.join(tmpdir, "title.png")
title_img.save(title_path, "PNG")
title_seg = os.path.join(tmpdir, "title.mp4")
subprocess.run(["ffmpeg","-y","-loop","1","-i",title_path,"-f","lavfi","-i",
    "anullsrc=r=24000:cl=mono","-c:v","libx264","-preset","ultrafast","-crf","23",
    "-pix_fmt","yuv420p","-c:a","aac","-b:a","128k","-ar","24000","-t","3","-shortest",
    title_seg], capture_output=True, timeout=30)
segments.append(title_seg)
print("Title card done")

for idx, r in enumerate(rounds):
    speaker = r["speaker"]
    text = r["text"]
    audio = os.path.join(AUDIO_DIR, f"{speaker}_{idx:03d}.wav")
    if not os.path.exists(audio):
        print(f"  SKIP {speaker}_{idx:03d}: no audio")
        continue

    frame_path = os.path.join(tmpdir, f"frame_{idx:03d}.png")
    render_frame(speaker, text, frame_path)

    seg_path = os.path.join(tmpdir, f"seg_{idx:03d}.mp4")
    subprocess.run(["ffmpeg","-y","-loop","1","-i",frame_path,"-i",audio,
        "-c:v","libx264","-preset","ultrafast","-crf","23","-pix_fmt","yuv420p",
        "-c:a","aac","-b:a","128k","-ar","24000","-shortest",seg_path],
        capture_output=True, timeout=60)

    if os.path.exists(seg_path) and os.path.getsize(seg_path) > 1024:
        segments.append(seg_path)
        dur = float(subprocess.run(["ffprobe","-v","error","-show_entries",
            "format=duration","-of","default=noprint_wrappers=1:nokey=1",audio],
            capture_output=True, text=True).stdout.strip() or 0)
        print(f"  [{idx+1}/{len(rounds)}] {speaker} ({dur:.1f}s)")

# Concat
concat_list = os.path.join(tmpdir, "concat.txt")
with open(concat_list, "w") as f:
    for seg in segments:
        f.write(f"file '{seg}'\n")

output = os.path.join(OUT_DIR, "roundtable_25d.mp4")
print(f"Concat {len(segments)} segments...")
result = subprocess.run(["ffmpeg","-y","-f","concat","-safe","0","-i",concat_list,
    "-c","copy",output], capture_output=True, timeout=120)
if result.returncode == 0 and os.path.exists(output):
    print(f"DONE: {output} ({os.path.getsize(output)/1024/1024:.1f}MB)")
else:
    print(f"FAILED: {result.stderr.decode()[:500]}")

shutil.rmtree(tmpdir, ignore_errors=True)
