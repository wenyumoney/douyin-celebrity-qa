# 抖音名人圆桌沙龙 — AI 视频自动生成系统

CLI pipeline that turns a user topic into a 3-5 minute roundtable video of 5 celebrities (Trump, Obama, Musk, Morgan Freeman, Biden) speaking English with Chinese subtitles.

**Spec:** `D:\docs\superpowers\specs\2026-06-23-douyin-celebrity-voice-qa-design.md`
**Plan:** `D:\docs\superpowers\plans\2026-06-23-douyin-celebrity-voice-qa.md`

## Usage

```bash
# Full pipeline run
python steps/pipeline.py --topic "What will AI look like in 2030?"

# Force overwrite existing output
python steps/pipeline.py --topic "Coffee or tea?" --force

# Run all tests
python -m pytest tests/ -v
```

## Requirements

- Python 3.12
- DeepSeek API key (set via environment variable)
- Edge TTS (`pip install edge-tts`)
- HyperFrames CLI v0.6.80
- RVC models downloaded to `models/rvc/{celebrity}/` (see Task 3)

## Project Structure

```
celebrities/   — Persona prompts + reference quotes (text content)
models/rvc/    — Downloaded RVC voice model weights (gitignored)
prompts/       — System prompt templates
schemas/       — JSON Schema files (dialogue, manifest)
templates/     — HyperFrames video templates
steps/         — Pipeline step modules (dialogue, portraits, synthesis, pipeline)
preflight/     — Pre-flight validation modules
tests/         — Test suite
output/        — Generated MP4 videos (gitignored)
temp/          — Temporary files per run (gitignored)
```

## Disclaimer

AI-generated parody, for entertainment only. 仅供娱乐，AI 生成。
