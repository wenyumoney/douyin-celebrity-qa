# Spec: 抖音名人圆桌沙龙 — AI 视频自动生成系统

**Created**: 2026-06-23
**Status**: final
**Project**: douyin-celebrity-qa
**Plan**: .claude/plan.md

## Requirements

### Functional

- [REQ-1] CLI input topic → fully automated 3-5 min video
- [REQ-2] 5 celebrities (Trump, Obama, Musk, Morgan Freeman, Biden) English dialogue + Chinese subtitles
- [REQ-3] AI-generated stylized portraits + cloned voices + dynamic subtitles + speaker switching
- [REQ-4] Within DeepSeek free tier (≤80,000 tokens/run)
- [REQ-5] 9:16 vertical MP4 output

### Non-Functional

- All external dependencies validated before token spend (pre-flight)
- Atomic filesystem lock prevents concurrent runs
- Idempotent skip for voice synthesis
- Versioned output (default) or --force overwrite

## Data Model

See `schemas/dialogue.schema.json` and `schemas/manifest.schema.json`

## API Contract

- DeepSeek API: dialogue generation (chat completions)
- HuggingFace Spaces: portrait generation (Gradio), RVC inference
- Edge TTS: `en-US-GuyNeural` voice → 40kHz WAV

## Edge Cases

- [ ] Empty/whitespace topic → rejected by pre-flight
- [ ] Chinese-only topic → MD5 fallback slug + advisory warning
- [ ] Content moderation refusal → abort before generation tokens
- [ ] HF Space timeout → retry 3x, placeholder on partial failure
- [ ] Process crash → stale lock reclaimed via PID+TLL detection
