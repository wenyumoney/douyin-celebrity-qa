# Plan: 抖音名人圆桌沙龙 — AI 视频自动生成系统

**Created**: 2026-06-23
**Status**: planning
**Project**: douyin-celebrity-qa

## Goal

Build a CLI pipeline that turns a user topic into a 3-5 minute roundtable video of 5 celebrities speaking English with Chinese subtitles.

## Success Criteria

- [ ] Full pipeline: topic → valid MP4 (3-5 min, 1080x1920)
- [ ] All 5 celebrities speak ≥2 rounds, ≤4 rounds each
- [ ] Chinese subtitles display correctly with timing 1.0-8.0s
- [ ] Total token consumption ≤80,000 per run
- [ ] Pre-flight catches all dependency failures before token spend

## Approach

Refer to: `D:\docs\superpowers\plans\2026-06-23-douyin-celebrity-voice-qa.md`

### Files to Touch

See plan File Map for complete file inventory.

### Dependencies / Risks

- DeepSeek API availability → Pre-flight balance check
- HF Spaces availability → Multiple fallback URLs + health check
- RVC model quality → Pre-flight model validation
- Content moderation rejections → Pre-generation topic check

## Verification Plan

- Unit tests: `python -m pytest tests/test_schema.py tests/test_preflight.py tests/test_dialogue.py tests/test_portraits.py tests/test_synthesis.py -v`
- E2E tests: `python -m pytest tests/verify_pipeline.py -v`
- Full run: `python steps/pipeline.py --topic "What will AI look like in 2030?" --force`
