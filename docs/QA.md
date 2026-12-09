# 12-Point E2E QA Plan & Verification Report

## Automated Test Suites (`tests/`)
- `test_unit_radar_security.py`: Indian exclusion, live-action vs animation, SHA-256 dedup, HMAC tokens, rate limiter.
- `test_ai_failover.py`: Gemini -> DeepSeek -> Groq failover chain and hallucination entity/number detection.
- `test_tts_srt_lufs.py`: Burmese TTS, MP3/WAV, timed SRT, FFmpeg `loudnorm` `-16.0 LUFS` verification.
- `test_video_render_lowmem.py`: Real FFmpeg 720p MP4 render, `#FFD700` Noto Sans Myanmar burn-in, `ffprobe` validation, `<512 MB` RSS check, crash-at-chunk-2 recovery.
- `test_telegram_bot.py`: `/start`, `/radar`, `/status`, `/health` command routing & notifications.
- `test_integration_api.py`: FastAPI auth, radar, jobs, logs, health endpoints.
- `test_e2e_12point_qa.py`: Automated 12-point E2E acceptance test.

## 12-Point E2E Acceptance Matrix (Verified in Offline Sandbox)
1. **Zero Legacy Coupling**: Verified (`nexora` absent across all `recap_studio/*.py`) — **PASS**
2. **Health & Font Check**: Verified `/health` returns `status=ok`, `noto_sans_myanmar=ok` — **PASS**
3. **Web Dashboard**: Verified `/` returns responsive HTML dashboard — **PASS**
4. **Authentication & Rate Limit**: Verified 401 on unauthenticated `/api/jobs`, Bearer login, sliding-window rate limiter — **PASS**
5. **Discovery Radar Filtering**: Verified Indian movie exclusion & live-action rejection — **PASS**
6. **SHA-256 Deduplication**: Verified duplicate scan rejected with `duplicate_sha256` — **PASS**
7. **AI Story & Failover + Hallucination**: Verified failover (`test_ai_failover.py`) with mocked provider errors and grounding score `>= 0.7` — **PASS (mocked remote providers; live API keys not tested offline)**
8. **Burmese TTS & LUFS**: Verified real FFmpeg `loudnorm` (`-16.10 LUFS`, within `-16.0 ± 2.5`) using local synth carrier — **PASS (local synth; external `myvoice` API not tested offline)**
9. **MP4 / MP3 / SRT Artifacts**: Verified downloadable 720p MP4, MP3, and UTF-8 SRT — **PASS**
10. **Low-Memory Render (<512 MB)**: Verified real FFmpeg render peaked at `~47.9 MB RSS` — **PASS**
11. **Crash Recovery & Resume**: Verified simulated crash after chunk 2 resumed and skipped chunks 1–2 — **PASS**
12. **Telegram Webhook & Dashboard Logs**: Verified webhook `/status` and `/api/logs` — **PASS (local mock sender; live Telegram API not tested offline)**
