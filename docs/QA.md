# QA & Verification Matrix — Myanmar Recap Studio

Results below strictly separate **Mock/Simulated**, **Local (Real FFmpeg/SQLite/Uvicorn)**, **Live API**, and **Production Hosting** verification.

## 1. Mock / Simulated Tests — PASS (Mock)
- **AI Provider Failover (`test_ai_failover.py`)**: Simulated 429 failures on Gemini & DeepSeek; verified automatic failover to Groq and grounding score `>= 0.7`.
- **Real Metadata Fetcher Parsing (`test_production_blockers_fixed.py`)**: Tested AniList GraphQL, Jikan REST v4, and TVMaze JSON parsers with mocked HTTP responses, plus `feed_unavailable` status when feeds fail.
- **External `myvoice` Audio Validation (`test_production_blockers_fixed.py`)**: Tested `myvoice_remote_api` with a mocked HTTP WAV response (`is_real_burmese_speech=True`) and confirmed `require_real_speech=True` rejects `non_speech_tone_fallback`.
- **Telegram Bot Commands (`test_telegram_bot.py`)**: Tested `/start`, `/radar`, `/status`, `/health` with a mock message sender.

## 2. Local Tests (Real FFmpeg, SQLite, Uvicorn & Uploaded Video) — PASS (Local)
- **Authenticated Video Upload & SHA-256 Dedup (`test_e2e_12point_qa.py`)**: Uploaded real `12s` `1280x720` MP4 via `POST /api/media/upload`, verified SHA-256 duplicate `409 Conflict` rejection.
- **Story-Matched Real Video Rendering & A/V Sync (`test_phase2_production_local.py`)**: Rendered `720p` H.264/AAC MP4 from real source footage with `Noto Sans Myanmar` `#FFD700` subtitles, `-16.10 LUFS` audio normalization, and A/V sync drift `< 0.75s`.
- **No Silent Abstract Backgrounds (`test_production_blockers_fixed.py`)**: Verified `POST /api/jobs` returns `400 Bad Request` when no real source video is attached.
- **Persistent SQLite Worker & Crash Recovery (`test_production_blockers_fixed.py`, `test_video_render_lowmem.py`)**: Verified `BackgroundJobWorker` recovers interrupted `rendering` jobs on startup and completes within `57.45–74.44 MB` RSS (`< 512 MB`).
- **Telegram Webhook Security (`test_production_blockers_fixed.py`)**: Verified `503` when `TELEGRAM_WEBHOOK_SECRET` is unset, `403` on wrong header, and `200` on valid secret.
- **Local Production Uvicorn & Secret Hygiene (`test_phase2_production_local.py`)**: Verified `APP_ENV=production` Uvicorn server enforces 401 auth and never leaks API keys into `/api/logs`.

## 3. Live External APIs — NOT RUN (Offline Sandbox / Keys Unset)
- Live Gemini, DeepSeek, Groq, HuggingFace APIs: **NOT RUN**
- Live AniList / Jikan / TVMaze network calls: **NOT RUN**
- Live `myvoice` Burmese speech engine: **NOT RUN**
- Live Telegram Bot API: **NOT RUN**

## 4. Production Hosting & GitHub Actions CI — NOT RUN (Offline Sandbox)
- Render live deployment & GitHub Actions remote CI run: **NOT RUN** (awaiting push to GitHub and Render deploy).
