# Myanmar Recap Studio

**Myanmar Recap Studio** is a standalone, free-tier-first Burmese media recap production platform (Web Dashboard + FastAPI Backend + SQLite Background Worker + AI Story Engine + Burmese `myvoice` TTS + Chunked 720p MP4 Renderer + Telegram Bot).

It is 100% isolated from any external or legacy recap systems and designed to run within **512 MB RAM** on free hosting tiers (Render Free Tier, Docker, or local Linux/macOS).

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/naykokoko135-pixel/AUREON-AI-)

## Key Features
- **Mobile & Desktop Web Dashboard**: Authenticated Source Video Upload (`POST /api/media/upload`), Discovery Radar, persistent Job Queue (`202 Accepted`), artifact downloads (720p MP4, MP3, SRT), live pipeline logs, and `/health` monitor.
- **Automatic Discovery Radar (Real Metadata Feeds)**:
  - Live integrations: **AniList GraphQL** (`anime`/`donghua`), **Jikan REST v4** (`anime`), **TVMaze REST** (`cartoon`/`international_movie`). Returns explicit `feed_unavailable` when offline rather than faking a demo catalog.
  - Excludes Indian cinema (`IN`, Bollywood, Tollywood, Kollywood, Hindi/Tamil/Telugu/Malayalam/Kannada), distinguishes `live_action` vs `animation`, and deduplicates via SHA-256.
- **Persistent SQLite Background Worker (`recap_studio/worker.py`)**:
  - Bounded concurrency (`WORKER_CONCURRENCY=1`), atomic SQLite job claiming, and automatic startup recovery of interrupted jobs.
- **Real Source Video & Story-Matched Clip Rendering (`recap_studio/renderer.py`)**:
  - Enforces real source video (`REQUIRE_SOURCE_VIDEO=true`) and selects story-matched segments across the source timeline via `ffprobe` + `ffmpeg`. Never silently substitutes abstract color backgrounds for real recaps.
  - Yellow `#FFD700` subtitles rendered with `Noto Sans Myanmar`, ducked BGM, transitions, and outro under `512 MB` RAM.
- **AI Story Understanding & Burmese TTS (`myvoice`)**:
  - Free-tier auto-failover: **Gemini -> DeepSeek -> Groq -> HuggingFace** + grounded hallucination check.
  - `myvoice` external Burmese TTS validation (`is_real_burmese_speech=True`). When `MYVOICE_API_URL` is unset, `non_speech_tone_fallback` is explicitly flagged (`REQUIRE_REAL_SPEECH=true` rejects it in production).
- **Telegram Webhook Security**: Requires `TELEGRAM_WEBHOOK_SECRET` (`503` if unset, `403` on mismatch).

## Quick Start
```bash
cp .env.example .env
# Fill in your free API keys and TELEGRAM_WEBHOOK_SECRET in .env
pip install -r requirements.txt
uvicorn recap_studio.main:app --host 0.0.0.0 --port 8000
```

## Run Tests (19 Automated Tests)
```bash
python3 -m unittest discover -s tests -v
```

See [docs/SETUP.md](docs/SETUP.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), and [docs/QA.md](docs/QA.md) for full details.
