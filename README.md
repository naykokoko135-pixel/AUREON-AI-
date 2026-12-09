# Myanmar Recap Studio

**Myanmar Recap Studio** is a standalone, free-tier-first Burmese media recap production platform (Web Dashboard + FastAPI Backend + AI Story Engine + Burmese `myvoice` TTS + Chunked 720p MP4 Renderer + Telegram Bot).

It is 100% isolated from any external or legacy recap systems and designed to run within **512 MB RAM** on free hosting tiers (Render Free Tier, Docker, or local Linux/macOS).

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/naykokoko135-pixel/AUREON-AI-)

## Key Features
- **Mobile & Desktop Web Dashboard**: Responsive dark UI with Discovery Radar, Job Queue, artifact downloads (720p MP4, MP3, SRT), live pipeline logs, and `/health` monitor.
- **Automatic Discovery Radar**:
  - Categories: `anime`, `3d_animation`, `cartoon`, `donghua`, `international_movie`
  - Excludes Indian cinema (`IN`, Bollywood, Tollywood, Kollywood, Hindi/Tamil/Telugu/Malayalam/Kannada)
  - Strict `live_action` vs `animation` classifier
  - SHA-256 duplicate detection
- **AI Story Understanding & Hallucination Guard**:
  - Free-tier auto-failover chain: **Gemini → DeepSeek → Groq → HuggingFace** (plus offline grounded fallback)
  - Grounded Burmese recap generation + entity/number hallucination scoring
- **Burmese TTS (`myvoice`), SRT & Audio QA**:
  - `myvoice` adapter + MP3/WAV export
  - Timed UTF-8 `.srt` generation
  - FFmpeg `loudnorm` / `ebur128` LUFS verification (`-16.0 LUFS` target)
- **Chunked 720p MP4 Video Renderer (<512 MB RAM)**:
  - Story-matched segments, transitions, chapters, ducked BGM, and outro
  - Yellow `#FFD700` subtitles rendered with `Noto Sans Myanmar`
  - SQLite checkpointing, crash recovery, and resume/retry
- **Telegram Bot Control & Alerts**: `/start`, `/status`, `/radar`, `/jobs`, `/retry <job_id>`, `/health`
- **Security**: HMAC-SHA256 bearer/cookie auth, sliding-window rate limiting, and `.env` secret isolation.

## Quick Start
```bash
cp .env.example .env
# Fill in your free API keys in .env
pip install -r requirements.txt
uvicorn recap_studio.main:app --host 0.0.0.0 --port 8000
```

## Run Tests & 12-Point E2E QA
```bash
python3 -m unittest discover -s tests -v
```

See [docs/SETUP.md](docs/SETUP.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), and [docs/QA.md](docs/QA.md) for full details.
