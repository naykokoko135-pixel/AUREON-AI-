# Myanmar Recap Studio

**Myanmar Recap Studio** is a standalone, free-tier-first Burmese media recap production platform (Web Dashboard + FastAPI Backend + SQLite Background Worker + Gemini Video Vision + Semantic Clip Matcher + Burmese `myvoice` TTS + Chunked 720p Video-Only MP4 Renderer + Telegram Bot).

It is 100% isolated from any external or legacy recap systems and designed to run within **512 MB RAM** on free hosting tiers (Render Free Tier, Docker, or local Linux/macOS).

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/naykokoko135-pixel/AUREON-AI-)

## Key Features
- **Video-Only Enforcement (`16:9` & `9:16`)**:
  - Uses **real source video footage only** (`1280x720` for YouTube/Facebook and `720x1280` for TikTok/Reels). Zero `lavfi color`, still-image slideshows, posters, or blank filler scenes.
  - Title, chapter, `#FFD700` `Noto Sans Myanmar` subtitles, and outro are rendered strictly as overlays on real video footage.
- **Real Gemini Video Understanding & True Semantic Clip Matching**:
  - Extracts timestamped JPEG frame samples (strictly for Vision analysis—never placed into the final MP4) and calls **Gemini Vision** to produce structured JSON scenes (`scene_id`, `start_sec`, `end_sec`, `characters`, `actions`, `location`, `dialogue_context`, `plot_event`, `visual_description`), marking uncertain fields `"unknown"`.
  - Text-only providers (`DeepSeek -> Groq -> HuggingFace`) are used only for text script fallback and are never labeled as Video Vision.
  - `semantic_match_clips()` scores each scene per Burmese narration paragraph (`narration_id`, `scene_id`, character/action/location/plot overlap, chronological continuity, repeat penalty) and rejects out-of-bounds timestamps. Low-confidence matches trigger denser-frame Vision retry and park in `RETRYING_MATCH` rather than filling with random footage.
- **Mobile & Desktop Web Dashboard**:
  - Authenticated Source Video Upload (`POST /api/media/upload`), Discovery Radar (`AniList`, `Jikan`, `TVMaze`), persistent Job Queue (`202 Accepted`), Vision scene timeline, Narration ↔ Clip matching timeline with confidence scores, artifact downloads (MP4, MP3, SRT), live logs, and `/health` monitor.
- **Persistent SQLite Background Worker (`recap_studio/worker.py`)**:
  - Bounded concurrency (`WORKER_CONCURRENCY=1`), atomic SQLite job claiming, `RETRYING_SOURCE` / `RETRYING_VISION` / `RETRYING_MATCH` cooldown queues, and automatic startup recovery of interrupted jobs.
- **Burmese TTS (`myvoice`) & Telegram Webhook Security**:
  - `myvoice` external Burmese TTS validation (`is_real_burmese_speech=True`, `-16.0 LUFS` normalization).
  - Requires `TELEGRAM_WEBHOOK_SECRET` (`503` if unset, `403` on mismatch).

## Quick Start
```bash
cp .env.example .env
# Fill in your free API keys (GEMINI_API_KEY, etc.) and TELEGRAM_WEBHOOK_SECRET in .env
pip install -r requirements.txt
uvicorn recap_studio.main:app --host 0.0.0.0 --port 8000
```

## Run Tests (29 Automated Tests)
```bash
python3 -m unittest discover -s tests -v
```

See [docs/SETUP.md](docs/SETUP.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), and [docs/QA.md](docs/QA.md) for full details.
