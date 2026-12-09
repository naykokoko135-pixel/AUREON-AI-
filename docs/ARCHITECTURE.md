# Architecture — Myanmar Recap Studio

## System Overview
1. **API & Dashboard (`recap_studio/main.py`, `recap_studio/static/`)**
   - Single-process FastAPI server serving the responsive HTML/CSS/JS dashboard and REST APIs.
   - Protected by `TokenManager` (HMAC-SHA256 cookies/bearer) and `SlidingWindowRateLimiter`.
2. **Persistence (`recap_studio/database.py`, `migrations/001_initial.sql`)**
   - Zero-cost SQLite database in WAL mode with automatic SQL migrations.
   - Stores `media_items` (with unique `sha256_hash`), `recap_jobs` (checkpoint state, chunk progress, LUFS, peak RAM), and `job_events`.
3. **Discovery Radar (`recap_studio/radar.py`)**
   - Filters out Indian productions, distinguishes `live_action` vs `animation`, and deduplicates via SHA-256.
4. **AI Story Engine (`recap_studio/ai_engine.py`)**
   - Tries `Gemini -> DeepSeek -> Groq -> HuggingFace` sequentially on failure/rate limit.
   - Evaluates grounding score against source synopsis to flag hallucinations.
5. **Burmese TTS & Loudness (`recap_studio/tts_srt.py`)**
   - Calls `myvoice` API (or local speech-cadence synthesis fallback when unconfigured), normalizes loudness to `-16.0 LUFS` via FFmpeg `loudnorm`, exports WAV + MP3 + timed `.srt`.
6. **Low-Memory 720p Renderer (`recap_studio/renderer.py`)**
   - Renders each story segment into an individual chunk (`1280x720`, `libx264 ultrafast`, `-threads 2`), tracks `/proc/self/status` `VmRSS`, concatenates via FFmpeg concat demuxer, mixes ducked BGM, and burns `#FFD700` `Noto Sans Myanmar` subtitles.
7. **Pipeline & Telegram (`recap_studio/pipeline.py`, `recap_studio/telegram_bot.py`)**
   - Recovers interrupted jobs on startup, supports `/retry <job_id>` from both Dashboard and Telegram.
