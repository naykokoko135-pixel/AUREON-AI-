# Myanmar Recap Studio

A standalone Burmese-language recap production service. This repository is intentionally independent of NEXORA.

## Scope
- Discovery and strict metadata filtering for Anime, 3D Animation, Cartoon, Donghua, and international movies.
- Exclude Indian productions and avoid classifying live-action titles as animation.
- SHA-256 duplicate detection for ingested source files.
- Grounded Burmese recap generation through configurable AI providers with automatic failover.
- Burmese narration profile support (`myvoice`), loudness checks, SRT generation, and yellow Noto Sans Myanmar subtitle burn-in.
- SQLite-backed job queue, chunked FFmpeg rendering, restart recovery, and Telegram control.
- Docker deployment and a 12-point end-to-end QA plan.

## Important status
This is the initial implementation scaffold. Provider credentials, a real Burmese voice model, source integrations, and a real-video acceptance run must be configured and tested before calling the system production-ready. No API keys are committed.

## Quick start
1. Copy `.env.example` to `.env` and fill only the providers you intend to use.
2. Install FFmpeg and the Noto Sans Myanmar font on the host (or use Docker).
3. Install dependencies: `pip install -r requirements.txt`
4. Run: `uvicorn recap_studio.main:app --host 0.0.0.0 --port 8000`
5. Open `/health` and `/docs`.

## Environment
See `.env.example`. Secrets must be stored in deployment environment settings, never committed.

## Low-memory design
The web process accepts jobs and persists state in SQLite. Rendering is delegated to a bounded worker and processes media in small chunks. A 512 MB deployment is a target constraint, not yet a verified guarantee; measure peak RSS with representative media before production use.

## QA acceptance
See `docs/QA.md`. A test is PASS only when it has been executed and its evidence recorded. Mock-provider tests do not count as live-provider or real-video acceptance.

## License
Choose and add a license before distributing this project.
