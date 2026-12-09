"""FastAPI application for Myanmar Recap Studio."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .ai_engine import AIStoryEngine
from .config import Settings, load_settings
from .database import Database
from .logging_utils import get_logger, get_recent_logs
from .pipeline import RecapPipeline
from .radar import DiscoveryCandidate, DiscoveryRadar
from .renderer import ChunkedVideoRenderer, read_rss_mb
from .security import (
    SlidingWindowRateLimiter,
    TokenManager,
    require_auth,
    verify_credentials,
)
from .telegram_bot import TelegramBotController
from .tts_srt import BurmeseTTSService

logger = get_logger("recap_studio.main")


class LoginRequest(BaseModel):
    username: str
    password: str


class RadarCandidateRequest(BaseModel):
    title: str
    category: str
    origin_country: str
    language: str
    synopsis: str
    genres: List[str] = []
    tags: List[str] = []
    duration_sec: int = 90
    explicit_format: Optional[str] = None


class CreateJobRequest(BaseModel):
    media_id: Optional[int] = None
    title: Optional[str] = None
    category: str = "anime"
    synopsis: Optional[str] = None
    simulate_crash_after_chunk: Optional[int] = None


def create_app(custom_settings: Optional[Settings] = None) -> FastAPI:
    settings = custom_settings or load_settings()
    settings.ensure_directories()

    db = Database(settings.db_path)
    db.run_migrations()

    token_manager = TokenManager(settings.api_secret_key)
    rate_limiter = SlidingWindowRateLimiter(
        max_requests=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window_sec,
    )

    radar = DiscoveryRadar(db)
    ai_engine = AIStoryEngine(settings)
    tts_service = BurmeseTTSService(settings)
    renderer = ChunkedVideoRenderer(settings)

    # Wire Telegram controller + pipeline notifications
    telegram_holder: Dict[str, TelegramBotController] = {}

    def _notify(msg: str) -> None:
        ctrl = telegram_holder.get("ctrl")
        if ctrl:
            ctrl.send_message(msg)

    pipeline = RecapPipeline(
        settings=settings,
        db=db,
        ai_engine=ai_engine,
        tts_service=tts_service,
        renderer=renderer,
        notifier=_notify,
    )
    recovered = pipeline.recover_interrupted_jobs()
    if recovered:
        logger.warning(f"Recovered interrupted jobs on startup: {recovered}")

    telegram_ctrl = TelegramBotController(settings, db, radar, pipeline)
    telegram_holder["ctrl"] = telegram_ctrl

    app = FastAPI(
        title="Myanmar Recap Studio API",
        version="1.0.0",
        description="Standalone Myanmar-language media recap production studio.",
    )

    app.state.settings = settings
    app.state.db = db
    app.state.radar = radar
    app.state.pipeline = pipeline
    app.state.telegram = telegram_ctrl
    app.state.token_manager = token_manager
    app.state.rate_limiter = rate_limiter

    def _auth_dep(request: Request) -> str:
        return require_auth(request, token_manager, settings.auth_enabled)

    @app.middleware("http")
    async def rate_limit_middleware(request: Request, call_next: Any) -> Response:
        if request.url.path.startswith("/api/"):
            client_ip = request.client.host if request.client else "unknown"
            if not rate_limiter.allow(client_ip):
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={"detail": "Rate limit exceeded. Try again shortly."},
                )
        response = await call_next(request)
        return response

    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def dashboard_home() -> HTMLResponse:
        index_file = static_dir / "index.html"
        if not index_file.exists():
            return HTMLResponse("<h1>Myanmar Recap Studio</h1>")
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    @app.get("/health")
    def health_check() -> Dict[str, Any]:
        ffmpeg_ok = shutil.which("ffmpeg") is not None
        font_ok = Path(settings.subtitle_font_path).exists()
        db_ok = db.health_check()
        rss_mb = read_rss_mb()
        return {
            "status": "ok" if (db_ok and ffmpeg_ok) else "degraded",
            "app": settings.app_name,
            "db": "ok" if db_ok else "error",
            "ffmpeg": "ok" if ffmpeg_ok else "missing",
            "noto_sans_myanmar": "ok" if font_ok else "missing",
            "rss_mb": rss_mb,
            "max_ram_mb": settings.max_ram_mb,
            "ai_providers": settings.configured_ai_providers() or ["offline_grounded_fallback"],
        }

    @app.post("/api/auth/login")
    def login(body: LoginRequest, response: Response) -> Dict[str, Any]:
        if not verify_credentials(
            body.username, body.password, settings.admin_username, settings.admin_password
        ):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")
        token = token_manager.create_token(body.username)
        response.set_cookie(
            key="mrs_token",
            value=token,
            httponly=True,
            samesite="lax",
            max_age=86400,
        )
        return {"access_token": token, "token_type": "bearer", "username": body.username}

    @app.post("/api/auth/logout")
    def logout(response: Response) -> Dict[str, str]:
        response.delete_cookie("mrs_token")
        return {"status": "logged_out"}

    @app.get("/api/logs")
    def api_logs(limit: int = 80, level: Optional[str] = None, _: str = Depends(_auth_dep)) -> Dict[str, Any]:
        return {"logs": get_recent_logs(limit=limit, level=level)}

    @app.get("/api/media")
    def list_media(category: Optional[str] = None, _: str = Depends(_auth_dep)) -> Dict[str, Any]:
        return {"items": db.list_media_items(category=category, limit=100)}

    @app.post("/api/radar/scan")
    def run_radar_scan(
        candidates: Optional[List[RadarCandidateRequest]] = None,
        _: str = Depends(_auth_dep),
    ) -> Dict[str, Any]:
        if candidates:
            parsed = [
                DiscoveryCandidate(
                    title=c.title,
                    category=c.category,
                    origin_country=c.origin_country,
                    language=c.language,
                    synopsis=c.synopsis,
                    genres=c.genres,
                    tags=c.tags,
                    duration_sec=c.duration_sec,
                    explicit_format=c.explicit_format,
                )
                for c in candidates
            ]
            return radar.scan(parsed)
        return radar.scan()

    @app.get("/api/jobs")
    def list_jobs(status_filter: Optional[str] = None, _: str = Depends(_auth_dep)) -> Dict[str, Any]:
        return {"jobs": db.list_jobs(status=status_filter, limit=100)}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str, _: str = Depends(_auth_dep)) -> Dict[str, Any]:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        events = db.get_job_events(job_id)
        return {"job": job, "events": events}

    @app.post("/api/jobs")
    def create_job(body: CreateJobRequest, _: str = Depends(_auth_dep)) -> Dict[str, Any]:
        title = body.title
        category = body.category
        synopsis = body.synopsis

        if body.media_id is not None:
            items = [m for m in db.list_media_items(limit=200) if m["id"] == body.media_id]
            if not items:
                raise HTTPException(status_code=404, detail="Media item not found")
            media = items[0]
            title = title or media["title"]
            category = media["category"]
            synopsis = synopsis or media["synopsis"]

        if not title or not synopsis:
            raise HTTPException(status_code=400, detail="Either media_id or (title and synopsis) is required")

        job = pipeline.create_and_run(
            title=title,
            category=category,
            synopsis=synopsis,
            media_id=body.media_id,
            simulate_crash_after_chunk=body.simulate_crash_after_chunk,
        )
        return {"job": job}

    @app.post("/api/jobs/{job_id}/retry")
    def retry_job(job_id: str, _: str = Depends(_auth_dep)) -> Dict[str, Any]:
        try:
            job = pipeline.retry_or_resume(job_id)
            return {"job": job}
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/jobs/{job_id}/artifact/{kind}")
    def download_artifact(job_id: str, kind: str, _: str = Depends(_auth_dep)) -> FileResponse:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        path_map = {
            "video": job.get("video_path"),
            "audio": job.get("audio_path"),
            "srt": job.get("srt_path"),
        }
        target = path_map.get(kind)
        if not target or not Path(target).exists():
            raise HTTPException(status_code=404, detail=f"Artifact '{kind}' not available")
        return FileResponse(path=target, filename=Path(target).name)

    @app.post("/api/telegram/webhook")
    async def telegram_webhook(request: Request) -> Dict[str, Any]:
        if settings.telegram_webhook_secret:
            header_secret = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
            if header_secret != settings.telegram_webhook_secret:
                raise HTTPException(status_code=403, detail="Invalid Telegram webhook secret")
        payload = await request.json()
        return telegram_ctrl.process_update(payload)

    return app


app = create_app()
