"""FastAPI application for Myanmar Recap Studio (Video-Only Edition)."""

from __future__ import annotations

import hashlib
import hmac
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .ai_engine import AIStoryEngine
from .config import Settings, load_settings
from .database import Database
from .logging_utils import get_logger, get_recent_logs
from .pipeline import RecapPipeline
from .radar import (
    DiscoveryCandidate,
    DiscoveryRadar,
    classify_media_format,
    is_indian_production,
    validate_and_normalize_category,
)
from .renderer import ChunkedVideoRenderer, read_rss_mb
from .security import (
    SlidingWindowRateLimiter,
    TokenManager,
    require_auth,
    verify_credentials,
)
from .telegram_bot import TelegramBotController
from .tts_srt import BurmeseTTSService
from .video_acquisition import VideoAcquisitionService, validate_real_video_file
from .worker import BackgroundJobWorker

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
    aspect_ratio: str = "16:9"
    simulate_crash_after_chunk: Optional[int] = None


def _sanitize_filename(name: str) -> str:
    base = Path(name or "upload.mp4").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return cleaned or "upload.mp4"


def create_app(
    custom_settings: Optional[Settings] = None,
    custom_radar: Optional[DiscoveryRadar] = None,
    custom_acquisition: Optional[VideoAcquisitionService] = None,
) -> FastAPI:
    settings = custom_settings or load_settings()
    settings.ensure_directories()

    db = Database(settings.db_path)
    db.run_migrations()

    token_manager = TokenManager(settings.api_secret_key)
    rate_limiter = SlidingWindowRateLimiter(
        max_requests=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window_sec,
    )

    radar = custom_radar or DiscoveryRadar(db)
    ai_engine = AIStoryEngine(settings)
    tts_service = BurmeseTTSService(settings)
    renderer = ChunkedVideoRenderer(settings)
    acquisition = custom_acquisition or VideoAcquisitionService(settings)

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
        acquisition=acquisition,
        notifier=_notify,
    )
    worker = BackgroundJobWorker(settings=settings, db=db, pipeline=pipeline)
    telegram_ctrl = TelegramBotController(settings, db, radar, pipeline)
    telegram_holder["ctrl"] = telegram_ctrl

    app = FastAPI(
        title="Myanmar Recap Studio API",
        version="3.0.0",
        description="Standalone Video-Only Myanmar AI Recap Studio.",
    )

    app.state.settings = settings
    app.state.db = db
    app.state.radar = radar
    app.state.pipeline = pipeline
    app.state.worker = worker
    app.state.telegram = telegram_ctrl
    app.state.token_manager = token_manager
    app.state.rate_limiter = rate_limiter

    @app.on_event("startup")
    def on_startup() -> None:
        worker.start()

    @app.on_event("shutdown")
    def on_shutdown() -> None:
        worker.stop()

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
        return await call_next(request)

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
            "worker_concurrency": settings.worker_concurrency,
            "auto_acquire_video": settings.auto_acquire_video,
            "ai_providers": settings.configured_ai_providers() or ["offline_grounded_fallback"],
            "myvoice_configured": bool(settings.myvoice_api_url),
            "telegram_webhook_configured": bool(settings.telegram_webhook_secret),
            "require_vision": settings.require_vision,
            "min_match_confidence": settings.min_match_confidence,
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

    @app.get("/api/media/{media_id}/video")
    def stream_source_video(media_id: int, _: str = Depends(_auth_dep)) -> FileResponse:
        media = db.get_media_item(media_id)
        if not media or not media.get("source_video_path") or not Path(media["source_video_path"]).exists():
            raise HTTPException(status_code=404, detail="Source video not found")
        return FileResponse(path=media["source_video_path"], filename=Path(media["source_video_path"]).name)

    @app.post("/api/media/upload")
    async def upload_source_video(
        file: UploadFile = File(...),
        title: str = Form(...),
        category: str = Form("anime"),
        origin_country: str = Form("JP"),
        language: str = Form("ja"),
        synopsis: str = Form(...),
        explicit_format: Optional[str] = Form(None),
        _: str = Depends(_auth_dep),
    ) -> Dict[str, Any]:
        cand = DiscoveryCandidate(
            title=title,
            category=category,
            origin_country=origin_country,
            language=language,
            synopsis=synopsis,
            explicit_format=explicit_format,
        )
        if is_indian_production(cand):
            raise HTTPException(status_code=400, detail="Indian productions are excluded by studio policy.")
        media_format = classify_media_format(cand)
        ok, resolved_cat, reason = validate_and_normalize_category(cand, media_format)
        if not ok:
            raise HTTPException(status_code=400, detail=reason)

        safe_name = f"{uuid.uuid4().hex[:8]}_{_sanitize_filename(file.filename or 'source.mp4')}"
        dest_path = (settings.media_dir / safe_name).resolve()
        hasher = hashlib.sha256()
        total_bytes = 0
        with open(dest_path, "wb") as out_f:
            while True:
                chunk = await file.read(65536)
                if not chunk:
                    break
                total_bytes += len(chunk)
                hasher.update(chunk)
                out_f.write(chunk)

        digest = hasher.hexdigest()
        existing = db.get_media_by_sha256(digest)
        if existing:
            dest_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=409,
                detail=f"Duplicate video detected (SHA-256={digest[:12]}, media_id={existing['id']}).",
            )

        try:
            info = validate_real_video_file(dest_path)
        except Exception as exc:
            dest_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=str(exc))

        media_id = db.insert_media_item({
            "title": title,
            "category": resolved_cat,
            "media_format": media_format,
            "origin_country": origin_country,
            "language": language,
            "source_url": "",
            "source_video_path": str(dest_path),
            "sha256_hash": info.sha256_hash,
            "synopsis": synopsis,
            "duration_sec": int(round(info.duration_sec)),
            "video_codec": info.codec_name,
            "width": info.width,
            "height": info.height,
            "metadata": {"uploaded_filename": file.filename or safe_name, "bytes": total_bytes, "frames": info.frame_count},
        })
        logger.info(
            f"Uploaded source video id={media_id} title={title} {info.width}x{info.height} codec={info.codec_name} dur={info.duration_sec:.1f}s"
        )
        return {
            "media_id": media_id,
            "title": title,
            "category": resolved_cat,
            "media_format": media_format,
            "duration_sec": int(round(info.duration_sec)),
            "width": info.width,
            "height": info.height,
            "video_codec": info.codec_name,
            "sha256_hash": info.sha256_hash,
            "source_video_path": str(dest_path),
        }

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

    @app.post("/api/jobs", status_code=status.HTTP_202_ACCEPTED)
    def create_job(body: CreateJobRequest, _: str = Depends(_auth_dep)) -> Dict[str, Any]:
        title = body.title
        category = body.category
        synopsis = body.synopsis
        source_video: Optional[Path] = None

        if body.media_id is not None:
            media = db.get_media_item(body.media_id)
            if not media:
                raise HTTPException(status_code=404, detail="Media item not found")
            title = title or media["title"]
            category = media["category"]
            synopsis = synopsis or media["synopsis"]
            if media.get("source_video_path"):
                source_video = Path(media["source_video_path"])

        if not title or not synopsis:
            raise HTTPException(status_code=400, detail="Either media_id or (title and synopsis) is required")

        try:
            job = pipeline.enqueue_job(
                title=title,
                category=category,
                synopsis=synopsis,
                media_id=body.media_id,
                source_video=source_video,
                aspect_ratio=body.aspect_ratio,
                simulate_crash_after_chunk=body.simulate_crash_after_chunk,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        worker.wake()
        return {"job": job}

    @app.post("/api/jobs/{job_id}/retry", status_code=status.HTTP_202_ACCEPTED)
    def retry_job(job_id: str, _: str = Depends(_auth_dep)) -> Dict[str, Any]:
        try:
            job = pipeline.retry_or_resume(job_id, enqueue_only=True)
            worker.wake()
            return {"job": job}
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str, _: str = Depends(_auth_dep)) -> Dict[str, Any]:
        try:
            return {"job": pipeline.cancel_job(job_id)}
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
        if not settings.telegram_webhook_secret:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Telegram webhook secret is not configured.",
            )
        header_secret = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
        if not hmac.compare_digest(header_secret, settings.telegram_webhook_secret):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid Telegram webhook secret")
        payload = await request.json()
        return telegram_ctrl.process_update(payload)

    return app


app = create_app()
