"""Secure environment configuration for Myanmar Recap Studio.

Strictly standalone — zero external studio or legacy platform couplings.
Prioritizes free / no-credit-card providers and local SQLite persistence.
"""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


def _default_subtitle_font_path() -> str:
    """Find Noto Sans Myanmar on Linux servers and Android/Termux."""
    candidates = (
        "/usr/share/fonts/truetype/noto/NotoSansMyanmar-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansMyanmar-Regular.otf",
        "/system/fonts/NotoSansMyanmar-Regular.otf",
        "/system/fonts/NotoSansMyanmarUI-Regular.otf",
    )
    for candidate in candidates:
        if Path(candidate).is_file():
            return candidate
    return candidates[0]

def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


@dataclass
class Settings:
    app_name: str = "Myanmar Recap Studio"
    environment: str = field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    host: str = field(default_factory=lambda: os.getenv("HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: _env_int("PORT", 8000))

    # Storage & SQLite (Free, zero-config, persistent)
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR", "./data")).resolve())
    db_path: Path = field(default_factory=lambda: Path(os.getenv("DB_PATH", "./data/recap_studio.db")).resolve())
    media_dir: Path = field(default_factory=lambda: Path(os.getenv("MEDIA_DIR", "./data/media")).resolve())
    output_dir: Path = field(default_factory=lambda: Path(os.getenv("OUTPUT_DIR", "./data/outputs")).resolve())
    temp_dir: Path = field(default_factory=lambda: Path(os.getenv("TEMP_DIR", "./data/tmp")).resolve())

    # Security & Rate Limiting
    auth_enabled: bool = field(default_factory=lambda: _env_bool("AUTH_ENABLED", True))
    admin_username: str = field(default_factory=lambda: os.getenv("ADMIN_USERNAME", "admin"))
    admin_password: str = field(default_factory=lambda: os.getenv("ADMIN_PASSWORD", "changeme-recap-studio"))
    api_secret_key: str = field(
        default_factory=lambda: os.getenv("API_SECRET_KEY") or secrets.token_hex(32)
    )
    rate_limit_requests: int = field(default_factory=lambda: _env_int("RATE_LIMIT_REQUESTS", 120))
    rate_limit_window_sec: int = field(default_factory=lambda: _env_int("RATE_LIMIT_WINDOW_SEC", 60))

    # Background Worker & Video-Only Strictness
    worker_concurrency: int = field(default_factory=lambda: _env_int("WORKER_CONCURRENCY", 1))
    worker_poll_interval_sec: float = field(default_factory=lambda: _env_float("WORKER_POLL_INTERVAL_SEC", 0.5))
    require_real_speech: bool = field(default_factory=lambda: _env_bool("REQUIRE_REAL_SPEECH", os.getenv("APP_ENV", "development").lower() == "production"))
    require_vision: bool = field(default_factory=lambda: _env_bool("REQUIRE_VISION", False))
    min_match_confidence: float = field(default_factory=lambda: _env_float("MIN_MATCH_CONFIDENCE", 0.35))
    radar_timeout_sec: float = field(default_factory=lambda: _env_float("RADAR_TIMEOUT_SEC", 15.0))
    source_retry_limit_per_provider: int = field(default_factory=lambda: _env_int("SOURCE_RETRY_LIMIT", 2))
    source_cooldown_sec: int = field(default_factory=lambda: _env_int("SOURCE_COOLDOWN_SEC", 60))
    auto_acquire_video: bool = field(default_factory=lambda: _env_bool("AUTO_ACQUIRE_VIDEO", True))

    # AI Provider Keys (Free / No Credit Card tiers supported)
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    deepseek_api_key: str = field(default_factory=lambda: os.getenv("DEEPSEEK_API_KEY", ""))
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    huggingface_api_key: str = field(default_factory=lambda: os.getenv("HUGGINGFACE_API_KEY", ""))

    # Burmese TTS (myvoice)
    myvoice_api_url: str = field(default_factory=lambda: os.getenv("MYVOICE_API_URL", ""))
    myvoice_api_key: str = field(default_factory=lambda: os.getenv("MYVOICE_API_KEY", ""))
    myvoice_voice_id: str = field(default_factory=lambda: os.getenv("MYVOICE_VOICE_ID", "myvoice-burmese-narrator-v1"))
    edge_tts_enabled: bool = field(default_factory=lambda: _env_bool("EDGE_TTS_ENABLED", True))
    edge_tts_voice: str = field(default_factory=lambda: os.getenv("EDGE_TTS_VOICE", "my-MM-NilarNeural"))
    target_lufs: float = field(default_factory=lambda: _env_float("TARGET_LUFS", -16.0))
    lufs_tolerance: float = field(default_factory=lambda: _env_float("LUFS_TOLERANCE", 2.5))

    # Video Renderer & Low-Memory Constraints
    render_width: int = field(default_factory=lambda: _env_int("RENDER_WIDTH", 1280))
    render_height: int = field(default_factory=lambda: _env_int("RENDER_HEIGHT", 720))
    render_fps: int = field(default_factory=lambda: _env_int("RENDER_FPS", 24))
    max_ram_mb: int = field(default_factory=lambda: _env_int("MAX_RAM_MB", 512))
    chunk_duration_sec: int = field(default_factory=lambda: _env_int("CHUNK_DURATION_SEC", 15))
    subtitle_font_name: str = field(default_factory=lambda: os.getenv("SUBTITLE_FONT_NAME", "Noto Sans Myanmar"))
    subtitle_font_path: str = field(
        default_factory=lambda: os.getenv("SUBTITLE_FONT_PATH") or _default_subtitle_font_path()
    )
    subtitle_color_hex: str = field(default_factory=lambda: os.getenv("SUBTITLE_COLOR_HEX", "#FFD700"))

    # Telegram Bot
    telegram_bot_token: str = field(default_factory=lambda: os.getenv("TELEGRAM_BOT_TOKEN", ""))
    telegram_chat_id: str = field(default_factory=lambda: os.getenv("TELEGRAM_CHAT_ID", ""))
    telegram_webhook_secret: str = field(default_factory=lambda: os.getenv("TELEGRAM_WEBHOOK_SECRET", ""))

    def ensure_directories(self) -> None:
        for path in (self.data_dir, self.media_dir, self.output_dir, self.temp_dir):
            path.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def configured_ai_providers(self) -> List[str]:
        providers: List[str] = []
        if self.gemini_api_key:
            providers.append("gemini")
        if self.deepseek_api_key:
            providers.append("deepseek")
        if self.groq_api_key:
            providers.append("groq")
        if self.huggingface_api_key:
            providers.append("huggingface")
        return providers


def load_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
