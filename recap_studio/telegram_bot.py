"""Telegram Bot Control and Notifications for Myanmar Recap Studio."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import httpx

from .config import Settings
from .database import Database
from .logging_utils import get_logger
from .pipeline import RecapPipeline
from .radar import DiscoveryRadar

logger = get_logger("recap_studio.telegram")


class TelegramBotController:
    """Handles Telegram bot commands (/start, /status, /radar, /jobs, /retry, /health) & alerts."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        radar: DiscoveryRadar,
        pipeline: RecapPipeline,
        sender_override: Optional[Callable[[str, str], bool]] = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.radar = radar
        self.pipeline = pipeline
        self.sender_override = sender_override
        self.sent_notifications: List[Dict[str, str]] = []

    def send_message(self, text: str, chat_id: Optional[str] = None) -> bool:
        target_chat = chat_id or self.settings.telegram_chat_id
        self.sent_notifications.append({"chat_id": target_chat or "local", "text": text})
        if self.sender_override:
            return self.sender_override(target_chat or "local", text)
        if not self.settings.telegram_bot_token or not target_chat:
            logger.info(f"Telegram offline/mock notification: {text}")
            return False
        url = f"https://api.telegram.org/bot{self.settings.telegram_bot_token}/sendMessage"
        resp = httpx.post(url, json={"chat_id": target_chat, "text": text}, timeout=15.0)
        resp.raise_for_status()
        return True

    def handle_command(self, text: str) -> str:
        parts = text.strip().split()
        if not parts:
            return "Empty command. Send /help for available commands."
        cmd = parts[0].lower().split("@")[0]

        if cmd in {"/start", "/help"}:
            return (
                "Myanmar Recap Studio Bot\n"
                "/status - System & queue summary\n"
                "/radar - Run Discovery Radar scan\n"
                "/jobs - List recent recap jobs\n"
                "/retry <job_id> - Resume/retry a job\n"
                "/health - Check DB & FFmpeg health"
            )

        if cmd == "/health":
            db_ok = self.db.health_check()
            return f"Health: DB={'OK' if db_ok else 'FAIL'}, Providers={','.join(self.settings.configured_ai_providers()) or 'offline-fallback'}"

        if cmd == "/status":
            jobs = self.db.list_jobs(limit=100)
            media = self.db.list_media_items(limit=100)
            completed = sum(1 for j in jobs if j["status"] == "completed")
            failed = sum(1 for j in jobs if j["status"] == "failed")
            return (
                f"Studio Status\n"
                f"Media Indexed: {len(media)}\n"
                f"Total Jobs: {len(jobs)} (Completed: {completed}, Failed: {failed})"
            )

        if cmd == "/radar":
            res = self.radar.scan()
            return (
                f"Radar Scan Complete\n"
                f"Scanned: {res['scanned']}, Accepted: {res['accepted_count']}, Rejected: {res['rejected_count']}"
            )

        if cmd == "/jobs":
            jobs = self.db.list_jobs(limit=5)
            if not jobs:
                return "No jobs found."
            lines = [f"- {j['id']} | {j['title']} | {j['status']}" for j in jobs]
            return "Recent Jobs:\n" + "\n".join(lines)

        if cmd == "/retry":
            if len(parts) < 2:
                return "Usage: /retry <job_id>"
            job_id = parts[1]
            try:
                job = self.pipeline.retry_or_resume(job_id)
                return f"Job {job_id} resumed -> status: {job['status']}"
            except Exception as exc:
                return f"Retry failed for {job_id}: {exc}"

        return f"Unknown command: {cmd}. Send /help for options."

    def process_update(self, update: Dict[str, Any]) -> Dict[str, Any]:
        msg = update.get("message") or {}
        text = str(msg.get("text", "")).strip()
        chat_id = str((msg.get("chat") or {}).get("id", ""))
        reply = self.handle_command(text)
        if chat_id:
            self.send_message(reply, chat_id=chat_id)
        return {"ok": True, "reply": reply}
