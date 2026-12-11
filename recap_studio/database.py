"""SQLite database layer with automatic migration runner, job queue claiming, and checkpointing."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    def __init__(self, db_path: Path, migrations_dir: Path | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.migrations_dir = migrations_dir or (Path(__file__).resolve().parent.parent / "migrations")

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def run_migrations(self) -> List[str]:
        applied: List[str] = []
        if not self.migrations_dir.exists():
            return applied
        sql_files = sorted(self.migrations_dir.glob("*.sql"))
        with self.connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations (version TEXT PRIMARY KEY, applied_at TEXT NOT NULL)"
            )
            existing = {
                row["version"] for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
            }
            for sql_file in sql_files:
                version = sql_file.name
                if version in existing:
                    continue
                conn.executescript(sql_file.read_text(encoding="utf-8"))
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (version, utc_now()),
                )
                applied.append(version)
        return applied

    def health_check(self) -> bool:
        try:
            with self.connect() as conn:
                conn.execute("SELECT 1").fetchone()
            return True
        except Exception:
            return False

    # --- Media Items ---
    def insert_media_item(self, item: Dict[str, Any]) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO media_items
                (title, category, media_format, origin_country, language, source_url, source_video_path, sha256_hash, synopsis, duration_sec, video_codec, width, height, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item["title"],
                    item["category"],
                    item["media_format"],
                    item["origin_country"],
                    item["language"],
                    item.get("source_url", ""),
                    item.get("source_video_path", ""),
                    item["sha256_hash"],
                    item["synopsis"],
                    int(item.get("duration_sec", 0)),
                    item.get("video_codec", ""),
                    int(item.get("width", 0)),
                    int(item.get("height", 0)),
                    json.dumps(item.get("metadata", {}), ensure_ascii=False),
                    utc_now(),
                ),
            )
            return int(cur.lastrowid)

    def get_media_item(self, media_id: int) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM media_items WHERE id = ?", (media_id,)).fetchone()
            return dict(row) if row else None

    def get_media_by_sha256(self, sha256_hash: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM media_items WHERE sha256_hash = ?", (sha256_hash,)
            ).fetchone()
            return dict(row) if row else None

    def list_media_items(self, category: str | None = None, limit: int = 50) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            if category:
                rows = conn.execute(
                    "SELECT * FROM media_items WHERE category = ? ORDER BY id DESC LIMIT ?",
                    (category, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM media_items ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    # --- Recap Jobs ---
    def create_job(
        self,
        job_id: str,
        title: str,
        media_id: int | None = None,
        source_video_path: str = "",
        aspect_ratio: str = "16:9",
        checkpoint_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        now = utc_now()
        ckpt = json.dumps(checkpoint_data or {}, ensure_ascii=False)
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO recap_jobs
                (id, media_id, title, status, current_stage, source_video_path, aspect_ratio, checkpoint_json, created_at, updated_at)
                VALUES (?, ?, ?, 'QUEUED', 'QUEUED', ?, ?, ?, ?, ?)
                """,
                (job_id, media_id, title, source_video_path, aspect_ratio, ckpt, now, now),
            )
        self.add_job_event(job_id, "QUEUED", "QUEUED", "Job enqueued in SQLite worker queue")
        return self.get_job(job_id)  # type: ignore

    def claim_next_queued_job(self, worker_id: str) -> Optional[Dict[str, Any]]:
        """Atomically claim the oldest QUEUED or due RETRYING_SOURCE job."""
        now = utc_now()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT id FROM recap_jobs
                WHERE cancelled = 0
                  AND (
                    status = 'QUEUED'
                    OR (status IN ('RETRYING_SOURCE', 'RETRYING_VISION', 'RETRYING_MATCH') AND (next_retry_at = '' OR next_retry_at <= ?))
                  )
                ORDER BY created_at ASC
                LIMIT 1
                """,
                (now,),
            ).fetchone()
            if not row:
                return None
            job_id = row["id"]
            cur = conn.execute(
                """
                UPDATE recap_jobs
                SET status = 'CLAIMED', current_stage = 'CLAIMED', worker_id = ?, updated_at = ?
                WHERE id = ? AND status IN ('QUEUED', 'RETRYING_SOURCE', 'RETRYING_VISION', 'RETRYING_MATCH') AND cancelled = 0
                """,
                (worker_id, now, job_id),
            )
            if cur.rowcount == 0:
                return None
            claimed = conn.execute("SELECT * FROM recap_jobs WHERE id = ?", (job_id,)).fetchone()
            return dict(claimed) if claimed else None

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM recap_jobs WHERE id = ?", (job_id,)).fetchone()
            return dict(row) if row else None

    def list_jobs(self, status: str | None = None, limit: int = 50) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM recap_jobs WHERE status = ? ORDER BY updated_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM recap_jobs ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def update_job(self, job_id: str, **fields: Any) -> Optional[Dict[str, Any]]:
        if not fields:
            return self.get_job(job_id)
        fields["updated_at"] = utc_now()
        columns = ", ".join(f"{k} = ?" for k in fields.keys())
        values = list(fields.values()) + [job_id]
        with self.connect() as conn:
            conn.execute(f"UPDATE recap_jobs SET {columns} WHERE id = ?", values)
        return self.get_job(job_id)

    def add_job_event(self, job_id: str, stage: str, status: str, message: str) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO job_events (job_id, stage, status, message, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (job_id, stage, status, message, utc_now()),
            )

    def get_job_events(self, job_id: str) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM job_events WHERE job_id = ? ORDER BY id ASC",
                (job_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def find_recoverable_jobs(self) -> List[Dict[str, Any]]:
        """Return jobs interrupted mid-flight (for crash recovery)."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM recap_jobs
                WHERE cancelled = 0
                  AND status IN (
                    'CLAIMED', 'SEARCHING_VIDEO', 'DOWNLOADING_VIDEO', 'VERIFYING_VIDEO',
                    'ANALYZING_STORY', 'MATCHING_CLIPS', 'GENERATING_VOICE', 'RENDERING'
                  )
                """
            ).fetchall()
            return [dict(r) for r in rows]
