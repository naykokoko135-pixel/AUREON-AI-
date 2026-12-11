"""Persistent SQLite-backed Background Worker with bounded concurrency and crash recovery."""

from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

from .config import Settings
from .database import Database
from .logging_utils import get_logger
from .pipeline import RecapPipeline

logger = get_logger("recap_studio.worker")


class BackgroundJobWorker:
    """Polls SQLite 'queued' jobs and executes them with bounded concurrency."""

    def __init__(self, settings: Settings, db: Database, pipeline: RecapPipeline) -> None:
        self.settings = settings
        self.db = db
        self.pipeline = pipeline
        self.worker_id = f"worker_{uuid.uuid4().hex[:8]}"
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._pool: Optional[ThreadPoolExecutor] = None
        self._active_futures = set()
        self._lock = threading.Lock()

    def start(self) -> List[str]:
        """Recover interrupted jobs and start the background polling loop."""
        recovered = self.pipeline.recover_interrupted_jobs(requeue=True)
        if recovered:
            logger.warning(f"Worker {self.worker_id} requeued interrupted jobs: {recovered}")
        self._stop_event.clear()
        self._pool = ThreadPoolExecutor(max_workers=max(1, self.settings.worker_concurrency))
        self._thread = threading.Thread(target=self._run_loop, name=self.worker_id, daemon=True)
        self._thread.start()
        return recovered

    def wake(self) -> None:
        self._wake_event.set()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        if self._pool:
            self._pool.shutdown(wait=True)
            self._pool = None

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                done = {f for f in self._active_futures if f.done()}
                self._active_futures -= done
                capacity = max(0, self.settings.worker_concurrency - len(self._active_futures))

            claimed_any = False
            for _ in range(capacity):
                job = self.db.claim_next_queued_job(self.worker_id)
                if not job or not self._pool:
                    break
                claimed_any = True
                fut = self._pool.submit(self.pipeline.execute_job, job["id"])
                with self._lock:
                    self._active_futures.add(fut)

            if not claimed_any:
                self._wake_event.wait(timeout=self.settings.worker_poll_interval_sec)
                self._wake_event.clear()
