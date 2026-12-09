"""End-to-end recap pipeline with SQLite checkpointing, crash recovery, and resume/retry."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .ai_engine import AIStoryEngine, RecapSegment
from .config import Settings
from .database import Database
from .logging_utils import get_logger
from .renderer import ChunkedVideoRenderer
from .tts_srt import BurmeseTTSService

logger = get_logger("recap_studio.pipeline")


class RecapPipeline:
    """Coordinates AI Scripting -> Burmese TTS/SRT -> Chunked 720p Video Render."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        ai_engine: Optional[AIStoryEngine] = None,
        tts_service: Optional[BurmeseTTSService] = None,
        renderer: Optional[ChunkedVideoRenderer] = None,
        notifier: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.ai_engine = ai_engine or AIStoryEngine(settings)
        self.tts_service = tts_service or BurmeseTTSService(settings)
        self.renderer = renderer or ChunkedVideoRenderer(settings)
        self.notifier = notifier

    def _notify(self, text: str) -> None:
        if self.notifier:
            try:
                self.notifier(text)
            except Exception as exc:
                logger.warning(f"Notification dispatch failed: {exc}")

    def enqueue_job(
        self,
        title: str,
        category: str,
        synopsis: str,
        media_id: Optional[int] = None,
        source_video: Optional[Path] = None,
        allow_synthetic_preview: bool = False,
        simulate_crash_after_chunk: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Persist a new job in SQLite 'queued' state for background worker execution."""
        src_str = str(source_video.resolve()) if source_video else ""
        if self.settings.require_source_video and not allow_synthetic_preview:
            if not src_str or not Path(src_str).exists():
                raise ValueError(
                    "Real source video is required (upload a video via /api/media/upload first)."
                )

        job_id = f"job_{uuid.uuid4().hex[:10]}"
        checkpoint_data = {
            "category": category,
            "synopsis": synopsis,
            "allow_synthetic_preview": allow_synthetic_preview,
            "simulate_crash_after_chunk": simulate_crash_after_chunk,
        }
        return self.db.create_job(
            job_id=job_id,
            title=title,
            media_id=media_id,
            source_video_path=src_str,
            checkpoint_data=checkpoint_data,
        )

    def create_and_run(
        self,
        title: str,
        category: str,
        synopsis: str,
        media_id: Optional[int] = None,
        source_video: Optional[Path] = None,
        allow_synthetic_preview: bool = False,
        simulate_crash_after_chunk: Optional[int] = None,
    ) -> Dict[str, Any]:
        job = self.enqueue_job(
            title=title,
            category=category,
            synopsis=synopsis,
            media_id=media_id,
            source_video=source_video,
            allow_synthetic_preview=allow_synthetic_preview,
            simulate_crash_after_chunk=simulate_crash_after_chunk,
        )
        return self.execute_job(job["id"])

    def execute_job(self, job_id: str) -> Dict[str, Any]:
        job = self.db.get_job(job_id)
        if not job:
            raise ValueError(f"Job not found: {job_id}")

        checkpoint = json.loads(job.get("checkpoint_json") or "{}")
        title = job["title"]
        category = checkpoint.get("category", "anime")
        synopsis = checkpoint.get("synopsis", title)
        allow_synthetic = bool(checkpoint.get("allow_synthetic_preview", False))
        simulate_crash = checkpoint.get("simulate_crash_after_chunk")
        src_path_str = job.get("source_video_path") or ""
        source_video = Path(src_path_str) if src_path_str else None
        segments: List[RecapSegment] = []

        try:
            if self.settings.require_source_video and not allow_synthetic:
                if not source_video or not source_video.exists():
                    raise RuntimeError(
                        "Missing source video file; cannot render a real recap without source footage."
                    )

            # Stage 1: AI Story Understanding
            if not checkpoint.get("ai_done"):
                self.db.update_job(job_id, status="ai_scripting", current_stage="ai_scripting", error_message="")
                self.db.add_job_event(job_id, "ai_scripting", "running", "Generating grounded Burmese recap")
                ai_res = self.ai_engine.generate_recap(title=title, category=category, synopsis=synopsis)
                segments = ai_res.segments
                checkpoint["ai_done"] = True
                checkpoint["segments"] = [
                    {
                        "chapter": s.chapter,
                        "text_my": s.text_my,
                        "scene_cue": s.scene_cue,
                        "duration_sec": s.duration_sec,
                    }
                    for s in segments
                ]
                self.db.update_job(
                    job_id,
                    ai_provider_used=ai_res.provider,
                    hallucination_score=ai_res.hallucination_score,
                    script_burmese=ai_res.burmese_script,
                    checkpoint_json=json.dumps(checkpoint, ensure_ascii=False),
                )
                self.db.add_job_event(
                    job_id,
                    "ai_scripting",
                    "done",
                    f"Provider={ai_res.provider}, Grounding={ai_res.hallucination_score}",
                )
            else:
                segments = [RecapSegment(**s) for s in checkpoint.get("segments", [])]

            # Stage 2: Burmese TTS & Timed SRT + LUFS
            if not checkpoint.get("tts_done"):
                self.db.update_job(job_id, status="tts_generating", current_stage="tts_generating")
                self.db.add_job_event(job_id, "tts_generating", "running", "Synthesizing Burmese audio & SRT")
                tts_out = self.tts_service.synthesize(job_id, segments, self.settings.temp_dir / job_id)
                checkpoint["tts_done"] = True
                checkpoint["wav_path"] = str(tts_out.wav_path)
                checkpoint["mp3_path"] = str(tts_out.mp3_path)
                checkpoint["srt_path"] = str(tts_out.srt_path)
                self.db.update_job(
                    job_id,
                    audio_path=str(tts_out.mp3_path),
                    srt_path=str(tts_out.srt_path),
                    lufs_integrated=tts_out.integrated_lufs,
                    tts_engine_used=tts_out.tts_engine_used,
                    is_real_burmese_speech=1 if tts_out.is_real_burmese_speech else 0,
                    checkpoint_json=json.dumps(checkpoint, ensure_ascii=False),
                )
                self.db.add_job_event(
                    job_id,
                    "tts_generating",
                    "done",
                    f"Engine={tts_out.tts_engine_used}, RealSpeech={tts_out.is_real_burmese_speech}, LUFS={tts_out.integrated_lufs:.2f}",
                )

            # Stage 3: Chunked 720p MP4 Video Rendering
            self.db.update_job(job_id, status="rendering", current_stage="rendering")
            self.db.add_job_event(job_id, "rendering", "running", "Starting chunked 720p MP4 render")

            completed_chunks = int(job.get("completed_chunks") or 0)
            output_mp4 = self.settings.output_dir / f"{job_id}_recap_720p.mp4"

            def _on_chunk(done: int, total: int, peak_ram: float) -> None:
                self.db.update_job(
                    job_id,
                    completed_chunks=done,
                    total_chunks=total,
                    peak_ram_mb=peak_ram,
                )

            render_res = self.renderer.render(
                job_id=job_id,
                title=title,
                segments=segments,
                narration_wav=Path(checkpoint["wav_path"]),
                srt_path=Path(checkpoint["srt_path"]),
                output_mp4=output_mp4,
                work_dir=self.settings.temp_dir / job_id,
                source_video=source_video,
                allow_synthetic_preview=allow_synthetic,
                completed_chunks=completed_chunks,
                on_chunk_complete=_on_chunk,
                simulate_crash_after_chunk=simulate_crash,
            )

            # Clear one-shot crash simulation flag after completion
            if "simulate_crash_after_chunk" in checkpoint:
                checkpoint["simulate_crash_after_chunk"] = None

            final_job = self.db.update_job(
                job_id,
                status="completed",
                current_stage="completed",
                video_path=str(render_res.video_path),
                peak_ram_mb=render_res.peak_ram_mb,
                completed_chunks=render_res.chunks_rendered,
                total_chunks=render_res.chunks_rendered,
                is_synthetic_preview=1 if render_res.is_synthetic_preview else 0,
                checkpoint_json=json.dumps(checkpoint, ensure_ascii=False),
            )
            self.db.add_job_event(
                job_id,
                "completed",
                "done",
                f"Rendered {render_res.video_path.name} (offsets={render_res.selected_offsets})",
            )
            self._notify(f"[Myanmar Recap Studio] Completed: {title} ({job_id})")
            return final_job  # type: ignore

        except Exception as exc:
            logger.error(f"Pipeline error for {job_id}: {exc}")
            failed_job = self.db.update_job(
                job_id,
                status="failed",
                error_message=str(exc),
            )
            self.db.add_job_event(job_id, "failed", "error", str(exc))
            self._notify(f"[Myanmar Recap Studio] Failed: {title} ({job_id}) - {exc}")
            return failed_job  # type: ignore

    def retry_or_resume(self, job_id: str, enqueue_only: bool = False) -> Dict[str, Any]:
        job = self.db.get_job(job_id)
        if not job:
            raise ValueError(f"Job not found: {job_id}")
        checkpoint = json.loads(job.get("checkpoint_json") or "{}")
        checkpoint["simulate_crash_after_chunk"] = None
        self.db.update_job(
            job_id,
            retry_count=int(job.get("retry_count") or 0) + 1,
            checkpoint_json=json.dumps(checkpoint, ensure_ascii=False),
            status="queued" if enqueue_only else job["status"],
            error_message="",
        )
        self.db.add_job_event(job_id, "retry", "queued", "Resuming job from last checkpoint")
        if enqueue_only:
            return self.db.get_job(job_id)  # type: ignore
        return self.execute_job(job_id)

    def recover_interrupted_jobs(self, requeue: bool = True) -> List[str]:
        """Recover interrupted mid-flight jobs on startup by requeuing them from checkpoints."""
        recovered: List[str] = []
        for job in self.db.find_recoverable_jobs():
            checkpoint = json.loads(job.get("checkpoint_json") or "{}")
            checkpoint["simulate_crash_after_chunk"] = None
            target_status = "queued" if requeue else "failed"
            self.db.update_job(
                job["id"],
                status=target_status,
                checkpoint_json=json.dumps(checkpoint, ensure_ascii=False),
                error_message="Recovered from interrupted worker; resuming from checkpoint" if requeue else "Interrupted by restart",
            )
            self.db.add_job_event(
                job["id"],
                "crash_recovery",
                target_status,
                "Recovered interrupted job from SQLite checkpoint",
            )
            recovered.append(job["id"])
        return recovered
