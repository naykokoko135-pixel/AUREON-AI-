"""End-to-end Video-Only recap pipeline with Gemini Vision, Semantic Clip Matching, and Crash Recovery."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .ai_engine import AIStoryEngine, RecapSegment, VisionUnavailableError
from .clip_matcher import AnalyzedScene, NarrationBeat, semantic_match_clips
from .config import Settings
from .database import Database
from .logging_utils import get_logger
from .renderer import ChunkedVideoRenderer
from .tts_srt import BurmeseTTSService
from .video_acquisition import VideoAcquisitionService, validate_real_video_file

logger = get_logger("recap_studio.pipeline")


class RecapPipeline:
    """Coordinates Source Acquisition -> Gemini Vision -> Burmese Script -> Semantic Clip Match -> Voice/SRT -> Render."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        ai_engine: Optional[AIStoryEngine] = None,
        tts_service: Optional[BurmeseTTSService] = None,
        renderer: Optional[ChunkedVideoRenderer] = None,
        acquisition: Optional[VideoAcquisitionService] = None,
        notifier: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.ai_engine = ai_engine or AIStoryEngine(settings)
        self.tts_service = tts_service or BurmeseTTSService(settings)
        self.renderer = renderer or ChunkedVideoRenderer(settings)
        self.acquisition = acquisition or VideoAcquisitionService(settings)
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
        aspect_ratio: str = "16:9",
        simulate_crash_after_chunk: Optional[int] = None,
    ) -> Dict[str, Any]:
        src_str = str(source_video.resolve()) if source_video else ""
        if src_str:
            validate_real_video_file(Path(src_str))
        elif not self.settings.auto_acquire_video:
            raise ValueError("SOURCE_VIDEO_REQUIRED: Upload a real source video before creating a job.")

        job_id = f"job_{uuid.uuid4().hex[:10]}"
        checkpoint_data = {
            "category": category,
            "synopsis": synopsis,
            "simulate_crash_after_chunk": simulate_crash_after_chunk,
        }
        return self.db.create_job(
            job_id=job_id,
            title=title,
            media_id=media_id,
            source_video_path=src_str,
            aspect_ratio=aspect_ratio if aspect_ratio in {"16:9", "9:16"} else "16:9",
            checkpoint_data=checkpoint_data,
        )

    def create_and_run(
        self,
        title: str,
        category: str,
        synopsis: str,
        media_id: Optional[int] = None,
        source_video: Optional[Path] = None,
        aspect_ratio: str = "16:9",
        simulate_crash_after_chunk: Optional[int] = None,
    ) -> Dict[str, Any]:
        job = self.enqueue_job(
            title=title,
            category=category,
            synopsis=synopsis,
            media_id=media_id,
            source_video=source_video,
            aspect_ratio=aspect_ratio,
            simulate_crash_after_chunk=simulate_crash_after_chunk,
        )
        return self.execute_job(job["id"])

    def execute_job(self, job_id: str) -> Dict[str, Any]:
        job = self.db.get_job(job_id)
        if not job:
            raise ValueError(f"Job not found: {job_id}")
        if job.get("cancelled"):
            return self.db.update_job(job_id, status="CANCELLED", current_stage="CANCELLED")  # type: ignore

        checkpoint = json.loads(job.get("checkpoint_json") or "{}")
        title = job["title"]
        category = checkpoint.get("category", "anime")
        synopsis = checkpoint.get("synopsis", title)
        aspect_ratio = job.get("aspect_ratio") or "16:9"
        simulate_crash = checkpoint.get("simulate_crash_after_chunk")
        src_path_str = job.get("source_video_path") or ""
        source_video = Path(src_path_str) if src_path_str else None
        work_dir = self.settings.temp_dir / job_id

        try:
            # Stage 0: Verify or Acquire Real Source Video
            if source_video and source_video.exists():
                self.db.update_job(
                    job_id,
                    status="VERIFYING_VIDEO",
                    current_stage="VERIFYING_VIDEO",
                    source_search_status=f"Using uploaded source video: {source_video.name}",
                )
                src_info = validate_real_video_file(source_video)
            elif self.settings.auto_acquire_video:
                def _acq_status(st: str, msg: str) -> None:
                    self.db.update_job(job_id, status=st, current_stage=st, source_search_status=msg)
                    self.db.add_job_event(job_id, st, "running", msg)
                    self._notify(f"[Myanmar Recap Studio] {job_id} ({st}): {msg}")

                info, cand, detail = self.acquisition.acquire_for_title(job_id, title, on_status=_acq_status)
                if info is None:
                    next_retry = (
                        datetime.now(timezone.utc) + timedelta(seconds=self.settings.source_cooldown_sec)
                    ).isoformat()
                    retrying_job = self.db.update_job(
                        job_id,
                        status="RETRYING_SOURCE",
                        current_stage="RETRYING_SOURCE",
                        retry_count=int(job.get("retry_count") or 0) + 1,
                        next_retry_at=next_retry,
                        source_search_status=detail,
                        error_message=f"SOURCE_VIDEO_UNAVAILABLE: {detail}. Scheduled background retry.",
                    )
                    self.db.add_job_event(job_id, "RETRYING_SOURCE", "waiting", detail)
                    self._notify(f"[Myanmar Recap Studio] {job_id} RETRYING_SOURCE: {detail}")
                    return retrying_job  # type: ignore

                src_info = info
                source_video = info.path
                media_id = self.db.insert_media_item({
                    "title": title,
                    "category": category,
                    "media_format": "animation" if category != "international_movie" else "live_action",
                    "origin_country": "INTL",
                    "language": "und",
                    "source_url": cand.download_url if cand else "",
                    "source_video_path": str(source_video),
                    "sha256_hash": info.sha256_hash,
                    "synopsis": synopsis,
                    "duration_sec": int(round(info.duration_sec)),
                    "video_codec": info.codec_name,
                    "width": info.width,
                    "height": info.height,
                    "metadata": {"provider": cand.provider if cand else "acquired"},
                })
                self.db.update_job(
                    job_id,
                    media_id=media_id,
                    source_video_path=str(source_video),
                    source_search_status=detail,
                    next_retry_at="",
                )
            else:
                raise RuntimeError("SOURCE_VIDEO_REQUIRED: Real source video is missing.")

            # Stage 1: Real Gemini Video Understanding + Grounded Burmese Script
            analyzed_scenes: List[AnalyzedScene] = []
            segments: List[RecapSegment] = []

            if not checkpoint.get("ai_done"):
                self.db.update_job(job_id, status="ANALYZING_STORY", current_stage="ANALYZING_STORY", error_message="")
                self.db.add_job_event(job_id, "ANALYZING_STORY", "running", "Analyzing source video frames with Vision")
                try:
                    vision_res = self.ai_engine.analyze_video_scenes(
                        video_path=source_video,
                        title=title,
                        synopsis=synopsis,
                        source_duration_sec=src_info.duration_sec,
                        work_dir=work_dir,
                        max_frames=8,
                    )
                except VisionUnavailableError as v_exc:
                    next_retry = (
                        datetime.now(timezone.utc) + timedelta(seconds=self.settings.source_cooldown_sec)
                    ).isoformat()
                    retrying_v = self.db.update_job(
                        job_id,
                        status="RETRYING_VISION",
                        current_stage="RETRYING_VISION",
                        retry_count=int(job.get("retry_count") or 0) + 1,
                        next_retry_at=next_retry,
                        error_message=f"VISION_UNAVAILABLE: {v_exc}. Scheduled retry.",
                    )
                    self.db.add_job_event(job_id, "RETRYING_VISION", "waiting", str(v_exc))
                    return retrying_v  # type: ignore

                analyzed_scenes = vision_res.scenes
                ai_res = self.ai_engine.generate_recap(
                    title=title,
                    category=category,
                    synopsis=synopsis,
                    scenes=analyzed_scenes,
                )
                segments = ai_res.segments
                checkpoint["ai_done"] = True
                checkpoint["vision_provider"] = vision_res.vision_provider
                checkpoint["analyzed_scenes"] = [
                    {
                        "scene_id": s.scene_id,
                        "start_sec": s.start_sec,
                        "end_sec": s.end_sec,
                        "characters": s.characters,
                        "actions": s.actions,
                        "location": s.location,
                        "dialogue_context": s.dialogue_context,
                        "plot_event": s.plot_event,
                        "visual_description": s.visual_description,
                    }
                    for s in analyzed_scenes
                ]
                checkpoint["segments"] = [
                    {
                        "chapter": s.chapter,
                        "text_my": s.text_my,
                        "scene_cue": s.scene_cue,
                        "duration_sec": s.duration_sec,
                        "scene_id": s.scene_id,
                        "narration_id": s.narration_id,
                        "match_keywords": list(s.match_keywords),
                    }
                    for s in segments
                ]
                self.db.update_job(
                    job_id,
                    vision_provider_used=vision_res.vision_provider,
                    analyzed_scenes_json=json.dumps(checkpoint["analyzed_scenes"], ensure_ascii=False),
                    ai_provider_used=ai_res.provider,
                    hallucination_score=ai_res.hallucination_score,
                    script_burmese=ai_res.burmese_script,
                    checkpoint_json=json.dumps(checkpoint, ensure_ascii=False),
                )
                self.db.add_job_event(
                    job_id,
                    "ANALYZING_STORY",
                    "done",
                    f"Vision={vision_res.vision_provider} ({len(analyzed_scenes)} scenes), Script={ai_res.provider}",
                )
            else:
                analyzed_scenes = [AnalyzedScene(**s) for s in checkpoint.get("analyzed_scenes", [])]
                segments = [
                    RecapSegment(
                        chapter=s["chapter"],
                        text_my=s["text_my"],
                        scene_cue=s["scene_cue"],
                        duration_sec=s["duration_sec"],
                        scene_id=s.get("scene_id", ""),
                        narration_id=s.get("narration_id", ""),
                        match_keywords=tuple(s.get("match_keywords", [])),
                    )
                    for s in checkpoint.get("segments", [])
                ]

            # Stage 2: True Semantic Clip Matching (with low-confidence re-analysis & retry queue)
            self.db.update_job(job_id, status="MATCHING_CLIPS", current_stage="MATCHING_CLIPS")
            beats = [
                NarrationBeat(
                    narration_id=seg.narration_id or f"nar_{i + 1}",
                    scene_id=seg.scene_id,
                    chapter=seg.chapter,
                    text_my=seg.text_my,
                    match_keywords=list(seg.match_keywords),
                    duration_sec=seg.duration_sec,
                )
                for i, seg in enumerate(segments)
            ]
            src_media_id = job.get("media_id") or 0
            provenance, avg_conf, low_notes = semantic_match_clips(
                narrations=beats,
                analyzed_scenes=analyzed_scenes,
                source_video_id=src_media_id,
                source_sha256=src_info.sha256_hash,
                source_duration_sec=src_info.duration_sec,
                min_confidence=self.settings.min_match_confidence,
            )

            # Low confidence -> re-analyze with denser frame samples once before giving up
            if (len(provenance) < len(beats) or avg_conf < self.settings.min_match_confidence) and not checkpoint.get("vision_retried"):
                checkpoint["vision_retried"] = True
                self.db.add_job_event(
                    job_id,
                    "MATCHING_CLIPS",
                    "retrying",
                    f"Low match confidence ({avg_conf:.2f}); re-sampling denser frames for Vision",
                )
                try:
                    retry_vis = self.ai_engine.analyze_video_scenes(
                        video_path=source_video,
                        title=title,
                        synopsis=synopsis,
                        source_duration_sec=src_info.duration_sec,
                        work_dir=work_dir,
                        max_frames=12,
                    )
                    analyzed_scenes = retry_vis.scenes
                    provenance, avg_conf, low_notes = semantic_match_clips(
                        narrations=beats,
                        analyzed_scenes=analyzed_scenes,
                        source_video_id=src_media_id,
                        source_sha256=src_info.sha256_hash,
                        source_duration_sec=src_info.duration_sec,
                        min_confidence=self.settings.min_match_confidence,
                    )
                except Exception as exc:
                    low_notes.append(f"Vision re-analysis error: {exc}")

            if len(provenance) < len(beats) or avg_conf < self.settings.min_match_confidence:
                next_retry = (
                    datetime.now(timezone.utc) + timedelta(seconds=self.settings.source_cooldown_sec)
                ).isoformat()
                reason = "; ".join(low_notes) or f"Confidence {avg_conf:.2f} below {self.settings.min_match_confidence}"
                retry_match_job = self.db.update_job(
                    job_id,
                    status="RETRYING_MATCH",
                    current_stage="RETRYING_MATCH",
                    matching_confidence=avg_conf,
                    retry_count=int(job.get("retry_count") or 0) + 1,
                    next_retry_at=next_retry,
                    checkpoint_json=json.dumps(checkpoint, ensure_ascii=False),
                    error_message=f"LOW_CONFIDENCE_CLIP_MATCH: {reason}. Never filling with random footage.",
                )
                self.db.add_job_event(job_id, "RETRYING_MATCH", "waiting", reason)
                return retry_match_job  # type: ignore

            self.db.update_job(
                job_id,
                clip_provenance_json=json.dumps(provenance, ensure_ascii=False),
                matching_confidence=avg_conf,
            )
            self.db.add_job_event(
                job_id,
                "MATCHING_CLIPS",
                "done",
                f"Matched {len(provenance)} clips semantically (avg_confidence={avg_conf:.2f})",
            )

            # Sync narration segment durations to exact matched source clip durations
            synced_segments = [
                RecapSegment(
                    chapter=segments[p["segment_index"]].chapter,
                    text_my=segments[p["segment_index"]].text_my,
                    scene_cue=p["scene_id"],
                    duration_sec=float(p["duration_sec"]),
                    scene_id=p["scene_id"],
                    narration_id=p["narration_id"],
                )
                for p in provenance
            ]

            # Stage 3: Burmese TTS & Timed SRT + LUFS
            if not checkpoint.get("tts_done"):
                self.db.update_job(job_id, status="GENERATING_VOICE", current_stage="GENERATING_VOICE")
                self.db.add_job_event(job_id, "GENERATING_VOICE", "running", "Synthesizing Burmese voice & SRT")
                tts_out = self.tts_service.synthesize(job_id, synced_segments, work_dir)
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
                    "GENERATING_VOICE",
                    "done",
                    f"Engine={tts_out.tts_engine_used}, RealSpeech={tts_out.is_real_burmese_speech}, LUFS={tts_out.integrated_lufs:.2f}",
                )

            # Stage 4: Video-Only Chunked 720p MP4 Rendering using exact semantic provenance
            self.db.update_job(job_id, status="RENDERING", current_stage="RENDERING")
            self.db.add_job_event(job_id, "RENDERING", "running", f"Rendering {aspect_ratio} 720p MP4 from matched clips")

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
                segments=synced_segments,
                narration_wav=Path(checkpoint["wav_path"]),
                srt_path=Path(checkpoint["srt_path"]),
                output_mp4=output_mp4,
                work_dir=work_dir,
                source_video=source_video,
                aspect_ratio=aspect_ratio,
                provenance=provenance,
                completed_chunks=completed_chunks,
                on_chunk_complete=_on_chunk,
                simulate_crash_after_chunk=simulate_crash,
            )

            if "simulate_crash_after_chunk" in checkpoint:
                checkpoint["simulate_crash_after_chunk"] = None

            final_job = self.db.update_job(
                job_id,
                status="COMPLETED",
                current_stage="COMPLETED",
                video_path=str(render_res.video_path),
                peak_ram_mb=render_res.peak_ram_mb,
                completed_chunks=render_res.chunks_rendered,
                total_chunks=render_res.chunks_rendered,
                clip_provenance_json=json.dumps(render_res.provenance, ensure_ascii=False),
                is_synthetic_preview=0,
                checkpoint_json=json.dumps(checkpoint, ensure_ascii=False),
            )
            self.db.add_job_event(
                job_id,
                "COMPLETED",
                "done",
                f"Rendered {render_res.video_path.name} ({render_res.width}x{render_res.height})",
            )
            self._notify(f"[Myanmar Recap Studio] COMPLETED: {title} ({job_id})")
            return final_job  # type: ignore

        except Exception as exc:
            logger.error(f"Pipeline error for {job_id}: {exc}")
            failed_job = self.db.update_job(
                job_id,
                status="FAILED",
                error_message=str(exc),
            )
            self.db.add_job_event(job_id, "FAILED", "error", str(exc))
            self._notify(f"[Myanmar Recap Studio] FAILED: {title} ({job_id}) - {exc}")
            return failed_job  # type: ignore

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        job = self.db.get_job(job_id)
        if not job:
            raise ValueError(f"Job not found: {job_id}")
        updated = self.db.update_job(job_id, cancelled=1, status="CANCELLED", current_stage="CANCELLED")
        self.db.add_job_event(job_id, "CANCELLED", "cancelled", "Cancelled by user")
        return updated  # type: ignore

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
            status="QUEUED" if enqueue_only else job["status"],
            next_retry_at="",
            cancelled=0,
            error_message="",
        )
        self.db.add_job_event(job_id, "RETRY", "queued", "Resuming job from last checkpoint")
        if enqueue_only:
            return self.db.get_job(job_id)  # type: ignore
        return self.execute_job(job_id)

    def recover_interrupted_jobs(self, requeue: bool = True) -> List[str]:
        recovered: List[str] = []
        for job in self.db.find_recoverable_jobs():
            checkpoint = json.loads(job.get("checkpoint_json") or "{}")
            checkpoint["simulate_crash_after_chunk"] = None
            target_status = "QUEUED" if requeue else "FAILED"
            self.db.update_job(
                job["id"],
                status=target_status,
                checkpoint_json=json.dumps(checkpoint, ensure_ascii=False),
                error_message="Recovered from interrupted worker; resuming from checkpoint" if requeue else "Interrupted by restart",
            )
            self.db.add_job_event(
                job["id"],
                "CRASH_RECOVERY",
                target_status,
                "Recovered interrupted job from SQLite checkpoint",
            )
            recovered.append(job["id"])
        return recovered
