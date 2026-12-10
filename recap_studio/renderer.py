"""Video-Only 720p MP4 Chunked Renderer (<512MB RAM) with Strict Pre-Export Validation.

Strict VIDEO-ONLY Guarantees:
- Zero still images, slideshows, posters, abstract visuals, or solid-color/lavfi backgrounds.
- Every segment MUST cut/trim from a verified real source video file.
- Title, chapter, and outro overlays are drawn via drawtext ON TOP OF real video footage.
- Supports 16:9 (1280x720 YouTube/Facebook) and 9:16 (720x1280 TikTok).
- Records per-segment source timestamp provenance and enforces 10-point pre-export validation.
"""

from __future__ import annotations

import gc
import json
import math
import re
import struct
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .ai_engine import RecapSegment
from .config import Settings
from .logging_utils import get_logger
from .video_acquisition import validate_real_video_file

logger = get_logger("recap_studio.renderer")


def read_rss_mb() -> float:
    """Read current process VmRSS in MB from /proc/self/status."""
    try:
        status_text = Path("/proc/self/status").read_text(encoding="utf-8")
        m = re.search(r"VmRSS:\s+(\d+)\s+kB", status_text)
        if m:
            return round(int(m.group(1)) / 1024.0, 2)
    except Exception:
        pass
    return 0.0


def hex_to_ass_bgr(hex_color: str) -> str:
    """Convert #RRGGBB to ASS &H00BBGGRR format (#FFD700 -> &H0000D7FF)."""
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        return "&H0000D7FF"
    rr, gg, bb = cleaned[0:2], cleaned[2:4], cleaned[4:6]
    return f"&H00{bb.upper()}{gg.upper()}{rr.upper()}"


def resolve_dimensions(aspect_ratio: str) -> Tuple[int, int]:
    if aspect_ratio.strip() == "9:16":
        return 720, 1280
    return 1280, 720


def analyze_source_scenes(video_path: Path, source_duration: float) -> List[float]:
    """Detect real scene cut timestamps via ffmpeg scenedetect filter (bounded)."""
    try:
        proc = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-i", str(video_path),
                "-vf", "select='gt(scene,0.35)',showinfo",
                "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        pts = [float(m) for m in re.findall(r"pts_time:(\d+(?:\.\d+)?)", proc.stderr)]
        return [t for t in pts if 0.5 < t < max(0.5, source_duration - 1.5)]
    except Exception:
        return []


def match_story_clips(
    segments: List[RecapSegment],
    source_duration_sec: float,
    scene_cuts: Optional[List[float]] = None,
) -> List[Dict[str, Any]]:
    """Map each narration segment to a distinct, story-ordered source video timestamp range.

    Never exceeds source_duration_sec. Never pads with empty/filler footage.
    """
    if source_duration_sec <= 0.5:
        raise RuntimeError("SOURCE_VIDEO_UNAVAILABLE: Source video duration must be > 0.5s.")

    provenance: List[Dict[str, Any]] = []
    n = len(segments)
    if n == 0:
        return provenance

    # Distribute available footage across segments without exceeding source_duration_sec
    cursor = 0.0
    remaining_source = source_duration_sec
    cuts = sorted(scene_cuts or [])

    for idx, seg in enumerate(segments):
        segs_left = n - idx
        desired_dur = max(1.5, float(seg.duration_sec))
        # Ensure we never exceed remaining real source footage
        max_alloc = max(1.0, remaining_source / segs_left) if remaining_source >= segs_left else remaining_source
        clip_dur = round(min(desired_dur, max(1.0, source_duration_sec - cursor), max_alloc if remaining_source < desired_dur else desired_dur), 2)

        if cursor >= source_duration_sec - 0.5:
            # No more unique footage ahead; stop rather than looping/faking
            break

        # Snap start near a detected scene cut if one lies closely ahead
        chosen_start = round(cursor, 2)
        for cut in cuts:
            if chosen_start <= cut <= min(chosen_start + 1.0, source_duration_sec - clip_dur):
                chosen_start = round(cut, 2)
                break

        clip_end = round(min(source_duration_sec, chosen_start + clip_dur), 2)
        actual_dur = round(clip_end - chosen_start, 2)
        if actual_dur < 0.8:
            break

        provenance.append({
            "segment_index": idx,
            "chapter": seg.chapter,
            "scene_cue": seg.scene_cue,
            "source_start_sec": chosen_start,
            "source_end_sec": clip_end,
            "duration_sec": actual_dur,
        })
        cursor = clip_end
        remaining_source = max(0.0, source_duration_sec - cursor)

    if not provenance:
        raise RuntimeError("SOURCE_VIDEO_UNAVAILABLE: Could not extract any valid clip from source video.")
    return provenance


@dataclass
class RenderResult:
    video_path: Path
    width: int
    height: int
    aspect_ratio: str
    duration_sec: float
    chunks_rendered: int
    peak_ram_mb: float
    has_audio: bool
    provenance: List[Dict[str, Any]]


def _generate_bgm_wav(bgm_path: Path, duration_sec: float, sample_rate: int = 44100) -> None:
    """Generate a low-level ambient BGM pad WAV for ducking under narration."""
    bgm_path.parent.mkdir(parents=True, exist_ok=True)
    total = max(1, int(duration_sec * sample_rate))
    with wave.open(str(bgm_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(total):
            t = i / sample_rate
            pad = 0.04 * (
                math.sin(2.0 * math.pi * 220.0 * t)
                + 0.5 * math.sin(2.0 * math.pi * 329.63 * t)
            )
            val = max(-32767, min(32767, int(pad * 32767)))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))


def _escape_ffmpeg_path(path: Path) -> str:
    s = str(path.resolve())
    return s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def validate_export_requirements(
    source_video: Path,
    output_mp4: Path,
    srt_path: Path,
    provenance: List[Dict[str, Any]],
    expect_audio: bool = True,
) -> Dict[str, Any]:
    """10-Point Strict Pre/Post-Export Validation."""
    if not source_video.exists():
        raise RuntimeError("VALIDATION_FAILED: Source video file missing.")
    validate_real_video_file(source_video)

    if not provenance:
        raise RuntimeError("VALIDATION_FAILED: No scene timestamp provenance recorded.")
    if not srt_path.exists() or srt_path.stat().st_size == 0:
        raise RuntimeError("VALIDATION_FAILED: Subtitle SRT file missing or empty.")
    if not output_mp4.exists() or output_mp4.stat().st_size < 1024:
        raise RuntimeError("VALIDATION_FAILED: Output MP4 missing or empty.")

    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-show_entries", "stream=codec_type,codec_name,width,height,duration",
            "-of", "json",
            str(output_mp4),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    info = json.loads(probe.stdout)
    streams = info.get("streams") or []
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    dur = float((info.get("format") or {}).get("duration") or 0.0)

    if not v_streams or dur <= 0.0:
        raise RuntimeError("VALIDATION_FAILED: Output MP4 has no valid video stream or zero duration.")
    if expect_audio and not a_streams:
        raise RuntimeError("VALIDATION_FAILED: Output MP4 missing expected audio stream.")

    return {
        "valid": True,
        "duration_sec": dur,
        "width": v_streams[0].get("width"),
        "height": v_streams[0].get("height"),
        "video_codec": v_streams[0].get("codec_name"),
        "has_audio": bool(a_streams),
        "provenance_count": len(provenance),
    }


class ChunkedVideoRenderer:
    """Memory-bounded (<512MB RAM) Video-Only 720p MP4 renderer."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _render_clip_chunk(
        self,
        source_video: Path,
        prov: Dict[str, Any],
        chunk_path: Path,
        width: int,
        height: int,
        is_first: bool = False,
        is_last: bool = False,
        overlay_text: str = "",
    ) -> None:
        start = float(prov["source_start_sec"])
        dur = float(prov["duration_sec"])
        fps = self.settings.render_fps

        # Scale & center-crop/pad real source video to 16:9 (1280x720) or 9:16 (720x1280)
        filters = [
            f"scale={width}:{height}:force_original_aspect_ratio=increase",
            f"crop={width}:{height}",
            f"fade=t=in:st=0:d=0.25",
            f"fade=t=out:st={max(0.3, dur - 0.25):.2f}:d=0.25",
        ]
        # Title / Chapter / Outro overlay drawn directly on top of real video footage
        if overlay_text and Path(self.settings.subtitle_font_path).exists():
            safe_txt = overlay_text.replace("'", "").replace(":", " ")[:40]
            font_esc = _escape_ffmpeg_path(Path(self.settings.subtitle_font_path))
            filters.append(
                f"drawtext=fontfile='{font_esc}':text='{safe_txt}':"
                f"fontcolor=white:fontsize=24:box=1:boxcolor=black@0.55:boxborderw=8:"
                f"x=(w-text_w)/2:y=32:enable='between(t,0,{min(2.0, dur):.2f})'"
            )

        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{start:.2f}",
            "-t", f"{dur:.2f}",
            "-i", str(source_video),
            "-vf", ",".join(filters),
            "-an",
            "-c:v", "libx264", "-preset", "ultrafast", "-threads", "2",
            "-pix_fmt", "yuv420p", "-r", str(fps),
            str(chunk_path),
        ]
        subprocess.run(cmd, check=True, timeout=120)

    def render(
        self,
        job_id: str,
        title: str,
        segments: List[RecapSegment],
        narration_wav: Path,
        srt_path: Path,
        output_mp4: Path,
        work_dir: Path,
        source_video: Path,
        aspect_ratio: str = "16:9",
        provenance: Optional[List[Dict[str, Any]]] = None,
        completed_chunks: int = 0,
        on_chunk_complete: Optional[Callable[[int, int, float], None]] = None,
        simulate_crash_after_chunk: Optional[int] = None,
    ) -> RenderResult:
        src_info = validate_real_video_file(source_video)
        if provenance is None:
            scene_cuts = analyze_source_scenes(source_video, src_info.duration_sec)
            provenance = match_story_clips(segments, src_info.duration_sec, scene_cuts=scene_cuts)

        width, height = resolve_dimensions(aspect_ratio)
        work_dir.mkdir(parents=True, exist_ok=True)
        output_mp4.parent.mkdir(parents=True, exist_ok=True)

        total_chunks = len(provenance)
        peak_ram = read_rss_mb()
        chunk_files: List[Path] = []

        for idx, prov in enumerate(provenance):
            chunk_path = work_dir / f"{job_id}_chunk_{idx:03d}.mp4"
            chunk_files.append(chunk_path)

            if idx < completed_chunks and chunk_path.exists() and chunk_path.stat().st_size > 0:
                logger.info(f"Skipping checkpointed chunk {idx + 1}/{total_chunks} for job={job_id}")
                continue

            overlay = title if idx == 0 else (prov["chapter"] if idx == total_chunks - 1 else "")
            self._render_clip_chunk(
                source_video=source_video,
                prov=prov,
                chunk_path=chunk_path,
                width=width,
                height=height,
                is_first=(idx == 0),
                is_last=(idx == total_chunks - 1),
                overlay_text=overlay,
            )
            gc.collect()
            current_ram = read_rss_mb()
            peak_ram = max(peak_ram, current_ram)

            if on_chunk_complete:
                on_chunk_complete(idx + 1, total_chunks, peak_ram)

            if simulate_crash_after_chunk is not None and (idx + 1) == simulate_crash_after_chunk:
                raise RuntimeError(f"Simulated crash after chunk {idx + 1}/{total_chunks}")

        concat_list = work_dir / f"{job_id}_concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{p.resolve()}'" for p in chunk_files),
            encoding="utf-8",
        )
        concat_mp4 = work_dir / f"{job_id}_concat.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "concat", "-safe", "0", "-i", str(concat_list),
                "-c", "copy", str(concat_mp4),
            ],
            check=True,
            timeout=120,
        )

        total_dur = sum(float(p["duration_sec"]) for p in provenance)
        bgm_wav = work_dir / f"{job_id}_bgm.wav"
        _generate_bgm_wav(bgm_wav, total_dur)

        ass_color = hex_to_ass_bgr(self.settings.subtitle_color_hex)
        fonts_dir = str(Path(self.settings.subtitle_font_path).parent)
        escaped_srt = _escape_ffmpeg_path(srt_path)
        escaped_fonts = _escape_ffmpeg_path(Path(fonts_dir))
        sub_filter = (
            f"subtitles='{escaped_srt}':fontsdir='{escaped_fonts}':"
            f"force_style='FontName={self.settings.subtitle_font_name},FontSize=22,"
            f"PrimaryColour={ass_color},OutlineColour=&H00000000,BorderStyle=1,Outline=2,Alignment=2'"
        )

        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(concat_mp4),
                "-i", str(narration_wav),
                "-i", str(bgm_wav),
                "-filter_complex",
                "[1:a]volume=1.0[narr];[2:a]volume=0.18[bgm];[narr][bgm]amix=inputs=2:duration=first:dropout_transition=2[aout]",
                "-map", "0:v:0",
                "-map", "[aout]",
                "-vf", sub_filter,
                "-c:v", "libx264", "-preset", "ultrafast", "-threads", "2",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k",
                "-shortest",
                "-movflags", "+faststart",
                str(output_mp4),
            ],
            check=True,
            timeout=180,
        )

        val = validate_export_requirements(
            source_video=source_video,
            output_mp4=output_mp4,
            srt_path=srt_path,
            provenance=provenance,
            expect_audio=True,
        )
        peak_ram = max(peak_ram, read_rss_mb())
        logger.info(
            f"Render finished job={job_id} {width}x{height} ({aspect_ratio}) dur={val['duration_sec']:.2f}s peak_ram={peak_ram:.2f}MB"
        )
        return RenderResult(
            video_path=output_mp4,
            width=width,
            height=height,
            aspect_ratio=aspect_ratio,
            duration_sec=float(val["duration_sec"]),
            chunks_rendered=total_chunks,
            peak_ram_mb=peak_ram,
            has_audio=True,
            provenance=provenance,
        )
