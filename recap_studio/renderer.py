"""720p MP4 Chunked Video Renderer (<512MB RAM) with Story-Matched Clip Selection.

Features:
- Requires real source video by default (never silently renders abstract color cards as real recaps)
- Probes source video duration and selects story-matched segments across the timeline
- Chapter/transition fades and branded outro card
- Narration + ducked BGM audio mix
- Yellow (#FFD700 -> ASS &H0000D7FF) Noto Sans Myanmar subtitle burn-in
- Chunked rendering with per-chunk checkpointing for crash recovery & <512MB RAM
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
from typing import Callable, List, Optional

from .ai_engine import RecapSegment
from .config import Settings
from .logging_utils import get_logger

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


def probe_video_duration(video_path: Path) -> float:
    """Return duration in seconds of a real source video via ffprobe."""
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    data = json.loads(probe.stdout)
    dur = float((data.get("format") or {}).get("duration") or 0.0)
    if dur <= 0.5:
        raise RuntimeError(f"Invalid or zero-duration source video: {video_path.name}")
    return dur


def compute_story_matched_offsets(
    segments: List[RecapSegment],
    source_duration_sec: float,
) -> List[float]:
    """Select story-matched start timestamps distributed across the source video arc."""
    story_segments = [s for s in segments if s.scene_cue != "outro_card"]
    n = max(1, len(story_segments))
    offsets: List[float] = []
    for idx, seg in enumerate(segments):
        if seg.scene_cue == "outro_card":
            offsets.append(max(0.0, source_duration_sec - max(1.5, float(seg.duration_sec))))
            continue
        dur = max(1.5, float(seg.duration_sec))
        max_start = max(0.0, source_duration_sec - dur)
        if n == 1 or max_start == 0.0:
            offsets.append(0.0)
        else:
            # Spread across 5%..90% of source timeline according to story beat position
            ratio = 0.05 + 0.85 * (idx / max(1, n - 1))
            offsets.append(round(min(max_start, max_start * ratio), 2))
    return offsets


@dataclass
class RenderResult:
    video_path: Path
    width: int
    height: int
    duration_sec: float
    chunks_rendered: int
    peak_ram_mb: float
    has_audio: bool
    is_synthetic_preview: bool
    selected_offsets: List[float]


def _generate_bgm_wav(bgm_path: Path, duration_sec: float, sample_rate: int = 44100) -> None:
    """Generate a gentle low-level ambient pad WAV for BGM mixing."""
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


class ChunkedVideoRenderer:
    """Memory-bounded (<512MB RAM) 720p MP4 renderer with story-matched clip selection."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _render_chunk(
        self,
        chunk_idx: int,
        seg: RecapSegment,
        start_offset: float,
        chunk_path: Path,
        source_video: Optional[Path] = None,
        is_outro: bool = False,
        allow_synthetic_preview: bool = False,
    ) -> None:
        dur = max(1.5, float(seg.duration_sec))
        w = self.settings.render_width
        h = self.settings.render_height
        fps = self.settings.render_fps

        if source_video and source_video.exists() and not is_outro:
            vf = (
                f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
                f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,"
                f"fade=t=in:st=0:d=0.35,fade=t=out:st={max(0.5, dur - 0.35):.2f}:d=0.35"
            )
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-ss", f"{start_offset:.2f}",
                "-t", f"{dur:.2f}",
                "-i", str(source_video),
                "-vf", vf,
                "-an",
                "-c:v", "libx264", "-preset", "ultrafast", "-threads", "2",
                "-pix_fmt", "yuv420p", "-r", str(fps),
                str(chunk_path),
            ]
        elif is_outro or allow_synthetic_preview:
            bg_color = "#090d16" if is_outro else "#111827"
            vf = f"fade=t=in:st=0:d=0.35,fade=t=out:st={max(0.5, dur - 0.35):.2f}:d=0.35"
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi",
                "-i", f"color=c={bg_color}:s={w}x{h}:r={fps}:d={dur:.2f}",
                "-vf", vf,
                "-an",
                "-c:v", "libx264", "-preset", "ultrafast", "-threads", "2",
                "-pix_fmt", "yuv420p",
                str(chunk_path),
            ]
        else:
            raise RuntimeError("Missing real source video for segment rendering")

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
        source_video: Optional[Path] = None,
        allow_synthetic_preview: bool = False,
        completed_chunks: int = 0,
        on_chunk_complete: Optional[Callable[[int, int, float], None]] = None,
        simulate_crash_after_chunk: Optional[int] = None,
    ) -> RenderResult:
        has_real_source = bool(source_video and source_video.exists())
        if not has_real_source and not allow_synthetic_preview:
            raise RuntimeError(
                "Source video file is required to render a real recap; "
                "refusing to silently generate abstract color backgrounds."
            )

        work_dir.mkdir(parents=True, exist_ok=True)
        output_mp4.parent.mkdir(parents=True, exist_ok=True)

        render_segments = list(segments)
        if not render_segments or render_segments[-1].scene_cue != "outro_card":
            render_segments.append(
                RecapSegment(
                    chapter="Outro",
                    text_my="Myanmar Recap Studio မှ တင်ဆက်ပေးခဲ့ပါတယ်။",
                    scene_cue="outro_card",
                    duration_sec=2.0,
                )
            )

        offsets: List[float] = [0.0] * len(render_segments)
        if has_real_source and source_video is not None:
            src_dur = probe_video_duration(source_video)
            offsets = compute_story_matched_offsets(render_segments, src_dur)

        total_chunks = len(render_segments)
        peak_ram = read_rss_mb()
        chunk_files: List[Path] = []

        for idx, seg in enumerate(render_segments):
            chunk_path = work_dir / f"{job_id}_chunk_{idx:03d}.mp4"
            chunk_files.append(chunk_path)

            if idx < completed_chunks and chunk_path.exists() and chunk_path.stat().st_size > 0:
                logger.info(f"Skipping checkpointed chunk {idx + 1}/{total_chunks} for job={job_id}")
                continue

            is_outro = seg.scene_cue == "outro_card"
            self._render_chunk(
                chunk_idx=idx,
                seg=seg,
                start_offset=offsets[idx],
                chunk_path=chunk_path,
                source_video=source_video,
                is_outro=is_outro,
                allow_synthetic_preview=allow_synthetic_preview,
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

        total_dur = sum(max(1.5, float(s.duration_sec)) for s in render_segments)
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

        peak_ram = max(peak_ram, read_rss_mb())
        logger.info(
            f"Render finished job={job_id} output={output_mp4.name} synthetic={not has_real_source} peak_ram={peak_ram:.2f}MB"
        )
        return RenderResult(
            video_path=output_mp4,
            width=self.settings.render_width,
            height=self.settings.render_height,
            duration_sec=total_dur,
            chunks_rendered=total_chunks,
            peak_ram_mb=peak_ram,
            has_audio=True,
            is_synthetic_preview=not has_real_source,
            selected_offsets=offsets,
        )
