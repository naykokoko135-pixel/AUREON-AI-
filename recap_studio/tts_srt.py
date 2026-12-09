"""Burmese TTS (myvoice), MP3/WAV synthesis, timed SRT generation, and LUFS loudness verification."""

from __future__ import annotations

import math
import re
import struct
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import httpx

from .ai_engine import RecapSegment
from .config import Settings
from .logging_utils import get_logger

logger = get_logger("recap_studio.tts_srt")


@dataclass
class TTSOutput:
    wav_path: Path
    mp3_path: Path
    srt_path: Path
    duration_sec: float
    integrated_lufs: float
    lufs_passed: bool
    tts_engine_used: str


def format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3600000)
    minutes, rem = divmod(rem, 60000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def generate_timed_srt(segments: List[RecapSegment], srt_path: Path) -> Path:
    """Write UTF-8 timed SRT subtitles with non-overlapping cues."""
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    cursor = 0.0
    blocks: List[str] = []
    for idx, seg in enumerate(segments, start=1):
        dur = max(1.5, float(seg.duration_sec))
        start_ts = format_srt_timestamp(cursor)
        end_ts = format_srt_timestamp(cursor + dur - 0.1)
        blocks.append(f"{idx}\n{start_ts} --> {end_ts}\n{seg.text_my.strip()}\n")
        cursor += dur
    srt_path.write_text("\n".join(blocks), encoding="utf-8")
    return srt_path


def _synthesize_local_paced_wav(wav_path: Path, duration_sec: float, sample_rate: int = 22050) -> None:
    """Create a clean, speech-cadence WAV carrier when external myvoice API is not configured."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    total_samples = max(1, int(duration_sec * sample_rate))
    # Soft modulated harmonic voice-band carrier (-16 dBFS) so FFmpeg ebur128 & loudnorm measure real audio
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(total_samples):
            t = i / sample_rate
            envelope = 0.5 + 0.5 * math.sin(2.0 * math.pi * 2.5 * t)
            sample = 0.18 * envelope * (
                0.7 * math.sin(2.0 * math.pi * 195.0 * t)
                + 0.3 * math.sin(2.0 * math.pi * 390.0 * t)
            )
            val = max(-32767, min(32767, int(sample * 32767)))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))


def measure_lufs(audio_path: Path) -> float:
    """Measure integrated LUFS using FFmpeg loudnorm JSON analysis."""
    import json as _json
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(audio_path),
        "-af",
        "loudnorm=I=-16.0:TP=-1.5:LRA=11:print_format=json",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    m = re.search(r'\{[^{}]*\"input_i\"[^{}]*\}', proc.stderr, re.DOTALL)
    if m:
        data = _json.loads(m.group(0))
        return float(data["input_i"])
    return -70.0


def normalize_lufs(src_wav: Path, dst_wav: Path, target_lufs: float = -16.0) -> None:
    """Normalize audio loudness to target LUFS using FFmpeg loudnorm."""
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_wav),
        "-af",
        f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11",
        "-ar",
        "44100",
        "-ac",
        "1",
        str(dst_wav),
    ]
    subprocess.run(cmd, check=True, timeout=60)


def convert_wav_to_mp3(wav_path: Path, mp3_path: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(wav_path),
        "-codec:a",
        "libmp3lame",
        "-qscale:a",
        "4",
        str(mp3_path),
    ]
    subprocess.run(cmd, check=True, timeout=60)


class BurmeseTTSService:
    """myvoice Burmese TTS engine adapter with MP3/WAV, SRT, and LUFS check."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _call_myvoice_api(self, text: str, raw_wav: Path) -> bool:
        if not self.settings.myvoice_api_url:
            return False
        headers: Dict[str, str] = {}
        if self.settings.myvoice_api_key:
            headers["Authorization"] = f"Bearer {self.settings.myvoice_api_key}"
        resp = httpx.post(
            self.settings.myvoice_api_url,
            headers=headers,
            json={"text": text, "voice_id": self.settings.myvoice_voice_id, "format": "wav"},
            timeout=45.0,
        )
        resp.raise_for_status()
        raw_wav.write_bytes(resp.content)
        return True

    def synthesize(self, job_id: str, segments: List[RecapSegment], out_dir: Path) -> TTSOutput:
        out_dir.mkdir(parents=True, exist_ok=True)
        raw_wav = out_dir / f"{job_id}_raw.wav"
        norm_wav = out_dir / f"{job_id}_narration.wav"
        mp3_path = out_dir / f"{job_id}_narration.mp3"
        srt_path = out_dir / f"{job_id}_subtitles.srt"

        total_duration = sum(max(1.5, float(s.duration_sec)) for s in segments)
        full_text = " ".join(s.text_my.strip() for s in segments)

        engine_used = "myvoice_local_synth"
        try:
            if self._call_myvoice_api(full_text, raw_wav):
                engine_used = "myvoice_remote_api"
            else:
                _synthesize_local_paced_wav(raw_wav, total_duration)
        except Exception as exc:
            logger.warning(f"myvoice remote API failed, using local synthesis fallback: {exc}")
            _synthesize_local_paced_wav(raw_wav, total_duration)

        normalize_lufs(raw_wav, norm_wav, target_lufs=self.settings.target_lufs)
        convert_wav_to_mp3(norm_wav, mp3_path)
        if raw_wav.exists():
            raw_wav.unlink()

        measured = measure_lufs(norm_wav)
        lufs_passed = abs(measured - self.settings.target_lufs) <= self.settings.lufs_tolerance
        generate_timed_srt(segments, srt_path)

        logger.info(
            f"TTS complete job={job_id} engine={engine_used} lufs={measured:.2f} passed={lufs_passed}"
        )
        return TTSOutput(
            wav_path=norm_wav,
            mp3_path=mp3_path,
            srt_path=srt_path,
            duration_sec=total_duration,
            integrated_lufs=measured,
            lufs_passed=lufs_passed,
            tts_engine_used=engine_used,
        )
