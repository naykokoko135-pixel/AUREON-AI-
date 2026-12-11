"""Burmese TTS (myvoice), audio validation, MP3/WAV synthesis, timed SRT generation, and LUFS verification."""

from __future__ import annotations

import json
import math
import re
import struct
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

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
    is_real_burmese_speech: bool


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


def _synthesize_non_speech_tone_fallback(wav_path: Path, duration_sec: float, sample_rate: int = 22050) -> None:
    """Non-speech pacing carrier used ONLY when no real Burmese TTS engine is configured."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    total_samples = max(1, int(duration_sec * sample_rate))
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


def validate_audio_stream(audio_path: Path) -> float:
    """Validate audio file has a real audio stream and non-zero duration via ffprobe."""
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=codec_type,duration",
            "-of", "json",
            str(audio_path),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    streams = json.loads(probe.stdout).get("streams", [])
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not audio_streams:
        raise RuntimeError(f"No audio stream found in {audio_path.name}")
    dur = float(audio_streams[0].get("duration") or 0.0)
    if dur <= 0.2:
        raise RuntimeError(f"Audio duration too short ({dur}s) in {audio_path.name}")
    return dur


def measure_lufs(audio_path: Path) -> float:
    """Measure integrated LUFS using FFmpeg loudnorm JSON analysis."""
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
    m = re.search(r'\{[^{}]*"input_i"[^{}]*\}', proc.stderr, re.DOTALL)
    if m:
        data = json.loads(m.group(0))
        return float(data["input_i"])
    return -70.0


def normalize_lufs(src_audio: Path, dst_wav: Path, target_lufs: float = -16.0) -> None:
    """Normalize audio loudness to target LUFS using FFmpeg loudnorm."""
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_audio),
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
    """Burmese TTS adapter: configured myvoice API, free Edge neural voice, then explicit tone fallback."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _call_myvoice_api(self, text: str, raw_audio: Path) -> bool:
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
        if len(resp.content) < 256:
            raise RuntimeError("myvoice API returned empty/invalid audio payload")
        raw_audio.write_bytes(resp.content)
        validate_audio_stream(raw_audio)
        return True

    def _call_edge_tts(self, segments: List[RecapSegment], raw_wav: Path, out_dir: Path, job_id: str) -> bool:
        """Synthesize genuine Burmese speech with Microsoft's online Edge neural voices."""
        if not self.settings.edge_tts_enabled:
            return False
        text = " ".join(segment.text_my.strip() for segment in segments if segment.text_my.strip())
        if not text:
            raise RuntimeError("No Burmese narration text supplied to Edge TTS")

        try:
            import edge_tts
        except ImportError as exc:
            raise RuntimeError("edge-tts dependency is not installed") from exc

        voice = self.settings.edge_tts_voice
        chunks: List[str] = []
        for sentence in re.split(r"(?<=[။.!?])\\s+", text):
            sentence = sentence.strip()
            if not sentence:
                continue
            while len(sentence) > 2000:
                split_at = sentence.rfind(" ", 0, 2000)
                if split_at < 500:
                    split_at = 2000
                chunks.append(sentence[:split_at].strip())
                sentence = sentence[split_at:].strip()
            if sentence:
                chunks.append(sentence)

        if not chunks:
            raise RuntimeError("No usable Burmese text for Edge TTS")

        part_paths = [out_dir / f"{job_id}_edge_{i:03d}.mp3" for i in range(len(chunks))]
        concat_path = out_dir / f"{job_id}_edge_concat.txt"
        combined_mp3 = out_dir / f"{job_id}_edge_combined.mp3"
        try:
            for text_chunk, part_path in zip(chunks, part_paths):
                edge_tts.Communicate(text_chunk, voice).save_sync(str(part_path))
                if not part_path.is_file() or part_path.stat().st_size < 256:
                    raise RuntimeError("Edge TTS returned an empty audio chunk")

            def quote_concat_path(path: Path) -> str:
                return path.resolve().as_posix().replace("'", "'\\''")

            concat_path.write_text(
                "".join(f"file '{quote_concat_path(path)}'\\n" for path in part_paths),
                encoding="utf-8",
            )
            subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat",
                 "-safe", "0", "-i", str(concat_path), "-c:a", "libmp3lame",
                 "-qscale:a", "4", str(combined_mp3)],
                check=True, timeout=180,
            )
            subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i",
                 str(combined_mp3), "-ar", "22050", "-ac", "1", str(raw_wav)],
                check=True, timeout=120,
            )
            validate_audio_stream(raw_wav)
            logger.info("Edge Burmese neural TTS synthesized voice=%s chunks=%d", voice, len(chunks))
            return True
        finally:
            for path in [*part_paths, concat_path, combined_mp3]:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass

    def synthesize(self, job_id: str, segments: List[RecapSegment], out_dir: Path) -> TTSOutput:
        out_dir.mkdir(parents=True, exist_ok=True)
        raw_wav = out_dir / f"{job_id}_raw.wav"
        norm_wav = out_dir / f"{job_id}_narration.wav"
        mp3_path = out_dir / f"{job_id}_narration.mp3"
        srt_path = out_dir / f"{job_id}_subtitles.srt"

        total_duration = sum(max(1.5, float(s.duration_sec)) for s in segments)
        full_text = " ".join(s.text_my.strip() for s in segments)

        engine_used = "non_speech_tone_fallback"
        is_real_speech = False

        provider_errors: List[str] = []
        try:
            if self._call_myvoice_api(full_text, raw_wav):
                engine_used = "myvoice_remote_api"
                is_real_speech = True
        except Exception as exc:
            provider_errors.append(f"myvoice: {exc}")
            logger.warning("myvoice remote API unavailable (%s)", exc)

        if not is_real_speech and self.settings.edge_tts_enabled:
            try:
                if self._call_edge_tts(segments, raw_wav, out_dir, job_id):
                    engine_used = f"edge_tts_{self.settings.edge_tts_voice}"
                    is_real_speech = True
            except Exception as exc:
                provider_errors.append(f"Edge TTS: {exc}")
                logger.warning("Burmese Edge TTS unavailable (%s)", exc)

        if not is_real_speech:
            if self.settings.require_real_speech:
                detail = "; ".join(provider_errors) or "no real Burmese TTS provider configured"
                raise RuntimeError(f"Real Burmese speech required; providers failed: {detail}")
            logger.warning(
                "Job %s: real Burmese TTS unavailable; using non_speech_tone_fallback (not real speech).",
                job_id,
            )
            _synthesize_non_speech_tone_fallback(raw_wav, total_duration)

        normalize_lufs(raw_wav, norm_wav, target_lufs=self.settings.target_lufs)
        convert_wav_to_mp3(norm_wav, mp3_path)
        if raw_wav.exists():
            raw_wav.unlink()

        actual_duration = validate_audio_stream(norm_wav)
        measured = measure_lufs(norm_wav)
        lufs_passed = abs(measured - self.settings.target_lufs) <= self.settings.lufs_tolerance
        if is_real_speech and measured < -45.0:
            raise RuntimeError(f"Burmese speech validation failed: output appears silent ({measured:.2f} LUFS)")

        generate_timed_srt(segments, srt_path)

        logger.info(
            f"TTS complete job={job_id} engine={engine_used} real_speech={is_real_speech} lufs={measured:.2f} passed={lufs_passed}"
        )
        return TTSOutput(
            wav_path=norm_wav,
            mp3_path=mp3_path,
            srt_path=srt_path,
            duration_sec=actual_duration,
            integrated_lufs=measured,
            lufs_passed=lufs_passed,
            tts_engine_used=engine_used,
            is_real_burmese_speech=is_real_speech,
        )
