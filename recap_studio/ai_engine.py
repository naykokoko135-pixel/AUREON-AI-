"""Real Gemini Video Understanding, Scene-Grounded Burmese Script Generation & Failover."""

from __future__ import annotations

import base64
import json
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from .clip_matcher import AnalyzedScene, NarrationBeat
from .config import Settings
from .logging_utils import get_logger

logger = get_logger("recap_studio.ai")

PROVIDER_ORDER = ["gemini", "deepseek", "groq", "huggingface"]


class VisionUnavailableError(RuntimeError):
    """Raised when no Vision-capable provider is available."""


@dataclass
class RecapSegment:
    chapter: str
    text_my: str
    scene_cue: str
    duration_sec: float
    scene_id: str = ""
    narration_id: str = ""
    match_keywords: Tuple[str, ...] = ()


@dataclass
class StoryRecapResult:
    provider: str
    failover_chain: List[str]
    burmese_script: str
    segments: List[RecapSegment]
    hallucination_score: float
    hallucination_passed: bool
    hallucination_notes: List[str]


@dataclass
class VideoAnalysisResult:
    vision_provider: str
    scenes: List[AnalyzedScene]
    frames_sampled: int


def extract_timestamped_frames(
    video_path: Path,
    work_dir: Path,
    source_duration_sec: float,
    max_frames: int = 8,
) -> List[Tuple[float, Path]]:
    """Extract evenly-spaced JPEG frame samples with timestamps for Gemini Vision analysis ONLY."""
    work_dir.mkdir(parents=True, exist_ok=True)
    frames: List[Tuple[float, Path]] = []
    n = max(2, min(max_frames, int(max(2, source_duration_sec))))
    for idx in range(n):
        ts = round(min(max(0.1, source_duration_sec - 0.2), (source_duration_sec * idx) / max(1, n - 1)), 2)
        if idx == n - 1:
            ts = round(max(0.1, source_duration_sec - 0.3), 2)
        frame_path = work_dir / f"analysis_frame_{idx:03d}_{ts:.2f}s.jpg"
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-ss", f"{ts:.2f}",
                "-i", str(video_path),
                "-frames:v", "1",
                "-vf", "scale=640:-2",
                "-q:v", "5",
                str(frame_path),
            ],
            check=True,
            timeout=30,
        )
        if frame_path.exists() and frame_path.stat().st_size > 0:
            frames.append((ts, frame_path))
    return frames


def build_vision_prompt(title: str, source_duration_sec: float, frame_timestamps: List[float]) -> str:
    ts_str = ", ".join(f"{t:.2f}s" for t in frame_timestamps)
    return (
        "You are analyzing a real video file for Myanmar Recap Studio.\n"
        f"Title: {title}\n"
        f"Total Source Duration: {source_duration_sec:.2f} seconds\n"
        f"Sampled Frame Timestamps: [{ts_str}]\n\n"
        "STRICT RULES:\n"
        "1. Describe ONLY what is visibly present in the video/frames.\n"
        "2. Do NOT invent unseen characters, dialogue, plot twists, or endings.\n"
        "3. If any field (characters, location, dialogue_context) is uncertain, set it to 'unknown'.\n"
        "4. All start_sec and end_sec MUST be within [0.0, "
        f"{source_duration_sec:.2f}] with end_sec > start_sec.\n"
        "Return ONLY valid JSON: "
        '{"scenes": [{"scene_id": "scene_1", "start_sec": 0.0, "end_sec": 4.0, '
        '"characters": ["unknown"], "actions": ["..."], "location": "unknown", '
        '"dialogue_context": "unknown", "plot_event": "...", "visual_description": "..."}]}'
    )


def build_scene_grounded_script_prompt(
    title: str,
    category: str,
    synopsis: str,
    scenes: List[AnalyzedScene],
) -> str:
    scenes_json = json.dumps(
        [
            {
                "scene_id": s.scene_id,
                "start_sec": s.start_sec,
                "end_sec": s.end_sec,
                "characters": s.characters,
                "actions": s.actions,
                "location": s.location,
                "plot_event": s.plot_event,
                "visual_description": s.visual_description,
            }
            for s in scenes
        ],
        ensure_ascii=False,
    )
    return (
        "You are a Burmese movie/animation recap scriptwriter.\n"
        "Write a chronological Burmese (Myanmar) recap strictly grounded in the analyzed scenes below.\n"
        "Every narration paragraph MUST reference one exact scene_id from the analyzed scenes.\n"
        "Do NOT invent events, characters, dialogue, or endings not present in the scenes or synopsis.\n"
        f"Title: {title}\n"
        f"Category: {category}\n"
        f"Synopsis: {synopsis}\n"
        f"Analyzed Scenes: {scenes_json}\n"
        "Return ONLY valid JSON: "
        '{"segments": [{"narration_id": "nar_1", "scene_id": "scene_1", "chapter": "...", '
        '"text_my": "...", "match_keywords": ["..."], "duration_sec": 3.5}]}'
    )


def evaluate_hallucination(source_text: str, generated_text: str, title: str) -> Tuple[float, bool, List[str]]:
    """Verify generated recap against source facts and detect unsupported proper-noun/numeric hallucinations."""
    notes: List[str] = []
    if not generated_text.strip():
        return 0.0, False, ["Empty generated script"]

    source_lower = f"{title} {source_text}".lower()
    gen_caps = set(re.findall(r"\b[A-Z][a-z]{2,}\b", generated_text))
    src_caps = set(re.findall(r"\b[A-Z][a-z]{2,}\b", f"{title} {source_text}"))

    whitelist = {"Myanmar", "Recap", "Studio", "Chapter", "Outro", "Scene"}
    ungrounded_caps = [w for w in gen_caps if w not in src_caps and w not in whitelist and w.lower() not in source_lower]

    gen_nums = set(re.findall(r"\b\d+\b", generated_text))
    src_nums = set(re.findall(r"\b\d+\b", source_text))
    ungrounded_nums = [n for n in gen_nums if n not in src_nums and int(n) > 10]

    penalty = 0.0
    if ungrounded_caps:
        penalty += min(0.5, 0.15 * len(ungrounded_caps))
        notes.append(f"Ungrounded entities detected: {', '.join(sorted(ungrounded_caps))}")
    if ungrounded_nums:
        penalty += min(0.3, 0.1 * len(ungrounded_nums))
        notes.append(f"Ungrounded numbers detected: {', '.join(sorted(ungrounded_nums))}")

    has_myanmar = bool(re.search(r"[\u1000-\u109F]", generated_text))
    if not has_myanmar:
        penalty += 0.4
        notes.append("No Myanmar script characters detected")

    score = round(max(0.0, 1.0 - penalty), 3)
    passed = score >= 0.70 and has_myanmar
    if passed and not notes:
        notes.append("Grounded in analyzed scenes and source synopsis with Myanmar script verified")
    return score, passed, notes


class AIStoryEngine:
    """Real Gemini Video Understanding + Multi-Provider Text Failover."""

    def __init__(
        self,
        settings: Settings,
        transport_override: Optional[Dict[str, Callable[[str], str]]] = None,
        vision_override: Optional[Callable[[Path, List[Tuple[float, Path]], str], str]] = None,
    ) -> None:
        self.settings = settings
        self.transport_override = transport_override or {}
        self.vision_override = vision_override

    def _call_gemini_vision(
        self,
        video_path: Path,
        frames: List[Tuple[float, Path]],
        prompt: str,
    ) -> str:
        if self.vision_override is not None:
            return self.vision_override(video_path, frames, prompt)
        if not self.settings.gemini_api_key:
            raise VisionUnavailableError("GEMINI_API_KEY not configured for Gemini Video Vision")

        parts: List[Dict[str, Any]] = [{"text": prompt}]
        for ts, fpath in frames:
            b64 = base64.b64encode(fpath.read_bytes()).decode("ascii")
            parts.append({"text": f"[Frame at {ts:.2f}s]"})
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": b64}})

        url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent"
        headers = {"x-goog-api-key": self.settings.gemini_api_key, "Content-Type": "application/json"}
        retryable_statuses = {408, 429, 500, 502, 503, 504}
        max_attempts = 5
        last_exc: Optional[Exception] = None

        for attempt in range(1, max_attempts + 1):
            try:
                resp = httpx.post(
                    url,
                    headers=headers,
                    json={"contents": [{"parts": parts}]},
                    timeout=60.0,
                )
                if resp.status_code in retryable_statuses:
                    raise httpx.HTTPStatusError(
                        f"Transient Gemini Vision HTTP {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                return resp.json()["candidates"][0]["content"]["parts"][0]["text"]

            except httpx.HTTPStatusError as exc:
                last_exc = exc
                status = exc.response.status_code
                if status not in retryable_statuses or attempt == max_attempts:
                    body = (exc.response.text or "")[:1200]
                    logger.error(f"Gemini Vision terminal HTTP {status}: {body}")
                    raise

                delay: Optional[float] = None
                retry_after = exc.response.headers.get("Retry-After")
                if retry_after:
                    try:
                        delay = float(retry_after)
                    except (TypeError, ValueError):
                        delay = None

                if delay is None:
                    try:
                        payload = exc.response.json()
                        for detail in payload.get("error", {}).get("details", []):
                            raw_delay = detail.get("retryDelay")
                            if isinstance(raw_delay, str) and raw_delay.endswith("s"):
                                delay = float(raw_delay[:-1])
                                break
                    except (ValueError, TypeError, AttributeError):
                        delay = None

                if delay is None:
                    delay = float(2 ** (attempt - 1))
                delay = min(60.0, max(1.0, delay))
                logger.warning(
                    f"Gemini Vision transient HTTP {status}; retry "
                    f"{attempt}/{max_attempts} after {delay:.1f}s"
                )
                time.sleep(delay)

            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt == max_attempts:
                    raise
                delay = min(30.0, float(2 ** (attempt - 1)))
                logger.warning(
                    f"Gemini Vision transport failure; retry "
                    f"{attempt}/{max_attempts} after {delay:.1f}s: "
                    f"{type(exc).__name__}"
                )
                time.sleep(delay)

        raise RuntimeError(f"Gemini Vision failed after retries: {last_exc}")

    def _parse_scenes_json(self, raw_text: str, source_duration_sec: float) -> List[AnalyzedScene]:
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not match:
            raise ValueError("Malformed JSON from Vision model")
        parsed = json.loads(match.group(0))
        raw_scenes = parsed.get("scenes") or []
        if not raw_scenes:
            raise ValueError("Vision model returned empty scenes list")

        scenes: List[AnalyzedScene] = []
        for idx, s in enumerate(raw_scenes, start=1):
            start = max(0.0, float(s.get("start_sec", 0.0)))
            end = min(source_duration_sec, float(s.get("end_sec", start + 2.0)))
            if end <= start:
                continue
            scenes.append(
                AnalyzedScene(
                    scene_id=str(s.get("scene_id") or f"scene_{idx}"),
                    start_sec=round(start, 2),
                    end_sec=round(end, 2),
                    characters=[str(c) for c in (s.get("characters") or ["unknown"])],
                    actions=[str(a) for a in (s.get("actions") or [])],
                    location=str(s.get("location") or "unknown"),
                    dialogue_context=str(s.get("dialogue_context") or "unknown"),
                    plot_event=str(s.get("plot_event") or ""),
                    visual_description=str(s.get("visual_description") or ""),
                )
            )
        if not scenes:
            raise ValueError("No valid bounded scenes parsed from Vision output")
        return scenes

    def _local_ffprobe_scene_scan(
        self,
        title: str,
        synopsis: str,
        source_duration_sec: float,
    ) -> List[AnalyzedScene]:
        """Structural scene segmentation fallback ONLY when require_vision=False (non-Vision mode)."""
        n = 3 if source_duration_sec >= 4.5 else 1
        step = round(source_duration_sec / n, 2)
        scenes: List[AnalyzedScene] = []
        words = re.findall(r"[A-Za-z0-9]{3,}", f"{title} {synopsis}")
        for idx in range(n):
            start = round(idx * step, 2)
            end = round(min(source_duration_sec, (idx + 1) * step), 2)
            scenes.append(
                AnalyzedScene(
                    scene_id=f"scene_{idx + 1}",
                    start_sec=start,
                    end_sec=end,
                    characters=["unknown"],
                    actions=[f"segment_{idx + 1}_motion"],
                    location="unknown",
                    dialogue_context="unknown",
                    plot_event=f"{title} beat {idx + 1}",
                    visual_description=" ".join(words[:6]) if words else title,
                )
            )
        return scenes

    def analyze_video_scenes(
        self,
        video_path: Path,
        title: str,
        synopsis: str,
        source_duration_sec: float,
        work_dir: Path,
        max_frames: int = 8,
    ) -> VideoAnalysisResult:
        """Analyze real video frames with Gemini Vision (never fakes Vision with text-only LLMs)."""
        frames = extract_timestamped_frames(video_path, work_dir, source_duration_sec, max_frames=max_frames)
        prompt = build_vision_prompt(title, source_duration_sec, [ts for ts, _ in frames])

        try:
            raw = self._call_gemini_vision(video_path, frames, prompt)
            scenes = self._parse_scenes_json(raw, source_duration_sec)
            logger.info(f"Gemini Vision analyzed {len(scenes)} scenes from {len(frames)} frames")
            return VideoAnalysisResult(
                vision_provider="gemini_vision",
                scenes=scenes,
                frames_sampled=len(frames),
            )
        except VisionUnavailableError:
            if getattr(self.settings, "require_vision", False):
                raise
            logger.warning("Gemini Vision unavailable; using structural local_ffprobe_scene_scan (require_vision=False)")
            scenes = self._local_ffprobe_scene_scan(title, synopsis, source_duration_sec)
            return VideoAnalysisResult(
                vision_provider="local_ffprobe_scene_scan",
                scenes=scenes,
                frames_sampled=len(frames),
            )

    def _call_gemini(self, prompt: str) -> str:
        if "gemini" in self.transport_override:
            return self.transport_override["gemini"](prompt)
        if not self.settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY not configured")
        url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent"
        headers = {"x-goog-api-key": self.settings.gemini_api_key, "Content-Type": "application/json"}
        last_exc: Optional[Exception] = None
        retryable_statuses = {408, 429, 500, 502, 503, 504}
        max_attempts = 5
        for attempt in range(1, max_attempts + 1):
            try:
                resp = httpx.post(
                    url,
                    headers=headers,
                    json={"contents": [{"parts": [{"text": prompt}]}]},
                    timeout=60.0,
                )
                if resp.status_code in retryable_statuses:
                    raise httpx.HTTPStatusError(
                        f"Transient Gemini text HTTP {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                return resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                status = exc.response.status_code
                if status not in retryable_statuses or attempt == max_attempts:
                    body = (exc.response.text or "")[:1200]
                    logger.error(f"Gemini text terminal HTTP {status}: {body}")
                    raise
                # Respect Google's Retry-After header or google.rpc.RetryInfo.retryDelay.
                delay: Optional[float] = None
                retry_after = exc.response.headers.get("Retry-After")
                if retry_after:
                    try:
                        delay = float(retry_after)
                    except (TypeError, ValueError):
                        delay = None
                if delay is None:
                    try:
                        payload = exc.response.json()
                        for detail in payload.get("error", {}).get("details", []):
                            raw_delay = detail.get("retryDelay")
                            if isinstance(raw_delay, str) and raw_delay.endswith("s"):
                                delay = float(raw_delay[:-1])
                                break
                    except (ValueError, TypeError, AttributeError):
                        delay = None
                if delay is None:
                    delay = float(2 ** (attempt - 1))
                delay = min(60.0, max(1.0, delay))
                logger.warning(
                    f"Gemini text transient HTTP {status}; retry {attempt}/{max_attempts} "
                    f"after {delay:.1f}s"
                )
                time.sleep(delay)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt == max_attempts:
                    raise
                delay = min(30.0, float(2 ** (attempt - 1)))
                logger.warning(
                    f"Gemini text transport failure; retry {attempt}/{max_attempts} "
                    f"after {delay:.1f}s: {type(exc).__name__}"
                )
                time.sleep(delay)
        raise RuntimeError(f"Gemini text failed after retries: {last_exc}")

    def _call_deepseek(self, prompt: str) -> str:
        if "deepseek" in self.transport_override:
            return self.transport_override["deepseek"](prompt)
        if not self.settings.deepseek_api_key:
            raise RuntimeError("DEEPSEEK_API_KEY not configured")
        resp = httpx.post(
            "https://api.deepseek.com/chat/completions",
            headers={"Authorization": f"Bearer {self.settings.deepseek_api_key}"},
            json={
                "model": "deepseek-chat",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    def _call_groq(self, prompt: str) -> str:
        if "groq" in self.transport_override:
            return self.transport_override["groq"](prompt)
        if not self.settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY not configured")
        resp = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.settings.groq_api_key}"},
            json={
                "model": "llama-3.1-8b-instant",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    def _call_huggingface(self, prompt: str) -> str:
        if "huggingface" in self.transport_override:
            return self.transport_override["huggingface"](prompt)
        if not self.settings.huggingface_api_key:
            raise RuntimeError("HUGGINGFACE_API_KEY not configured")
        resp = httpx.post(
            "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.3",
            headers={"Authorization": f"Bearer {self.settings.huggingface_api_key}"},
            json={"inputs": prompt},
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, list) and data:
            return data[0].get("generated_text", "")
        return str(data)

    def _offline_scene_grounded_script(
        self,
        title: str,
        category: str,
        synopsis: str,
        scenes: List[AnalyzedScene],
    ) -> List[RecapSegment]:
        segments: List[RecapSegment] = []
        for idx, sc in enumerate(scenes, start=1):
            dur = round(max(1.5, sc.end_sec - sc.start_sec), 2)
            kws = tuple(
                [sc.location] + sc.actions + re.findall(r"[A-Za-z0-9]{3,}", sc.plot_event)[:4]
            )
            segments.append(
                RecapSegment(
                    chapter=f"အပိုင်း {idx}",
                    text_my=f"{title} ({category}) ရဲ့ {sc.scene_id} မှာ {sc.plot_event or synopsis[:60]} ကို တွေ့မြင်ရပါတယ်။",
                    scene_cue=sc.scene_id,
                    duration_sec=dur,
                    scene_id=sc.scene_id,
                    narration_id=f"nar_{idx}",
                    match_keywords=kws,
                )
            )
        return segments

    def _parse_segments(
        self,
        raw_text: str,
        title: str,
        category: str,
        synopsis: str,
        scenes: List[AnalyzedScene],
    ) -> List[RecapSegment]:
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
            segs = parsed.get("segments") or []
            if segs:
                return [
                    RecapSegment(
                        chapter=str(s.get("chapter", f"အပိုင်း {i + 1}")),
                        text_my=str(s.get("text_my", "")),
                        scene_cue=str(s.get("scene_id") or s.get("scene_cue") or f"scene_{i + 1}"),
                        duration_sec=float(s.get("duration_sec", 3.5)),
                        scene_id=str(s.get("scene_id") or ""),
                        narration_id=str(s.get("narration_id") or f"nar_{i + 1}"),
                        match_keywords=tuple(str(k) for k in (s.get("match_keywords") or [])),
                    )
                    for i, s in enumerate(segs)
                    if str(s.get("text_my", "")).strip()
                ]
        return self._offline_scene_grounded_script(title, category, synopsis, scenes)

    def generate_recap(
        self,
        title: str,
        category: str,
        synopsis: str,
        scenes: Optional[List[AnalyzedScene]] = None,
    ) -> StoryRecapResult:
        active_scenes = scenes or self._local_ffprobe_scene_scan(title, synopsis, 9.0)
        prompt = build_scene_grounded_script_prompt(title, category, synopsis, active_scenes)
        callers = {
            "gemini": self._call_gemini,
            "deepseek": self._call_deepseek,
            "groq": self._call_groq,
            "huggingface": self._call_huggingface,
        }

        attempted: List[str] = []
        chosen_provider = "offline_grounded_fallback"
        segments: List[RecapSegment] = []

        for provider in PROVIDER_ORDER:
            attempted.append(provider)
            try:
                raw = callers[provider](prompt)
                segments = self._parse_segments(raw, title, category, synopsis, active_scenes)
                chosen_provider = provider
                logger.info(f"AI recap script generated using provider={provider}")
                break
            except Exception as exc:
                logger.warning(f"AI text provider {provider} failed: {type(exc).__name__}")

        if not segments:
            segments = self._offline_scene_grounded_script(title, category, synopsis, active_scenes)
            attempted.append(chosen_provider)

        scene_context = " ".join(
            f"{s.plot_event} {s.visual_description} {' '.join(s.characters)} {s.location}"
            for s in active_scenes
        )
        full_script = "\n".join(seg.text_my for seg in segments)
        score, passed, notes = evaluate_hallucination(f"{synopsis} {scene_context}", full_script, title)
        return StoryRecapResult(
            provider=chosen_provider,
            failover_chain=attempted,
            burmese_script=full_script,
            segments=segments,
            hallucination_score=score,
            hallucination_passed=passed,
            hallucination_notes=notes,
        )
