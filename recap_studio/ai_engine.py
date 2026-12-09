"""AI Story Understanding with Free-Tier Provider Failover & Hallucination Checks.

Failover order: Gemini -> DeepSeek -> Groq -> HuggingFace -> Offline Grounded Fallback.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from .config import Settings
from .logging_utils import get_logger

logger = get_logger("recap_studio.ai")

PROVIDER_ORDER = ["gemini", "deepseek", "groq", "huggingface"]


@dataclass
class RecapSegment:
    chapter: str
    text_my: str
    scene_cue: str
    duration_sec: float


@dataclass
class StoryRecapResult:
    provider: str
    failover_chain: List[str]
    burmese_script: str
    segments: List[RecapSegment]
    hallucination_score: float
    hallucination_passed: bool
    hallucination_notes: List[str]


def build_grounded_prompt(title: str, category: str, synopsis: str) -> str:
    return (
        "You are a Burmese movie/animation recap writer. Write a concise, engaging Burmese (Myanmar) recap "
        "STRICTLY grounded in the provided title, category, and synopsis. Do NOT invent new characters, places, "
        "or endings that are not supported by the source.\n"
        f"Title: {title}\n"
        f"Category: {category}\n"
        f"Source Synopsis: {synopsis}\n"
        "Return JSON with keys: segments (list of {chapter, text_my, scene_cue, duration_sec})."
    )


def evaluate_hallucination(source_text: str, generated_text: str, title: str) -> Tuple[float, bool, List[str]]:
    """Verify generated recap against source facts and detect unsupported proper-noun/numeric hallucinations."""
    notes: List[str] = []
    if not generated_text.strip():
        return 0.0, False, ["Empty generated script"]

    source_lower = f"{title} {source_text}".lower()
    # Extract capitalized Latin tokens (proper nouns) and numbers in generated output
    gen_caps = set(re.findall(r"\b[A-Z][a-z]{2,}\b", generated_text))
    src_caps = set(re.findall(r"\b[A-Z][a-z]{2,}\b", f"{title} {source_text}"))

    # Allow standard Burmese/English recap terms
    whitelist = {"Myanmar", "Recap", "Studio", "Chapter", "Outro"}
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
        notes.append("Grounded in source synopsis with Myanmar script verified")
    return score, passed, notes


class AIStoryEngine:
    """Multi-provider AI story understanding with automatic failover."""

    def __init__(
        self,
        settings: Settings,
        transport_override: Optional[Dict[str, Callable[[str], str]]] = None,
    ) -> None:
        self.settings = settings
        self.transport_override = transport_override or {}

    def _call_gemini(self, prompt: str) -> str:
        if "gemini" in self.transport_override:
            return self.transport_override["gemini"](prompt)
        if not self.settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY not configured")
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.0-flash:generateContent?key={self.settings.gemini_api_key}"
        )
        payload = {"contents": [{"parts": [{"text": prompt}]}]}
        resp = httpx.post(url, json=payload, timeout=30.0)
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]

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

    def _offline_grounded_fallback(self, title: str, category: str, synopsis: str) -> List[RecapSegment]:
        """Deterministic grounded Burmese recap when no remote provider key is available."""
        return [
            RecapSegment(
                chapter="အဖွင့်မိတ်ဆက်",
                text_my=f"ဒီနေ့တင်ဆက်ပေးမှာကတော့ {title} ({category}) ဇာတ်လမ်းအကျဉ်းပဲ ဖြစ်ပါတယ်။",
                scene_cue="opening_title_card",
                duration_sec=4.0,
            ),
            RecapSegment(
                chapter="အဓိကဇာတ်ကြောင်း",
                text_my=f"ဇာတ်လမ်းအကျဉ်းအရ {title} ထဲမှာ အဓိကအဖြစ်အပျက်ကို စိတ်ဝင်စားဖွယ် တွေ့မြင်ရမှာပါ။ ({synopsis[:110]})",
                scene_cue="main_story_beat",
                duration_sec=5.0,
            ),
            RecapSegment(
                chapter="နိဂုံးချုပ်",
                text_my=f"{title} ဇာတ်လမ်းအကျဉ်းကို ကြည့်ရှုအားပေးတဲ့အတွက် ကျေးဇူးတင်ပါတယ်။",
                scene_cue="outro_card",
                duration_sec=3.0,
            ),
        ]

    def _parse_segments(self, raw_text: str, title: str, category: str, synopsis: str) -> List[RecapSegment]:
        try:
            match = re.search(r"\{.*\}", raw_text, re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                segs = parsed.get("segments", [])
                if segs:
                    return [
                        RecapSegment(
                            chapter=str(s.get("chapter", "အပိုင်း")),
                            text_my=str(s.get("text_my", "")),
                            scene_cue=str(s.get("scene_cue", "scene")),
                            duration_sec=float(s.get("duration_sec", 4.0)),
                        )
                        for s in segs
                        if str(s.get("text_my", "")).strip()
                    ]
        except Exception:
            pass

        if re.search(r"[\u1000-\u109F]", raw_text):
            lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
            return [
                RecapSegment(
                    chapter=f"အပိုင်း {idx + 1}",
                    text_my=ln,
                    scene_cue=f"beat_{idx + 1}",
                    duration_sec=4.0,
                )
                for idx, ln in enumerate(lines[:5])
            ]
        return self._offline_grounded_fallback(title, category, synopsis)

    def generate_recap(self, title: str, category: str, synopsis: str) -> StoryRecapResult:
        prompt = build_grounded_prompt(title, category, synopsis)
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
                segments = self._parse_segments(raw, title, category, synopsis)
                chosen_provider = provider
                logger.info(f"AI recap generated using provider={provider}")
                break
            except Exception as exc:
                logger.warning(f"AI provider {provider} failed: {exc}")

        if not segments:
            segments = self._offline_grounded_fallback(title, category, synopsis)
            attempted.append(chosen_provider)

        full_script = "\n".join(seg.text_my for seg in segments)
        score, passed, notes = evaluate_hallucination(synopsis, full_script, title)
        return StoryRecapResult(
            provider=chosen_provider,
            failover_chain=attempted,
            burmese_script=full_script,
            segments=segments,
            hallucination_score=score,
            hallucination_passed=passed,
            hallucination_notes=notes,
        )
