"""True Semantic Clip Matching (replaces sequential timestamp assignment).

Matches each Burmese narration paragraph to the highest-scoring analyzed video scene
by character, action, location, plot event, and chronological continuity.
Never fills low-confidence gaps with random footage.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclass
class AnalyzedScene:
    scene_id: str
    start_sec: float
    end_sec: float
    characters: List[str] = field(default_factory=lambda: ["unknown"])
    actions: List[str] = field(default_factory=list)
    location: str = "unknown"
    dialogue_context: str = "unknown"
    plot_event: str = ""
    visual_description: str = ""


@dataclass
class NarrationBeat:
    narration_id: str
    scene_id: str
    chapter: str
    text_my: str
    match_keywords: List[str] = field(default_factory=list)
    duration_sec: float = 3.0


def _tokenize(text: str) -> Set[str]:
    return set(re.findall(r"[a-z0-9\u1000-\u109F]{2,}", (text or "").lower()))


def score_scene_match(
    narration: NarrationBeat,
    scene: AnalyzedScene,
    last_matched_start: float,
    used_scene_counts: Dict[str, int],
) -> Tuple[float, str]:
    """Compute semantic relevance score in [0.0, 1.0] and human-readable reason."""
    reasons: List[str] = []
    score = 0.0

    # 1. Explicit scene_id link from grounded story generation
    if narration.scene_id and narration.scene_id == scene.scene_id:
        score += 0.35
        reasons.append(f"scene_id={scene.scene_id}")

    # 2. Keyword / character / action / location / plot overlap
    nar_tokens = _tokenize(
        f"{narration.chapter} {narration.text_my} {' '.join(narration.match_keywords)}"
    )
    scene_tokens = _tokenize(
        f"{' '.join(scene.characters)} {' '.join(scene.actions)} {scene.location} {scene.dialogue_context} {scene.plot_event} {scene.visual_description}"
    )

    if nar_tokens and scene_tokens:
        overlap = nar_tokens & scene_tokens
        if overlap:
            lexical_score = min(0.50, 0.18 * len(overlap))
            score += lexical_score
            reasons.append(f"overlap={sorted(overlap)[:4]}")

    # 3. Chronological continuity bonus (mild preference for forward progression)
    if scene.start_sec >= last_matched_start:
        score += 0.10
        reasons.append("chronological")
    else:
        score -= 0.05

    # 4. Penalize repeating the exact same scene_id excessively
    repeats = used_scene_counts.get(scene.scene_id, 0)
    if repeats > 0:
        penalty = min(0.45, 0.25 * repeats)
        score -= penalty
        reasons.append(f"repeat_penalty=-{penalty:.2f}")

    final_score = round(max(0.0, min(1.0, score)), 3)
    return final_score, ", ".join(reasons) if reasons else "no_semantic_match"


def semantic_match_clips(
    narrations: List[NarrationBeat],
    analyzed_scenes: List[AnalyzedScene],
    source_video_id: int | str,
    source_sha256: str,
    source_duration_sec: float,
    min_confidence: float = 0.35,
) -> Tuple[List[Dict[str, Any]], float, List[str]]:
    """Match each narration beat to the best analyzed scene within source_duration_sec.

    Returns: (matched_provenance_list, avg_confidence, low_confidence_reasons)
    """
    if source_duration_sec <= 0.5:
        raise RuntimeError("SOURCE_VIDEO_UNAVAILABLE: Source video duration must be > 0.5s.")

    # Reject any scene whose timestamps exceed source_duration_sec
    valid_scenes: List[AnalyzedScene] = []
    rejected_notes: List[str] = []
    for sc in analyzed_scenes:
        if sc.start_sec < 0.0 or sc.end_sec > source_duration_sec + 0.05 or sc.end_sec <= sc.start_sec:
            rejected_notes.append(
                f"Rejected out-of-bounds scene {sc.scene_id} ({sc.start_sec}-{sc.end_sec}s > {source_duration_sec:.2f}s)"
            )
            continue
        valid_scenes.append(sc)

    if not valid_scenes:
        raise RuntimeError(
            "CLIP_MATCH_FAILED: No valid analyzed scenes within source video duration. "
            + "; ".join(rejected_notes)
        )

    provenance: List[Dict[str, Any]] = []
    used_counts: Dict[str, int] = {}
    last_start = 0.0
    low_conf_reasons: List[str] = list(rejected_notes)

    for idx, nar in enumerate(narrations):
        best_scene: Optional[AnalyzedScene] = None
        best_score = -1.0
        best_reason = ""

        for sc in valid_scenes:
            sc_score, sc_reason = score_scene_match(nar, sc, last_start, used_counts)
            if sc_score > best_score:
                best_score = sc_score
                best_scene = sc
                best_reason = sc_reason

        if best_scene is None or best_score < min_confidence:
            low_conf_reasons.append(
                f"Low confidence ({best_score:.2f} < {min_confidence:.2f}) for {nar.narration_id}: {best_reason}"
            )
            continue

        start_sec = round(max(0.0, best_scene.start_sec), 2)
        end_sec = round(min(source_duration_sec, best_scene.end_sec), 2)
        dur_sec = round(end_sec - start_sec, 2)
        if dur_sec < 0.8:
            low_conf_reasons.append(f"Matched scene {best_scene.scene_id} too short ({dur_sec}s)")
            continue

        used_counts[best_scene.scene_id] = used_counts.get(best_scene.scene_id, 0) + 1
        last_start = start_sec
        provenance.append({
            "segment_index": idx,
            "narration_id": nar.narration_id,
            "scene_id": best_scene.scene_id,
            "chapter": nar.chapter,
            "source_video_id": source_video_id,
            "source_sha256": source_sha256,
            "source_start_sec": start_sec,
            "source_end_sec": end_sec,
            "duration_sec": dur_sec,
            "relevance_score": best_score,
            "reason": best_reason,
        })

    if not provenance or len(provenance) < len(narrations):
        avg = round(sum(p["relevance_score"] for p in provenance) / max(1, len(narrations)), 3)
        return provenance, avg, low_conf_reasons

    avg_conf = round(sum(p["relevance_score"] for p in provenance) / len(provenance), 3)
    return provenance, avg_conf, low_conf_reasons
