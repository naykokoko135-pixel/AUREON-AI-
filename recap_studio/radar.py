"""Automatic Discovery Radar for Myanmar Recap Studio.

- Supports: anime, 3d_animation, cartoon, donghua, international_movie
- Excludes Indian productions (Bollywood/Tollywood/Kollywood/regional Indian cinema)
- Distinguishes live_action vs animation to prevent misclassification
- SHA-256 duplicate detection on both raw files and canonical metadata
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .database import Database
from .logging_utils import get_logger

logger = get_logger("recap_studio.radar")

ALLOWED_CATEGORIES = {
    "anime",
    "3d_animation",
    "cartoon",
    "donghua",
    "international_movie",
}

INDIAN_ORIGIN_MARKERS = {
    "india",
    "in",
    "bollywood",
    "tollywood",
    "kollywood",
    "mollywood",
    "sandalwood",
    "hindi",
    "tamil",
    "telugu",
    "malayalam",
    "kannada",
    "marathi",
    "punjabi",
    "bengali",
    "bhojpuri",
}

ANIMATION_MARKERS = {
    "anime",
    "3d_animation",
    "3d animation",
    "cgi",
    "cartoon",
    "donghua",
    "animated",
    "animation",
    "stop-motion",
    "pixar",
    "ghibli",
    "ufotable",
    "mappa",
    "kyoto animation",
    "toei",
    "bilibili",
}

LIVE_ACTION_MARKERS = {
    "live-action",
    "live action",
    "live_action",
    "actor",
    "actress",
    "filmed",
    "cinematography",
    "starring",
    "hollywood",
    "k-drama",
    "kdrama",
    "j-drama",
    "thriller",
    "biopic",
}


@dataclass
class DiscoveryCandidate:
    title: str
    category: str
    origin_country: str
    language: str
    synopsis: str
    genres: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    source_url: str = ""
    duration_sec: int = 120
    explicit_format: Optional[str] = None
    file_path: Optional[Path] = None


def compute_file_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_canonical_sha256(title: str, origin_country: str, category: str) -> str:
    norm = "|".join([
        re.sub(r"\s+", " ", title.strip().lower()),
        origin_country.strip().lower(),
        category.strip().lower(),
    ])
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def is_indian_production(candidate: DiscoveryCandidate) -> bool:
    tokens = {
        candidate.origin_country.strip().lower(),
        candidate.language.strip().lower(),
        *(g.strip().lower() for g in candidate.genres),
        *(t.strip().lower() for t in candidate.tags),
    }
    text_blob = f"{candidate.title} {candidate.synopsis}".lower()
    if tokens & INDIAN_ORIGIN_MARKERS:
        return True
    for marker in ("bollywood", "tollywood", "kollywood", "indian movie", "hindi film", "tamil film", "telugu film"):
        if marker in text_blob:
            return True
    return False


def classify_media_format(candidate: DiscoveryCandidate) -> str:
    """Strictly distinguish animation from live_action."""
    if candidate.explicit_format in {"animation", "live_action"}:
        return candidate.explicit_format

    blob = " ".join([
        candidate.category,
        candidate.title,
        candidate.synopsis,
        " ".join(candidate.genres),
        " ".join(candidate.tags),
    ]).lower()

    has_live = any(m in blob for m in LIVE_ACTION_MARKERS)
    has_anim = any(m in blob for m in ANIMATION_MARKERS)

    if has_live and not has_anim:
        return "live_action"
    if candidate.category in {"anime", "3d_animation", "cartoon", "donghua"}:
        if has_live and "live-action" in blob:
            return "live_action"
        return "animation"
    if has_anim and not has_live:
        return "animation"
    return "live_action"


def validate_and_normalize_category(candidate: DiscoveryCandidate, media_format: str) -> Tuple[bool, str, str]:
    cat = candidate.category.strip().lower()
    if cat not in ALLOWED_CATEGORIES:
        return False, cat, f"Unsupported category: {cat}"
    if cat in {"anime", "3d_animation", "cartoon", "donghua"} and media_format == "live_action":
        return False, "international_movie", "Live-action content cannot be classified as animation"
    return True, cat, "ok"


class DiscoveryRadar:
    """Scans candidates, filters Indian/misclassified items, and deduplicates via SHA-256."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def default_free_catalog(self) -> List[DiscoveryCandidate]:
        """Curated sample catalog representing free metadata feeds (Anime, 3D, Cartoon, Donghua, Intl)."""
        return [
            DiscoveryCandidate(
                title="Skyward Lanterns",
                category="anime",
                origin_country="JP",
                language="ja",
                synopsis="A young courier in a floating archipelago discovers an ancient star-compass that guides lost airships home.",
                genres=["Adventure", "Fantasy", "Anime"],
                tags=["anime", "studio-original"],
                duration_sec=90,
            ),
            DiscoveryCandidate(
                title="Clockwork Sparrow",
                category="3d_animation",
                origin_country="FR",
                language="fr",
                synopsis="In a steampunk clocktower city, a miniature mechanical sparrow must repair the central pendulum before midnight.",
                genres=["3D Animation", "Family"],
                tags=["cgi", "3d_animation"],
                duration_sec=75,
            ),
            DiscoveryCandidate(
                title="Jade Sword Chronicles",
                category="donghua",
                origin_country="CN",
                language="zh",
                synopsis="A disciplined mountain apprentice masters wind-blade calligraphy to protect his village from shadow beasts.",
                genres=["Action", "Donghua"],
                tags=["donghua", "xianxia"],
                duration_sec=85,
            ),
            DiscoveryCandidate(
                title="Midnight Harbour",
                category="international_movie",
                origin_country="KR",
                language="ko",
                synopsis="A harbor master uncovers a smuggling ring operating under the cover of a dense winter fog.",
                genres=["Thriller", "Mystery"],
                tags=["live-action", "international"],
                duration_sec=95,
            ),
            DiscoveryCandidate(
                title="Mumbai Express Hero",
                category="international_movie",
                origin_country="IN",
                language="hi",
                synopsis="A Bollywood action hero races across Mumbai.",
                genres=["Action", "Bollywood"],
                tags=["indian", "live-action"],
                duration_sec=110,
            ),
        ]

    def process_candidate(self, candidate: DiscoveryCandidate) -> Dict[str, Any]:
        if is_indian_production(candidate):
            logger.info(f"Radar excluded Indian production: {candidate.title}")
            return {"accepted": False, "reason": "excluded_indian_production", "title": candidate.title}

        media_format = classify_media_format(candidate)
        ok, resolved_category, reason = validate_and_normalize_category(candidate, media_format)
        if not ok:
            logger.info(f"Radar rejected {candidate.title}: {reason}")
            return {
                "accepted": False,
                "reason": "misclassified_live_action_as_animation",
                "title": candidate.title,
                "detected_format": media_format,
            }

        sha256_hash = (
            compute_file_sha256(candidate.file_path)
            if candidate.file_path and candidate.file_path.exists()
            else compute_canonical_sha256(candidate.title, candidate.origin_country, resolved_category)
        )

        existing = self.db.get_media_by_sha256(sha256_hash)
        if existing:
            logger.info(f"Radar duplicate skipped (SHA-256={sha256_hash[:12]}): {candidate.title}")
            return {
                "accepted": False,
                "reason": "duplicate_sha256",
                "sha256_hash": sha256_hash,
                "existing_id": existing["id"],
                "title": candidate.title,
            }

        media_id = self.db.insert_media_item({
            "title": candidate.title,
            "category": resolved_category,
            "media_format": media_format,
            "origin_country": candidate.origin_country,
            "language": candidate.language,
            "source_url": candidate.source_url,
            "sha256_hash": sha256_hash,
            "synopsis": candidate.synopsis,
            "duration_sec": candidate.duration_sec,
            "metadata": {"genres": candidate.genres, "tags": candidate.tags},
        })
        logger.info(f"Radar accepted [{resolved_category}/{media_format}] {candidate.title} (id={media_id})")
        return {
            "accepted": True,
            "media_id": media_id,
            "title": candidate.title,
            "category": resolved_category,
            "media_format": media_format,
            "sha256_hash": sha256_hash,
        }

    def scan(self, candidates: Optional[List[DiscoveryCandidate]] = None) -> Dict[str, Any]:
        items = candidates if candidates is not None else self.default_free_catalog()
        results = [self.process_candidate(c) for c in items]
        accepted = [r for r in results if r["accepted"]]
        rejected = [r for r in results if not r["accepted"]]
        return {
            "scanned": len(items),
            "accepted_count": len(accepted),
            "rejected_count": len(rejected),
            "accepted": accepted,
            "rejected": rejected,
        }
