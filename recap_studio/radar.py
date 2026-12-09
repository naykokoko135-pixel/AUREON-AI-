"""Automatic Discovery Radar for Myanmar Recap Studio.

Real metadata source integrations (no credit card required):
- AniList GraphQL API (https://graphql.anilist.co) for Anime & Donghua
- Jikan REST v4 API (https://api.jikan.moe/v4/anime) for Anime
- TVMaze REST API (https://api.tvmaze.com/shows) for Cartoon, 3D Animation & International Series/Movies

Filtering & Deduplication:
- Supports: anime, 3d_animation, cartoon, donghua, international_movie
- Excludes Indian productions (Bollywood/Tollywood/Kollywood/regional Indian cinema)
- Distinguishes live_action vs animation to prevent misclassification
- SHA-256 duplicate detection on both uploaded files and canonical metadata
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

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


def _strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text or "").strip()


class RealMetadataFetcher:
    """Fetches real metadata from free public APIs (AniList, Jikan, TVMaze)."""

    def __init__(self, timeout_sec: float = 15.0, http_client: Optional[Any] = None) -> None:
        self.timeout_sec = timeout_sec
        self.http_client = http_client

    def _post_json(self, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self.http_client is not None:
            return self.http_client.post_json(url, payload)
        resp = httpx.post(url, json=payload, timeout=self.timeout_sec)
        resp.raise_for_status()
        return resp.json()

    def _get_json(self, url: str) -> Any:
        if self.http_client is not None:
            return self.http_client.get_json(url)
        resp = httpx.get(url, timeout=self.timeout_sec)
        resp.raise_for_status()
        return resp.json()

    def fetch_anilist(self, limit: int = 8) -> List[DiscoveryCandidate]:
        query = """
        query ($perPage: Int) {
          Page(page: 1, perPage: $perPage) {
            media(type: ANIME, sort: TRENDING_DESC) {
              title { romaji english }
              countryOfOrigin
              description(asHtml: false)
              genres
              siteUrl
              duration
            }
          }
        }
        """
        data = self._post_json(
            "https://graphql.anilist.co",
            {"query": query, "variables": {"perPage": limit}},
        )
        items = ((data.get("data") or {}).get("Page") or {}).get("media") or []
        results: List[DiscoveryCandidate] = []
        for m in items:
            origin = str(m.get("countryOfOrigin") or "JP").upper()
            category = "donghua" if origin == "CN" else "anime"
            title = (m.get("title") or {}).get("english") or (m.get("title") or {}).get("romaji") or "Untitled"
            results.append(
                DiscoveryCandidate(
                    title=title,
                    category=category,
                    origin_country=origin,
                    language="zh" if origin == "CN" else "ja",
                    synopsis=_strip_html(m.get("description") or title),
                    genres=list(m.get("genres") or []),
                    tags=[category, "anilist"],
                    source_url=str(m.get("siteUrl") or ""),
                    duration_sec=int((m.get("duration") or 24) * 60),
                    explicit_format="animation",
                )
            )
        return results

    def fetch_jikan(self, limit: int = 5) -> List[DiscoveryCandidate]:
        data = self._get_json(f"https://api.jikan.moe/v4/top/anime?limit={limit}")
        results: List[DiscoveryCandidate] = []
        for item in data.get("data") or []:
            genres = [g["name"] for g in (item.get("genres") or []) if "name" in g]
            results.append(
                DiscoveryCandidate(
                    title=str(item.get("title_english") or item.get("title") or "Untitled"),
                    category="anime",
                    origin_country="JP",
                    language="ja",
                    synopsis=_strip_html(item.get("synopsis") or item.get("title") or ""),
                    genres=genres,
                    tags=["anime", "jikan"],
                    source_url=str(item.get("url") or ""),
                    duration_sec=1440,
                    explicit_format="animation",
                )
            )
        return results

    def fetch_tvmaze(self, limit: int = 8) -> List[DiscoveryCandidate]:
        shows = self._get_json("https://api.tvmaze.com/shows?page=0")
        results: List[DiscoveryCandidate] = []
        for s in (shows or [])[:limit]:
            genres = list(s.get("genres") or [])
            country = ((s.get("network") or {}).get("country") or {}).get("code") or "US"
            lang = str(s.get("language") or "en").lower()[:2]
            is_anim = "Animation" in genres or str(s.get("type", "")).lower() == "animation"
            cat = "cartoon" if is_anim else "international_movie"
            results.append(
                DiscoveryCandidate(
                    title=str(s.get("name") or "Untitled"),
                    category=cat,
                    origin_country=str(country).upper(),
                    language=lang,
                    synopsis=_strip_html(s.get("summary") or s.get("name") or ""),
                    genres=genres,
                    tags=["tvmaze", "animation" if is_anim else "live-action"],
                    source_url=str(s.get("url") or ""),
                    duration_sec=int((s.get("runtime") or 45) * 60),
                    explicit_format="animation" if is_anim else "live_action",
                )
            )
        return results

    def fetch_all(self) -> Tuple[List[DiscoveryCandidate], List[str], Dict[str, str]]:
        candidates: List[DiscoveryCandidate] = []
        sources_used: List[str] = []
        errors: Dict[str, str] = {}

        for name, fn in (
            ("anilist", self.fetch_anilist),
            ("jikan", self.fetch_jikan),
            ("tvmaze", self.fetch_tvmaze),
        ):
            try:
                batch = fn()
                if batch:
                    candidates.extend(batch)
                    sources_used.append(name)
            except Exception as exc:
                errors[name] = str(exc)
                logger.warning(f"Radar metadata source '{name}' failed: {exc}")

        return candidates, sources_used, errors


class DiscoveryRadar:
    """Scans real metadata feeds (or explicitly provided candidates), filters, and deduplicates via SHA-256."""

    def __init__(
        self,
        db: Database,
        fetcher: Optional[RealMetadataFetcher] = None,
    ) -> None:
        self.db = db
        self.fetcher = fetcher or RealMetadataFetcher()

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

        source_video_path = str(candidate.file_path.resolve()) if candidate.file_path and candidate.file_path.exists() else ""
        sha256_hash = (
            compute_file_sha256(candidate.file_path)
            if source_video_path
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
            "source_video_path": source_video_path,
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
            "has_source_video": bool(source_video_path),
        }

    def scan(self, candidates: Optional[List[DiscoveryCandidate]] = None) -> Dict[str, Any]:
        sources_used: List[str] = ["caller_provided"] if candidates is not None else []
        feed_errors: Dict[str, str] = {}

        if candidates is None:
            items, sources_used, feed_errors = self.fetcher.fetch_all()
            if not items:
                return {
                    "status": "feed_unavailable",
                    "sources_used": sources_used,
                    "feed_errors": feed_errors,
                    "scanned": 0,
                    "accepted_count": 0,
                    "rejected_count": 0,
                    "accepted": [],
                    "rejected": [],
                }
        else:
            items = candidates

        results = [self.process_candidate(c) for c in items]
        accepted = [r for r in results if r["accepted"]]
        rejected = [r for r in results if not r["accepted"]]
        return {
            "status": "ok",
            "sources_used": sources_used,
            "feed_errors": feed_errors,
            "scanned": len(items),
            "accepted_count": len(accepted),
            "rejected_count": len(rejected),
            "accepted": accepted,
            "rejected": rejected,
        }
