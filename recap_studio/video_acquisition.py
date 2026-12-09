"""Legal Video Source Acquisition, Resumable Chunked Download & ffprobe Video Validation.

- Validates real video streams (rejects image-only, audio-only, 1-frame slideshows, and corrupted files)
- Searches authorized public-domain / Creative Commons sources (Internet Archive, Wikimedia Commons)
- Enforces title/episode relevance matching (never substitutes unrelated stories)
- Exponential backoff per provider + resumable Range downloads + cooldown scheduling
- Respects copyright, DRM, paywalls, and access controls (never bypasses protections)
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from .config import Settings
from .logging_utils import get_logger

logger = get_logger("recap_studio.acquisition")

IMAGE_ONLY_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tiff", ".svg"}
IMAGE_ONLY_CODECS = {"png", "mjpeg", "webp", "bmp", "gif", "tiff", "svg", "ppm", "pgm"}


@dataclass
class ValidatedVideoInfo:
    path: Path
    duration_sec: float
    width: int
    height: int
    codec_name: str
    frame_count: int
    sha256_hash: str


@dataclass
class VideoSourceCandidate:
    provider: str
    title: str
    download_url: str
    duration_sec: float = 0.0
    width: int = 0
    height: int = 0
    license_name: str = ""
    relevance_score: float = 0.0


def validate_real_video_file(video_path: Path) -> ValidatedVideoInfo:
    """Strictly validate that video_path is a real playable multi-frame video, not an image or audio-only file."""
    if not video_path.exists() or not video_path.is_file():
        raise RuntimeError("SOURCE_VIDEO_REQUIRED: Source video file does not exist.")
    if video_path.stat().st_size < 512:
        raise RuntimeError("SOURCE_VIDEO_UNAVAILABLE: Source video file is empty or truncated.")
    if video_path.suffix.lower() in IMAGE_ONLY_EXTENSIONS:
        raise RuntimeError(f"SOURCE_VIDEO_INVALID: Image-only file '{video_path.name}' is not allowed.")

    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-count_frames",
            "-show_entries", "format=format_name,duration",
            "-show_entries", "stream=codec_type,codec_name,width,height,nb_read_frames,avg_frame_rate",
            "-of", "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        timeout=45,
    )
    if probe.returncode != 0:
        raise RuntimeError(f"SOURCE_VIDEO_UNAVAILABLE: ffprobe failed ({probe.stderr.strip() or 'corrupted file'}).")

    data = json.loads(probe.stdout or "{}")
    fmt = data.get("format") or {}
    fmt_name = str(fmt.get("format_name") or "").lower()
    if "image2" in fmt_name or "_pipe" in fmt_name:
        raise RuntimeError(f"SOURCE_VIDEO_INVALID: Image demuxer '{fmt_name}' rejected.")

    streams = data.get("streams") or []
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    if not video_streams:
        raise RuntimeError("SOURCE_VIDEO_INVALID: No video stream found (audio-only rejected).")

    vs = video_streams[0]
    codec = str(vs.get("codec_name") or "").lower()
    if codec in IMAGE_ONLY_CODECS:
        raise RuntimeError(f"SOURCE_VIDEO_INVALID: Still-image codec '{codec}' rejected.")

    width = int(vs.get("width") or 0)
    height = int(vs.get("height") or 0)
    if width <= 0 or height <= 0:
        raise RuntimeError("SOURCE_VIDEO_INVALID: Invalid video dimensions.")

    frames = int(vs.get("nb_read_frames") or 0)
    if frames <= 1:
        raise RuntimeError(f"SOURCE_VIDEO_INVALID: Single-frame/still-image input rejected (frames={frames}).")

    duration = float(fmt.get("duration") or 0.0)
    if duration <= 0.5:
        raise RuntimeError(f"SOURCE_VIDEO_INVALID: Video duration too short ({duration:.2f}s).")

    h = hashlib.sha256()
    with open(video_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)

    return ValidatedVideoInfo(
        path=video_path.resolve(),
        duration_sec=duration,
        width=width,
        height=height,
        codec_name=codec,
        frame_count=frames,
        sha256_hash=h.hexdigest(),
    )


def title_similarity_score(expected_title: str, candidate_title: str) -> float:
    """Token overlap score to ensure acquired footage matches the requested story title/episode."""
    norm = lambda s: set(re.findall(r"[a-z0-9\u1000-\u109F]+", s.lower()))
    a = norm(expected_title)
    b = norm(candidate_title)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class InternetArchiveProvider:
    """Searches legal public-domain / Creative Commons videos on Internet Archive."""

    name = "internet_archive"

    def search(self, title: str, timeout_sec: float = 15.0) -> List[VideoSourceCandidate]:
        resp = httpx.get(
            "https://archive.org/advancedsearch.php",
            params={
                "q": f'title:("{title}") AND mediatype:(movies)',
                "fl[]": ["identifier", "title", "licenseurl"],
                "rows": 5,
                "output": "json",
            },
            timeout=timeout_sec,
        )
        resp.raise_for_status()
        docs = ((resp.json().get("response") or {}).get("docs")) or []
        results: List[VideoSourceCandidate] = []
        for doc in docs:
            ident = doc.get("identifier")
            cand_title = str(doc.get("title") or ident or "")
            if not ident or title_similarity_score(title, cand_title) < 0.35:
                continue
            meta = httpx.get(f"https://archive.org/metadata/{ident}", timeout=timeout_sec)
            meta.raise_for_status()
            files = meta.json().get("files") or []
            mp4s = [f for f in files if str(f.get("name", "")).lower().endswith(".mp4")]
            if not mp4s:
                continue
            best = max(mp4s, key=lambda x: int(x.get("size") or 0))
            results.append(
                VideoSourceCandidate(
                    provider=self.name,
                    title=cand_title,
                    download_url=f"https://archive.org/download/{ident}/{best['name']}",
                    duration_sec=float(best.get("length") or 0.0),
                    width=int(best.get("width") or 0),
                    height=int(best.get("height") or 0),
                    license_name=str(doc.get("licenseurl") or "public-domain/archive"),
                    relevance_score=title_similarity_score(title, cand_title),
                )
            )
        return results


class WikimediaCommonsProvider:
    """Searches free-license videos on Wikimedia Commons."""

    name = "wikimedia_commons"

    def search(self, title: str, timeout_sec: float = 15.0) -> List[VideoSourceCandidate]:
        resp = httpx.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": f"{title} filetype:video",
                "srnamespace": 6,
                "srlimit": 5,
                "format": "json",
            },
            timeout=timeout_sec,
        )
        resp.raise_for_status()
        hits = ((resp.json().get("query") or {}).get("search")) or []
        results: List[VideoSourceCandidate] = []
        for h in hits:
            page_title = str(h.get("title") or "")
            if title_similarity_score(title, page_title.replace("File:", "")) < 0.35:
                continue
            info_resp = httpx.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query",
                    "titles": page_title,
                    "prop": "videoinfo",
                    "viprop": "url|size|mime",
                    "format": "json",
                },
                timeout=timeout_sec,
            )
            info_resp.raise_for_status()
            pages = ((info_resp.json().get("query") or {}).get("pages")) or {}
            for p in pages.values():
                vinfos = p.get("videoinfo") or []
                if not vinfos:
                    continue
                vi = vinfos[0]
                if "video/" not in str(vi.get("mime") or ""):
                    continue
                results.append(
                    VideoSourceCandidate(
                        provider=self.name,
                        title=page_title,
                        download_url=str(vi.get("url") or ""),
                        duration_sec=float(vi.get("duration") or 0.0),
                        width=int(vi.get("width") or 0),
                        height=int(vi.get("height") or 0),
                        license_name="wikimedia-free-license",
                        relevance_score=title_similarity_score(title, page_title),
                    )
                )
        return results


def rank_candidates(candidates: List[VideoSourceCandidate]) -> List[VideoSourceCandidate]:
    """Select best source by relevance, resolution, duration completeness."""
    return sorted(
        candidates,
        key=lambda c: (
            round(c.relevance_score, 2),
            1 if c.height >= 720 else 0,
            c.duration_sec,
        ),
        reverse=True,
    )


class VideoAcquisitionService:
    """Resilient, legal, resumable source video acquisition with exponential backoff."""

    def __init__(
        self,
        settings: Settings,
        providers: Optional[List[Any]] = None,
        downloader: Optional[Callable[[str, Path, int], None]] = None,
    ) -> None:
        self.settings = settings
        self.providers = providers if providers is not None else [
            InternetArchiveProvider(),
            WikimediaCommonsProvider(),
        ]
        self.downloader = downloader

    def download_resumable(self, url: str, dest_path: Path, timeout_sec: float = 30.0) -> Path:
        """Download video with HTTP Range resume support using a .part file."""
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        part_path = dest_path.with_suffix(dest_path.suffix + ".part")
        existing_bytes = part_path.stat().st_size if part_path.exists() else 0

        if self.downloader is not None:
            self.downloader(url, part_path, existing_bytes)
            part_path.replace(dest_path)
            return dest_path

        headers: Dict[str, str] = {}
        if existing_bytes > 0:
            headers["Range"] = f"bytes={existing_bytes}-"

        with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=timeout_sec) as resp:
            if resp.status_code in {403, 404, 429}:
                raise RuntimeError(f"HTTP {resp.status_code} from {url}")
            resp.raise_for_status()
            mode = "ab" if (existing_bytes > 0 and resp.status_code == 206) else "wb"
            with open(part_path, mode) as f:
                for chunk in resp.iter_bytes(chunk_size=65536):
                    f.write(chunk)

        part_path.replace(dest_path)
        return dest_path

    def acquire_for_title(
        self,
        job_id: str,
        title: str,
        on_status: Optional[Callable[[str, str], None]] = None,
    ) -> Tuple[Optional[ValidatedVideoInfo], Optional[VideoSourceCandidate], str]:
        """Try all providers with exponential backoff; returns (ValidatedVideoInfo, candidate, detail_message)."""
        errors: List[str] = []
        max_retries = max(1, self.settings.source_retry_limit_per_provider)

        for provider in self.providers:
            p_name = getattr(provider, "name", provider.__class__.__name__)
            if on_status:
                on_status("SEARCHING_VIDEO", f"Searching authorized source '{p_name}' for '{title}'")

            for attempt in range(1, max_retries + 1):
                try:
                    raw_candidates = provider.search(title, timeout_sec=self.settings.radar_timeout_sec)
                    matched = [c for c in raw_candidates if title_similarity_score(title, c.title) >= 0.35]
                    ranked = rank_candidates(matched)
                    if not ranked:
                        errors.append(f"{p_name}: no title-matched video candidates")
                        break

                    for cand in ranked:
                        try:
                            if on_status:
                                on_status("DOWNLOADING_VIDEO", f"Downloading from {p_name}: {cand.title}")
                            target = self.settings.media_dir / f"{job_id}_{p_name}.mp4"
                            self.download_resumable(cand.download_url, target, timeout_sec=self.settings.radar_timeout_sec)

                            if on_status:
                                on_status("VERIFYING_VIDEO", f"Verifying downloaded video with ffprobe: {target.name}")
                            info = validate_real_video_file(target)
                            return info, cand, f"Acquired verified video from {p_name}"
                        except Exception as dl_exc:
                            errors.append(f"{p_name} candidate '{cand.title}': {dl_exc}")
                            if on_status:
                                on_status("RETRYING_SOURCE", f"Download/verify failed ({dl_exc}); trying next candidate")

                except Exception as exc:
                    errors.append(f"{p_name} attempt {attempt}: {exc}")
                    if attempt < max_retries:
                        backoff = min(4.0, 0.25 * (2 ** (attempt - 1)))
                        time.sleep(backoff)

        return None, None, "; ".join(errors) or "No authorized video sources returned a playable video"
