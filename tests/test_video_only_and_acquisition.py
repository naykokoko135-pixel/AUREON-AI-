"""Strict Video-Only, Anti-Color-Fallback, Image Rejection, 9:16 TikTok, and Resumable Acquisition Tests."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from recap_studio.config import Settings
from recap_studio.database import Database
from recap_studio.main import create_app
from recap_studio.pipeline import RecapPipeline
from recap_studio.video_acquisition import (
    VideoAcquisitionService,
    VideoSourceCandidate,
    validate_real_video_file,
)


class TestVideoOnlyAndAcquisition(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.real_mp4 = self.base / "real_source.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=24:duration=10",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=10",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest", str(self.real_mp4),
            ],
            check=True,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_no_lavfi_color_fallback_in_renderer(self) -> None:
        renderer_src = (Path(__file__).resolve().parent.parent / "recap_studio" / "renderer.py").read_text(encoding="utf-8")
        self.assertNotIn('"lavfi"', renderer_src)
        self.assertNotIn("color=c=", renderer_src)

    def test_image_only_and_single_frame_rejected(self) -> None:
        png_path = self.base / "poster.png"
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=1:duration=1",
                "-frames:v", "1", str(png_path),
            ],
            check=True,
        )
        with self.assertRaises(RuntimeError):
            validate_real_video_file(png_path)

        # Also test upload endpoint rejects image-only file
        settings = Settings(
            data_dir=self.base,
            db_path=self.base / "img.db",
            media_dir=self.base / "media",
            auth_enabled=False,
        )
        with TestClient(create_app(settings)) as client:
            with open(png_path, "rb") as f:
                res = client.post(
                    "/api/media/upload",
                    files={"file": ("poster.png", f, "image/png")},
                    data={"title": "Fake Poster", "category": "anime", "synopsis": "Not a video"},
                )
            self.assertEqual(res.status_code, 400)

    def test_9_16_tiktok_render_and_clip_provenance(self) -> None:
        settings = Settings(
            data_dir=self.base,
            db_path=self.base / "tt.db",
            media_dir=self.base / "media",
            output_dir=self.base / "outputs",
            temp_dir=self.base / "tmp",
            auto_acquire_video=False,
            gemini_api_key="",
            deepseek_api_key="",
            groq_api_key="",
            huggingface_api_key="",
        )
        settings.ensure_directories()
        db = Database(settings.db_path)
        db.run_migrations()
        pipeline = RecapPipeline(settings, db)

        job = pipeline.create_and_run(
            title="TikTok Vertical Recap",
            category="anime",
            synopsis="A courier races across sky bridges before sunset.",
            source_video=self.real_mp4,
            aspect_ratio="9:16",
        )
        self.assertEqual(job["status"], "COMPLETED")
        self.assertEqual(job["aspect_ratio"], "9:16")

        prov = json.loads(job["clip_provenance_json"])
        self.assertGreater(len(prov), 0)
        for p in prov:
            self.assertGreaterEqual(p["source_start_sec"], 0.0)
            self.assertLessEqual(p["source_end_sec"], 10.5)
            self.assertLess(p["source_start_sec"], p["source_end_sec"])

        probe = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "stream=codec_type,width,height",
                "-of", "json", job["video_path"],
            ],
            capture_output=True, text=True, check=True,
        )
        v = [s for s in json.loads(probe.stdout)["streams"] if s["codec_type"] == "video"][0]
        self.assertEqual(v["width"], 720)
        self.assertEqual(v["height"], 1280)

    def test_persistent_video_acquisition_failover_and_retrying_source_cooldown(self) -> None:
        class _FailProvider:
            name = "broken_source"

            def search(self, title, timeout_sec=5.0):
                raise TimeoutError("403 Forbidden / Timeout")

        class _GoodProvider:
            name = "archive_legal"

            def search(self, title, timeout_sec=5.0):
                return [
                    VideoSourceCandidate(
                        provider="archive_legal",
                        title=title,
                        download_url="https://example.local/skyward.mp4",
                        duration_sec=10.0,
                        height=720,
                        license_name="CC0",
                        relevance_score=1.0,
                    )
                ]

        real_bytes = self.real_mp4.read_bytes()

        def _fake_resumable_dl(url, part_path, existing_bytes):
            part_path.write_bytes(real_bytes)

        settings = Settings(
            data_dir=self.base,
            db_path=self.base / "acq.db",
            media_dir=self.base / "media",
            output_dir=self.base / "outputs",
            temp_dir=self.base / "tmp",
            auto_acquire_video=True,
            source_retry_limit_per_provider=1,
            source_cooldown_sec=30,
            gemini_api_key="",
            deepseek_api_key="",
            groq_api_key="",
            huggingface_api_key="",
        )
        settings.ensure_directories()
        db = Database(settings.db_path)
        db.run_migrations()

        acq_ok = VideoAcquisitionService(
            settings,
            providers=[_FailProvider(), _GoodProvider()],
            downloader=_fake_resumable_dl,
        )
        pipeline_ok = RecapPipeline(settings, db, acquisition=acq_ok)
        job_ok = pipeline_ok.create_and_run(
            title="Skyward Lanterns",
            category="anime",
            synopsis="Courier delivers a star-compass.",
        )
        self.assertEqual(job_ok["status"], "COMPLETED")

        # Now test when all providers fail -> job enters RETRYING_SOURCE (does NOT fake video!)
        acq_fail = VideoAcquisitionService(settings, providers=[_FailProvider()])
        pipeline_fail = RecapPipeline(settings, db, acquisition=acq_fail)
        job_wait = pipeline_fail.create_and_run(
            title="Unavailable Film",
            category="anime",
            synopsis="Not yet available.",
        )
        self.assertEqual(job_wait["status"], "RETRYING_SOURCE")
        self.assertEqual(job_wait["video_path"], "")
        self.assertNotEqual(job_wait["next_retry_at"], "")

        cancelled = pipeline_fail.cancel_job(job_wait["id"])
        self.assertEqual(cancelled["status"], "CANCELLED")


if __name__ == "__main__":
    unittest.main()
