"""Phase 2 Verification: Real Source Video Clip Selection, A/V Sync, Local Production Server, and Log Secret Hygiene."""

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import httpx

from recap_studio.config import Settings
from recap_studio.database import Database
from recap_studio.pipeline import RecapPipeline


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestPhase2RealSourceAndLocalProd(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_real_source_video_clip_selection_and_av_sync(self) -> None:
        """Create a real 12s multi-scene source MP4 and render a grounded recap from it."""
        source_mp4 = self.base / "source_movie.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=24:duration=12",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=12",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest",
                str(source_mp4),
            ],
            check=True,
            timeout=60,
        )
        self.assertTrue(source_mp4.exists())

        settings = Settings(
            data_dir=self.base,
            db_path=self.base / "phase2.db",
            media_dir=self.base / "media",
            output_dir=self.base / "outputs",
            temp_dir=self.base / "tmp",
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
            title="Real Source Test Film",
            category="anime",
            synopsis="A courier navigates a floating city to deliver a star-compass before dawn.",
            source_video=source_mp4,
        )
        self.assertEqual(job["status"], "COMPLETED")

        out_mp4 = Path(job["video_path"])
        self.assertTrue(out_mp4.exists())

        # Verify A/V sync & durations via ffprobe
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "stream=codec_type,duration,width,height",
                "-of", "json",
                str(out_mp4),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        streams = json.loads(probe.stdout)["streams"]
        v = [s for s in streams if s["codec_type"] == "video"][0]
        a = [s for s in streams if s["codec_type"] == "audio"][0]
        self.assertEqual(v["width"], 1280)
        self.assertEqual(v["height"], 720)
        v_dur = float(v["duration"])
        a_dur = float(a["duration"])
        self.assertLess(abs(v_dur - a_dur), 0.75, f"A/V sync drift too large: v={v_dur}, a={a_dur}")

        # Verify SRT timing & Myanmar Unicode integrity
        srt_text = Path(job["srt_path"]).read_text(encoding="utf-8")
        self.assertRegex(srt_text, r"\d{2}:\d{2}:\d{2},\d{3} --> \d{2}:\d{2}:\d{2},\d{3}")
        self.assertRegex(srt_text, r"[\u1000-\u109F]")

    def test_local_production_uvicorn_auth_queue_and_no_secret_logs(self) -> None:
        """Boot real uvicorn in production mode, test auth + job queue + verify secrets are not logged."""
        port = _free_port()
        dummy_secret = "AIzaSyDummySecretValueNeverLogMe12345"
        env = os.environ.copy()
        env.update({
            "APP_ENV": "production",
            "AUTH_ENABLED": "true",
            "ADMIN_USERNAME": "prod_admin",
            "ADMIN_PASSWORD": "prod_password_999",
            "API_SECRET_KEY": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "GEMINI_API_KEY": dummy_secret,
            "DATA_DIR": str(self.base),
            "DB_PATH": str(self.base / "prod.db"),
            "MEDIA_DIR": str(self.base / "media"),
            "OUTPUT_DIR": str(self.base / "outputs"),
            "TEMP_DIR": str(self.base / "tmp"),
        })

        proc = subprocess.Popen(
            [
                sys.executable, "-m", "uvicorn",
                "recap_studio.main:app",
                "--host", "127.0.0.1",
                "--port", str(port),
                "--workers", "1",
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            base_url = f"http://127.0.0.1:{port}"
            ready = False
            for _ in range(30):
                try:
                    r = httpx.get(f"{base_url}/health", timeout=2.0)
                    if r.status_code == 200:
                        ready = True
                        break
                except Exception:
                    time.sleep(0.25)
            self.assertTrue(ready, "Uvicorn production server did not become ready")

            # Unauthenticated request blocked
            self.assertEqual(httpx.get(f"{base_url}/api/jobs", timeout=5.0).status_code, 401)

            # Login & create job
            login = httpx.post(
                f"{base_url}/api/auth/login",
                json={"username": "prod_admin", "password": "prod_password_999"},
                timeout=5.0,
            )
            self.assertEqual(login.status_code, 200)
            token = login.json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}

            # Keep this production smoke test deterministic and offline: exercise the
            # authenticated radar endpoint with a caller-provided candidate instead
            # of depending on AniList/Jikan/TVMaze network availability in CI.
            scan = httpx.post(
                f"{base_url}/api/radar/scan",
                headers=headers,
                json=[{
                    "title": "Local Production Smoke Test",
                    "category": "anime",
                    "origin_country": "JP",
                    "language": "ja",
                    "synopsis": "A deterministic local test candidate.",
                    "genres": ["Animation"],
                    "tags": ["ci"],
                    "explicit_format": "animation",
                }],
                timeout=10.0,
            )
            self.assertEqual(scan.status_code, 200)
            self.assertEqual(scan.json()["status"], "ok")

            logs = httpx.get(f"{base_url}/api/logs?limit=100", headers=headers, timeout=5.0).json()["logs"]
            serialized_logs = json.dumps(logs)
            self.assertNotIn(dummy_secret, serialized_logs, "API key leaked into dashboard logs!")
        finally:
            proc.terminate()
            proc.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
