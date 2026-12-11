"""12-Point End-to-End QA Acceptance Suite for Myanmar Recap Studio."""

import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from recap_studio.config import Settings
from recap_studio.main import create_app


class Test12PointE2EQA(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.settings = Settings(
            data_dir=self.base,
            db_path=self.base / "e2e.db",
            media_dir=self.base / "media",
            output_dir=self.base / "outputs",
            temp_dir=self.base / "tmp",
            auth_enabled=True,
            admin_username="qa_admin",
            admin_password="qa_password_123",
            telegram_webhook_secret="tg-sec",
            auto_acquire_video=False,
            require_real_speech=False,
            gemini_api_key="",
            deepseek_api_key="",
            groq_api_key="",
            huggingface_api_key="",
        )
        self.source_mp4 = self.base / "e2e_source.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=24:duration=12",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=12",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest",
                str(self.source_mp4),
            ],
            check=True,
            timeout=60,
        )
        self.app = create_app(self.settings)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_12_point_e2e_qa(self) -> None:
        with TestClient(self.app) as client:
            # 1. Zero legacy/external coupling check
            repo_root = Path(__file__).resolve().parent.parent
            for py_file in (repo_root / "recap_studio").rglob("*.py"):
                content = py_file.read_text(encoding="utf-8").lower()
                self.assertNotIn("nexora", content, f"Forbidden coupling found in {py_file}")

            # 2. Health check & Noto Sans Myanmar font availability
            health = client.get("/health").json()
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["noto_sans_myanmar"], "ok")
            self.assertTrue(health["telegram_webhook_configured"])

            # 3. Dashboard HTML served
            home = client.get("/")
            self.assertEqual(home.status_code, 200)
            self.assertIn("Myanmar Recap Studio", home.text)

            # 4. Authentication & token issuance
            login = client.post(
                "/api/auth/login",
                json={"username": "qa_admin", "password": "qa_password_123"},
            )
            self.assertEqual(login.status_code, 200)
            headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

            # 5. Discovery Radar filtering (Indian exclusion + live-action rejection)
            candidates = [
                {
                    "title": "Skyward Lanterns",
                    "category": "anime",
                    "origin_country": "JP",
                    "language": "ja",
                    "synopsis": "A young courier discovers an ancient star-compass.",
                    "tags": ["anime"],
                },
                {
                    "title": "Mumbai Express Hero",
                    "category": "international_movie",
                    "origin_country": "IN",
                    "language": "hi",
                    "synopsis": "Bollywood action hero.",
                    "tags": ["bollywood"],
                },
            ]
            scan = client.post("/api/radar/scan", headers=headers, json=candidates).json()
            self.assertEqual(scan["accepted_count"], 1)
            self.assertTrue(any(r["reason"] == "excluded_indian_production" for r in scan["rejected"]))

            # 6. Upload real source video + SHA-256 duplicate rejection
            with open(self.source_mp4, "rb") as f:
                up = client.post(
                    "/api/media/upload",
                    headers=headers,
                    files={"file": ("e2e_source.mp4", f, "video/mp4")},
                    data={
                        "title": "Skyward Lanterns Film",
                        "category": "anime",
                        "origin_country": "JP",
                        "language": "ja",
                        "synopsis": "A young courier navigates a floating archipelago with a star-compass.",
                    },
                )
            self.assertEqual(up.status_code, 200)
            media_id = up.json()["media_id"]

            with open(self.source_mp4, "rb") as f:
                dup = client.post(
                    "/api/media/upload",
                    headers=headers,
                    files={"file": ("e2e_source.mp4", f, "video/mp4")},
                    data={
                        "title": "Skyward Lanterns Film Copy",
                        "category": "anime",
                        "origin_country": "JP",
                        "language": "ja",
                        "synopsis": "Duplicate upload test.",
                    },
                )
            self.assertEqual(dup.status_code, 409)

            # 7. Enqueue job to background worker (202 Accepted) and wait for completion
            job_resp = client.post("/api/jobs", headers=headers, json={"media_id": media_id})
            self.assertEqual(job_resp.status_code, 202)
            job_id = job_resp.json()["job"]["id"]

            job = None
            # Real FFmpeg rendering can exceed 15 seconds even for this small
            # fixture on slower CI runners and Android/Termux devices.
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                st = client.get(f"/api/jobs/{job_id}", headers=headers).json()["job"]
                if st["status"] in {"COMPLETED", "FAILED"}:
                    job = st
                    break
                time.sleep(0.5)
            self.assertIsNotNone(
                job,
                f"Background job {job_id} did not finish within 180 seconds",
            )
            self.assertEqual(job["status"], "COMPLETED")
            self.assertEqual(job["is_synthetic_preview"], 0)
            self.assertGreaterEqual(job["hallucination_score"], 0.7)

            # 8. LUFS loudness check & explicit non-speech fallback tagging when myvoice is unset
            self.assertIsNotNone(job["lufs_integrated"])
            self.assertAlmostEqual(job["lufs_integrated"], -16.0, delta=2.5)
            self.assertEqual(job["tts_engine_used"], "non_speech_tone_fallback")

            # 9. Timed SRT & MP3 & 720p MP4 artifacts downloadable
            for kind in ("video", "audio", "srt"):
                art = client.get(f"/api/jobs/{job_id}/artifact/{kind}", headers=headers)
                self.assertEqual(art.status_code, 200)
                self.assertGreater(len(art.content), 100)

            # 10. Low memory (<512MB RAM)
            self.assertLess(job["peak_ram_mb"], 512.0)

            # 11. Telegram Webhook control with secret validation
            tg = client.post(
                "/api/telegram/webhook",
                headers={"X-Telegram-Bot-Api-Secret-Token": "tg-sec"},
                json={"message": {"chat": {"id": "999"}, "text": "/status"}},
            )
            self.assertEqual(tg.status_code, 200)
            self.assertIn("Completed: 1", tg.json()["reply"])

            # 12. Dashboard Logs populated
            logs = client.get("/api/logs", headers=headers).json()["logs"]
            self.assertGreater(len(logs), 0)


if __name__ == "__main__":
    unittest.main()
