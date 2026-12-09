"""12-Point End-to-End QA Acceptance Suite for Myanmar Recap Studio."""

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from recap_studio.ai_engine import AIStoryEngine
from recap_studio.config import Settings
from recap_studio.main import create_app


class Test12PointE2EQA(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.settings = Settings(
            data_dir=base,
            db_path=base / "e2e.db",
            media_dir=base / "media",
            output_dir=base / "outputs",
            temp_dir=base / "tmp",
            auth_enabled=True,
            admin_username="qa_admin",
            admin_password="qa_password_123",
            telegram_webhook_secret="tg-sec",
        )
        self.app = create_app(self.settings)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_12_point_e2e_qa(self) -> None:
        # 1. Zero legacy/external coupling check
        repo_root = Path(__file__).resolve().parent.parent
        for py_file in (repo_root / "recap_studio").rglob("*.py"):
            content = py_file.read_text(encoding="utf-8").lower()
            self.assertNotIn("nexora", content, f"Forbidden coupling found in {py_file}")

        # 2. Health check & Noto Sans Myanmar font availability
        health = self.client.get("/health").json()
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["noto_sans_myanmar"], "ok")

        # 3. Dashboard HTML served
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("Myanmar Recap Studio", home.text)

        # 4. Authentication & token issuance
        login = self.client.post(
            "/api/auth/login",
            json={"username": "qa_admin", "password": "qa_password_123"},
        )
        self.assertEqual(login.status_code, 200)
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

        # 5. Discovery Radar: category acceptance + Indian exclusion + live-action rejection
        scan = self.client.post("/api/radar/scan", headers=headers).json()
        self.assertEqual(scan["accepted_count"], 4)
        self.assertTrue(any(r["reason"] == "excluded_indian_production" for r in scan["rejected"]))

        # 6. SHA-256 duplicate detection on second scan
        scan2 = self.client.post("/api/radar/scan", headers=headers).json()
        self.assertEqual(scan2["accepted_count"], 0)
        self.assertTrue(any(r["reason"] == "duplicate_sha256" for r in scan2["rejected"]))
        self.assertTrue(all(r["reason"] in {"duplicate_sha256", "excluded_indian_production"} for r in scan2["rejected"]))

        # 7. AI Story Understanding + Hallucination check
        media_id = scan["accepted"][0]["media_id"]
        job_resp = self.client.post("/api/jobs", headers=headers, json={"media_id": media_id})
        self.assertEqual(job_resp.status_code, 200)
        job = job_resp.json()["job"]
        self.assertEqual(job["status"], "completed")
        self.assertGreaterEqual(job["hallucination_score"], 0.7)

        # 8. Burmese TTS myvoice + LUFS loudness check
        self.assertIsNotNone(job["lufs_integrated"])
        self.assertAlmostEqual(job["lufs_integrated"], -16.0, delta=2.5)

        # 9. Timed SRT & MP3 & 720p MP4 artifacts downloadable
        for kind in ("video", "audio", "srt"):
            art = self.client.get(f"/api/jobs/{job['id']}/artifact/{kind}", headers=headers)
            self.assertEqual(art.status_code, 200)
            self.assertGreater(len(art.content), 100)

        # 10. Low memory (<512MB RAM)
        self.assertLess(job["peak_ram_mb"], 512.0)

        # 11. Telegram Webhook control
        tg = self.client.post(
            "/api/telegram/webhook",
            headers={"X-Telegram-Bot-Api-Secret-Token": "tg-sec"},
            json={"message": {"chat": {"id": "999"}, "text": "/status"}},
        )
        self.assertEqual(tg.status_code, 200)
        self.assertIn("Completed: 1", tg.json()["reply"])

        # 12. Dashboard Logs populated
        logs = self.client.get("/api/logs", headers=headers).json()["logs"]
        self.assertGreater(len(logs), 0)


if __name__ == "__main__":
    unittest.main()
