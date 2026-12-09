import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from recap_studio.config import Settings
from recap_studio.main import create_app
from recap_studio.radar import DiscoveryCandidate, DiscoveryRadar


class TestIntegrationAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.settings = Settings(
            data_dir=base,
            db_path=base / "api.db",
            media_dir=base / "media",
            output_dir=base / "outputs",
            temp_dir=base / "tmp",
            auth_enabled=True,
            admin_username="admin",
            admin_password="secret-pass",
            rate_limit_requests=30,
            rate_limit_window_sec=60,
        )
        self.app = create_app(self.settings)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_auth_radar_jobs_logs_and_rate_limit(self) -> None:
        h = self.client.get("/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.json()["status"], "ok")

        unauth = self.client.get("/api/jobs")
        self.assertEqual(unauth.status_code, 401)

        login = self.client.post("/api/auth/login", json={"username": "admin", "password": "secret-pass"})
        self.assertEqual(login.status_code, 200)
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

        # Explicitly pass candidate metadata (no silent demo catalog)
        candidates = [
            {
                "title": "Skyward Lanterns",
                "category": "anime",
                "origin_country": "JP",
                "language": "ja",
                "synopsis": "A young courier discovers a star-compass.",
                "tags": ["anime"],
            },
            {
                "title": "Mumbai Express Hero",
                "category": "international_movie",
                "origin_country": "IN",
                "language": "hi",
                "synopsis": "A Bollywood action film.",
                "tags": ["bollywood"],
            },
        ]
        scan = self.client.post("/api/radar/scan", headers=headers, json=candidates)
        self.assertEqual(scan.status_code, 200)
        self.assertEqual(scan.json()["accepted_count"], 1)
        self.assertEqual(scan.json()["rejected_count"], 1)

        logs = self.client.get("/api/logs", headers=headers)
        self.assertEqual(logs.status_code, 200)
        self.assertGreater(len(logs.json()["logs"]), 0)


if __name__ == "__main__":
    unittest.main()
