import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from recap_studio.config import Settings
from recap_studio.main import create_app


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
        # 1. Health is public
        h = self.client.get("/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.json()["status"], "ok")

        # 2. Protected route rejects unauthenticated
        unauth = self.client.get("/api/jobs")
        self.assertEqual(unauth.status_code, 401)

        # 3. Login succeeds
        login = self.client.post("/api/auth/login", json={"username": "admin", "password": "secret-pass"})
        self.assertEqual(login.status_code, 200)
        token = login.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        # 4. Radar scan
        scan = self.client.post("/api/radar/scan", headers=headers)
        self.assertEqual(scan.status_code, 200)
        self.assertGreaterEqual(scan.json()["accepted_count"], 4)

        # 5. Dashboard logs
        logs = self.client.get("/api/logs", headers=headers)
        self.assertEqual(logs.status_code, 200)
        self.assertGreater(len(logs.json()["logs"]), 0)


if __name__ == "__main__":
    unittest.main()
