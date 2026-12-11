"""Integration tests for all resolved production blockers:
1. Real metadata fetcher parsing (AniList, Jikan, TVMaze) & offline feed_unavailable status
2. Refusal to silently render abstract color backgrounds without source video
3. Burmese real-speech validation vs non_speech_tone_fallback rejection when require_real_speech=True
4. Persistent SQLite worker startup crash recovery
5. Telegram webhook mandatory secret validation (503 / 403 / 200)
"""

import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from recap_studio.ai_engine import RecapSegment
from recap_studio.config import Settings
from recap_studio.database import Database
from recap_studio.main import create_app
from recap_studio.pipeline import RecapPipeline
from recap_studio.radar import DiscoveryRadar, RealMetadataFetcher
from recap_studio.tts_srt import BurmeseTTSService


class _FakeHttp:
    def post_json(self, url, payload):
        return {
            "data": {
                "Page": {
                    "media": [
                        {
                            "title": {"english": "Jade Wind", "romaji": "Jade Wind"},
                            "countryOfOrigin": "CN",
                            "description": "<p>A martial artist protects his mountain sect.</p>",
                            "genres": ["Action", "Fantasy"],
                            "siteUrl": "https://anilist.co/anime/1",
                            "duration": 24,
                        }
                    ]
                }
            }
        }

    def get_json(self, url):
        if "jikan.moe" in url:
            return {
                "data": [
                    {
                        "title_english": "Starlight Courier",
                        "synopsis": "A young courier delivers letters across sky islands.",
                        "genres": [{"name": "Adventure"}],
                        "url": "https://myanimelist.net/anime/1",
                    }
                ]
            }
        return [
            {
                "name": "Harbour Mist",
                "genres": ["Thriller"],
                "type": "Scripted",
                "language": "Korean",
                "runtime": 50,
                "url": "https://www.tvmaze.com/shows/1",
                "network": {"country": {"code": "KR"}},
                "summary": "<p>A harbour detective investigates smuggling.</p>",
            }
        ]


class TestProductionBlockersFixed(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_real_metadata_fetcher_and_offline_status(self) -> None:
        db = Database(self.base / "radar.db")
        db.run_migrations()

        radar = DiscoveryRadar(db, fetcher=RealMetadataFetcher(http_client=_FakeHttp()))
        res = radar.scan()
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["sources_used"], ["anilist", "jikan", "tvmaze"])
        self.assertEqual(res["accepted_count"], 3)

        # Offline / failing feeds must report feed_unavailable instead of faking a demo list
        class _BrokenHttp:
            def post_json(self, u, p):
                raise ConnectionError("network unreachable")

            def get_json(self, u):
                raise ConnectionError("network unreachable")

        broken_radar = DiscoveryRadar(db, fetcher=RealMetadataFetcher(http_client=_BrokenHttp()))
        res2 = broken_radar.scan()
        self.assertEqual(res2["status"], "feed_unavailable")
        self.assertEqual(res2["accepted_count"], 0)
        self.assertEqual(len(res2["feed_errors"]), 3)

    def test_refuses_abstract_background_without_source_video(self) -> None:
        settings = Settings(
            data_dir=self.base,
            db_path=self.base / "nosrc.db",
            media_dir=self.base / "media",
            output_dir=self.base / "outputs",
            temp_dir=self.base / "tmp",
            auth_enabled=False,
            auto_acquire_video=False,
            telegram_webhook_secret="sec",
        )
        app = create_app(settings)
        with TestClient(app) as client:
            resp = client.post(
                "/api/jobs",
                json={"title": "No Video", "category": "anime", "synopsis": "No source attached."},
            )
            self.assertEqual(resp.status_code, 400)
            self.assertIn("source video", resp.json()["detail"].lower())

    def test_burmese_speech_validation_and_require_real_speech(self) -> None:
        # 1. Strict mode rejects non-speech fallback
        strict_settings = Settings(
            data_dir=self.base,
            db_path=self.base / "tts_strict.db",
            temp_dir=self.base / "tmp",
            require_real_speech=True,
            edge_tts_enabled=False,
        )
        tts_strict = BurmeseTTSService(strict_settings)
        segs = [RecapSegment("အဖွင့်", "မင်္ဂလာပါ။", "intro", 2.0)]
        with self.assertRaises(RuntimeError):
            tts_strict.synthesize("j1", segs, self.base / "tts1")

        # 2. Valid external myvoice WAV passes validation with is_real_burmese_speech=True
        sample_wav = self.base / "myvoice_real.wav"
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "sine=frequency=220:duration=2",
                str(sample_wav),
            ],
            check=True,
        )
        valid_bytes = sample_wav.read_bytes()

        class _FakeResp:
            content = valid_bytes

            def raise_for_status(self):
                pass

        ext_settings = Settings(
            data_dir=self.base,
            db_path=self.base / "tts_ext.db",
            temp_dir=self.base / "tmp",
            myvoice_api_url="https://myvoice.example.local/tts",
            require_real_speech=True,
        )
        tts_ext = BurmeseTTSService(ext_settings)
        with patch("recap_studio.tts_srt.httpx.post", return_value=_FakeResp()):
            out = tts_ext.synthesize("j2", segs, self.base / "tts2")
        self.assertTrue(out.is_real_burmese_speech)
        self.assertEqual(out.tts_engine_used, "myvoice_remote_api")

    def test_worker_startup_recovers_interrupted_job(self) -> None:
        src = self.base / "worker_src.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=24:duration=6",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=6",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest", str(src),
            ],
            check=True,
        )
        settings = Settings(
            data_dir=self.base,
            db_path=self.base / "worker.db",
            media_dir=self.base / "media",
            output_dir=self.base / "outputs",
            temp_dir=self.base / "tmp",
            auth_enabled=False,
            auto_acquire_video=False,
            require_real_speech=False,
            telegram_webhook_secret="sec",
            gemini_api_key="",
            deepseek_api_key="",
            groq_api_key="",
            huggingface_api_key="",
        )
        db = Database(settings.db_path)
        db.run_migrations()
        pipeline = RecapPipeline(settings, db)
        job = pipeline.enqueue_job(
            title="Crash Recovery Job",
            category="anime",
            synopsis="A hero recovers after a power outage.",
            source_video=src,
        )
        # Simulate mid-flight crash state in SQLite
        db.update_job(job["id"], status="RENDERING", current_stage="RENDERING")

        app = create_app(settings)
        with TestClient(app) as client:
            completed = False
            # Termux/Android and slower CI runners may need more than 15s
            # for FFmpeg + provider fallbacks; poll for up to 180s.
            for _ in range(720):
                data = client.get(f"/api/jobs/{job['id']}").json()["job"]
                if data["status"] == "COMPLETED":
                    completed = True
                    break
                if data["status"] == "FAILED":
                    self.fail(f"Recovered job failed: {data}")
                time.sleep(0.25)
            self.assertTrue(completed, "Background worker did not recover and complete interrupted job within 180s")

    def test_telegram_webhook_requires_secret(self) -> None:
        # Unset secret -> 503
        s_unset = Settings(
            data_dir=self.base / "u",
            db_path=self.base / "u" / "u.db",
            telegram_webhook_secret="",
        )
        with TestClient(create_app(s_unset)) as c:
            r = c.post("/api/telegram/webhook", json={"message": {"text": "/status"}})
            self.assertEqual(r.status_code, 503)

        # Wrong secret -> 403, valid secret -> 200
        s_set = Settings(
            data_dir=self.base / "s",
            db_path=self.base / "s" / "s.db",
            telegram_webhook_secret="my-tg-secret",
        )
        with TestClient(create_app(s_set)) as c:
            bad = c.post(
                "/api/telegram/webhook",
                headers={"X-Telegram-Bot-Api-Secret-Token": "wrong"},
                json={"message": {"text": "/status"}},
            )
            self.assertEqual(bad.status_code, 403)
            ok = c.post(
                "/api/telegram/webhook",
                headers={"X-Telegram-Bot-Api-Secret-Token": "my-tg-secret"},
                json={"message": {"text": "/status"}},
            )
            self.assertEqual(ok.status_code, 200)


if __name__ == "__main__":
    unittest.main()
