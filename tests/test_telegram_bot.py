import tempfile
import unittest
from pathlib import Path

from recap_studio.config import Settings
from recap_studio.database import Database
from recap_studio.pipeline import RecapPipeline
from recap_studio.radar import DiscoveryCandidate, DiscoveryRadar
from recap_studio.telegram_bot import TelegramBotController


class _FakeFetcher:
    def fetch_all(self):
        return (
            [
                DiscoveryCandidate(
                    title="Skyward Lanterns",
                    category="anime",
                    origin_country="JP",
                    language="ja",
                    synopsis="A young courier discovers a star-compass.",
                    tags=["anime"],
                    explicit_format="animation",
                )
            ],
            ["fake_live_feed"],
            {},
        )


class TestTelegramBot(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.settings = Settings(
            data_dir=base,
            db_path=base / "tg.db",
            output_dir=base / "outputs",
            temp_dir=base / "tmp",
        )
        self.settings.ensure_directories()
        self.db = Database(self.settings.db_path)
        self.db.run_migrations()
        self.radar = DiscoveryRadar(self.db, fetcher=_FakeFetcher())
        self.pipeline = RecapPipeline(self.settings, self.db)
        self.sent = []
        self.bot = TelegramBotController(
            self.settings,
            self.db,
            self.radar,
            self.pipeline,
            sender_override=lambda chat_id, text: self.sent.append((chat_id, text)) or True,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_commands_and_notifications(self) -> None:
        help_res = self.bot.process_update({"message": {"chat": {"id": "1001"}, "text": "/start"}})
        self.assertIn("Myanmar Recap Studio Bot", help_res["reply"])

        radar_res = self.bot.process_update({"message": {"chat": {"id": "1001"}, "text": "/radar"}})
        self.assertIn("Radar Scan Complete", radar_res["reply"])

        status_res = self.bot.process_update({"message": {"chat": {"id": "1001"}, "text": "/status"}})
        self.assertIn("Media Indexed:", status_res["reply"])

        health_res = self.bot.process_update({"message": {"chat": {"id": "1001"}, "text": "/health"}})
        self.assertIn("DB=OK", health_res["reply"])
        self.assertGreaterEqual(len(self.sent), 4)


if __name__ == "__main__":
    unittest.main()
