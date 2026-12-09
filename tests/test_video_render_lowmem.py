import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from recap_studio.config import Settings
from recap_studio.database import Database
from recap_studio.pipeline import RecapPipeline
from recap_studio.renderer import hex_to_ass_bgr


class TestRealVideoRenderLowMemoryAndRecovery(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.settings = Settings(
            data_dir=base,
            db_path=base / "render.db",
            media_dir=base / "media",
            output_dir=base / "outputs",
            temp_dir=base / "tmp",
        )
        self.settings.ensure_directories()
        self.db = Database(self.settings.db_path)
        self.db.run_migrations()
        self.pipeline = RecapPipeline(self.settings, self.db)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_yellow_subtitle_hex_conversion(self) -> None:
        self.assertEqual(hex_to_ass_bgr("#FFD700"), "&H0000D7FF")

    def test_real_720p_render_crash_recovery_and_low_memory(self) -> None:
        # Simulate crash after chunk 2
        crashed = self.pipeline.create_and_run(
            title="Clockwork Sparrow",
            category="3d_animation",
            synopsis="A mechanical sparrow repairs a clocktower pendulum before midnight.",
            simulate_crash_after_chunk=2,
        )
        self.assertEqual(crashed["status"], "failed")
        self.assertEqual(crashed["completed_chunks"], 2)

        # Resume from checkpoint
        resumed = self.pipeline.retry_or_resume(crashed["id"])
        self.assertEqual(resumed["status"], "completed")
        self.assertGreaterEqual(resumed["retry_count"], 1)

        mp4 = Path(resumed["video_path"])
        self.assertTrue(mp4.exists())
        self.assertGreater(mp4.stat().st_size, 5000)

        # Verify 720p resolution and audio stream via ffprobe
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "stream=codec_type,width,height",
                "-of", "json",
                str(mp4),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        streams = json.loads(probe.stdout)["streams"]
        video_streams = [s for s in streams if s["codec_type"] == "video"]
        audio_streams = [s for s in streams if s["codec_type"] == "audio"]
        self.assertEqual(len(video_streams), 1)
        self.assertEqual(video_streams[0]["width"], 1280)
        self.assertEqual(video_streams[0]["height"], 720)
        self.assertEqual(len(audio_streams), 1)

        # Verify RAM stayed under 512 MB
        self.assertLess(resumed["peak_ram_mb"], 512.0)


if __name__ == "__main__":
    unittest.main()
