import tempfile
import unittest
from pathlib import Path

from recap_studio.ai_engine import RecapSegment
from recap_studio.config import Settings
from recap_studio.tts_srt import BurmeseTTSService


class TestBurmeseTTSSRTAndLUFS(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.settings = Settings(
            data_dir=Path(self.tmp.name),
            db_path=Path(self.tmp.name) / "tts.db",
            temp_dir=Path(self.tmp.name) / "tmp",
        )
        self.settings.ensure_directories()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_tts_wav_mp3_srt_and_lufs(self) -> None:
        tts = BurmeseTTSService(self.settings)
        segments = [
            RecapSegment(
                chapter="အဖွင့်",
                text_my="မင်္ဂလာပါ။ Myanmar Recap Studio မှ ကြိုဆိုပါတယ်။",
                scene_cue="intro",
                duration_sec=2.5,
            ),
            RecapSegment(
                chapter="အဓိက",
                text_my="ဒီဇာတ်လမ်းဟာ စိတ်ဝင်စားစရာ ကောင်းပါတယ်။",
                scene_cue="body",
                duration_sec=2.5,
            ),
        ]
        out = tts.synthesize("testjob1", segments, Path(self.tmp.name) / "out")
        self.assertTrue(out.wav_path.exists())
        self.assertTrue(out.mp3_path.exists())
        self.assertTrue(out.srt_path.exists())
        self.assertGreater(out.mp3_path.stat().st_size, 1000)

        srt_text = out.srt_path.read_text(encoding="utf-8")
        self.assertIn("00:00:00,000 -->", srt_text)
        self.assertIn("မင်္ဂလာပါ", srt_text)
        self.assertTrue(out.lufs_passed, f"LUFS out of tolerance: {out.integrated_lufs}")


if __name__ == "__main__":
    unittest.main()
