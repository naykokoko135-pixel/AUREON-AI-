import os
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
            edge_tts_enabled=False,
        )
        self.settings.ensure_directories()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    @unittest.skipUnless(os.getenv("EDGE_TTS_LIVE_TEST") == "1", "Live Edge Burmese TTS test disabled")
    def test_live_edge_burmese_neural_speech(self) -> None:
        settings = Settings(
            data_dir=Path(self.tmp.name),
            db_path=Path(self.tmp.name) / "live-tts.db",
            temp_dir=Path(self.tmp.name) / "live-tmp",
            edge_tts_enabled=True,
            edge_tts_voice="my-MM-NilarNeural",
            require_real_speech=True,
        )
        settings.ensure_directories()
        segments = [
            RecapSegment(
                chapter="အသံစမ်းသပ်မှု",
                text_my="မင်္ဂလာပါ။ ဒီနေ့ မြန်မာအသံ စမ်းသပ်နေပါတယ်။",
                scene_cue="voice_test",
                duration_sec=4.0,
            )
        ]
        out = BurmeseTTSService(settings).synthesize(
            "live_edge_tts_test", segments, Path(self.tmp.name) / "live-out"
        )
        self.assertTrue(out.is_real_burmese_speech)
        self.assertTrue(out.mp3_path.exists())
        self.assertGreater(out.duration_sec, 0.5)
        self.assertIn("edge_tts_", out.tts_engine_used)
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
