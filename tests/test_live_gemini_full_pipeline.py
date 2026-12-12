"""Live Gemini Vision + Gemini script + Burmese TTS + video render pipeline test.

Uses generated moving QA footage (not a movie) so no copyrighted media is involved.
Both Gemini Vision and Gemini text generation must use the live API; no fixtures.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from recap_studio.config import Settings
from recap_studio.database import Database
from recap_studio.pipeline import RecapPipeline


class TestLiveGeminiPortraitPipeline(unittest.TestCase):
    def setUp(self) -> None:
        if not __import__("os").getenv("GEMINI_API_KEY"):
            self.skipTest("GEMINI_API_KEY secret is not configured")
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.settings = Settings(
            data_dir=self.base / "data",
            db_path=self.base / "data" / "live-e2e.db",
            media_dir=self.base / "data" / "media",
            output_dir=self.base / "data" / "outputs",
            temp_dir=self.base / "data" / "tmp",
            auth_enabled=False,
            auto_acquire_video=False,
            require_vision=True,
            require_real_speech=True,
            edge_tts_enabled=True,
            edge_tts_voice="my-MM-NilarNeural",
            min_match_confidence=0.15,
            render_width=720,
            render_height=1280,
            render_fps=24,
            chunk_duration_sec=15,
            max_ram_mb=512,
            subtitle_color_hex="#FFD700",
        )
        self.settings.ensure_directories()
        self.db = Database(self.settings.db_path)
        self.db.run_migrations()
        self.source = self.base / "live_moving_source.mp4"
        vf = (
            "drawbox=x=0:y=0:w=1280:h=720:color=red:t=fill:enable='between(t,0,4.99)',"
            "drawbox=x=0:y=0:w=1280:h=720:color=blue:t=fill:enable='between(t,5,9.99)',"
            "drawbox=x=0:y=0:w=1280:h=720:color=green:t=fill:enable='between(t,10,14.99)',"
            "drawbox=x='mod(t*120,1100)':y=260:w=150:h=150:color=white:t=fill:enable='between(t,0,14.99)',"
            "drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:text='SCENE ONE RED':fontcolor=white:fontsize=64:x=(w-text_w)/2:y=80:box=1:boxcolor=black@0.6:enable='between(t,0,4.99)',"
            "drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:text='SCENE TWO BLUE':fontcolor=white:fontsize=64:x=(w-text_w)/2:y=80:box=1:boxcolor=black@0.6:enable='between(t,5,9.99)',"
            "drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:text='SCENE THREE GREEN':fontcolor=white:fontsize=64:x=(w-text_w)/2:y=80:box=1:boxcolor=black@0.6:enable='between(t,10,14.99)'"
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=24:duration=15",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=15",
                "-vf", vf, "-c:v", "libx264", "-preset", "ultrafast", "-threads", "2",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(self.source),
            ],
            check=True,
            timeout=90,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_live_gemini_vision_to_live_gemini_script_to_burmese_mp4(self) -> None:
        pipeline = RecapPipeline(self.settings, self.db)
        synopsis = (
            "A simple visual test video contains three moving colored rectangles in order: "
            "a red rectangle in the upper area, then a blue rectangle in the middle area, "
            "then a green rectangle in the lower area. Describe only visible events."
        )
        result = pipeline.create_and_run(
            title="Three Moving Colors Live AI QA",
            category="3d_animation",
            synopsis=synopsis,
            source_video=self.source,
            aspect_ratio="9:16",
        )
        self.assertEqual(result["status"], "COMPLETED", result.get("error_message"))
        self.assertEqual(result["vision_provider_used"], "gemini_vision")
        self.assertEqual(result["ai_provider_used"], "gemini")
        self.assertEqual(result["is_real_burmese_speech"], 1)
        self.assertTrue(str(result["tts_engine_used"]).startswith("edge_tts_"))
        self.assertGreaterEqual(float(result["hallucination_score"]), 0.70)

        scenes = json.loads(result["analyzed_scenes_json"])
        self.assertGreaterEqual(len(scenes), 2)
        for scene in scenes:
            self.assertGreaterEqual(float(scene["start_sec"]), 0.0)
            self.assertLessEqual(float(scene["end_sec"]), 15.0)
            self.assertGreater(float(scene["end_sec"]), float(scene["start_sec"]))

        provenance = json.loads(result["clip_provenance_json"])
        self.assertGreaterEqual(len(provenance), 2)
        for item in provenance:
            self.assertGreaterEqual(float(item["source_start_sec"]), 0.0)
            self.assertLessEqual(float(item["source_end_sec"]), 15.0)
            self.assertGreater(float(item["source_end_sec"]), float(item["source_start_sec"]))

        video = Path(result["video_path"])
        audio = Path(result["audio_path"])
        srt = Path(result["srt_path"])
        self.assertTrue(video.is_file() and video.stat().st_size > 5000)
        self.assertTrue(audio.is_file() and audio.stat().st_size > 500)
        self.assertTrue(srt.is_file() and srt.stat().st_size > 100)
        srt_text = srt.read_text(encoding="utf-8")
        self.assertRegex(srt_text, r"[\u1000-\u109F]")

        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration:stream=codec_type,width,height",
             "-of", "json", str(video)],
            capture_output=True, text=True, check=True, timeout=30,
        )
        streams = json.loads(probe.stdout)["streams"]
        v = [s for s in streams if s["codec_type"] == "video"]
        a = [s for s in streams if s["codec_type"] == "audio"]
        self.assertEqual(len(v), 1)
        self.assertEqual((v[0]["width"], v[0]["height"]), (720, 1280))
        self.assertEqual(len(a), 1)
        self.assertLess(float(result["peak_ram_mb"]), 512.0)

        report = {
            "status": "PASS",
            "vision_provider": result["vision_provider_used"],
            "script_provider": result["ai_provider_used"],
            "scene_count": len(scenes),
            "matched_clip_count": len(provenance),
            "tts_engine": result["tts_engine_used"],
            "real_burmese_speech": True,
            "hallucination_score": result["hallucination_score"],
            "output_resolution": "720x1280",
            "output_duration_sec": float(json.loads(probe.stdout)["format"]["duration"]),
            "peak_python_rss_mb": result["peak_ram_mb"],
            "source": "generated moving QA footage, not copyrighted movie footage",
        }
        root = Path(__file__).resolve().parent.parent
        shutil.copy2(video, root / "live-gemini-e2e.mp4")
        shutil.copy2(audio, root / "live-gemini-e2e.mp3")
        shutil.copy2(srt, root / "live-gemini-e2e.srt")
        (root / "live-gemini-e2e-report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    unittest.main()
