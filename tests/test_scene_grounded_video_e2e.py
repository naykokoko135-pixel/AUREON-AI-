"""Scene-grounded video-only E2E: moving source footage -> scene matching -> Burmese TTS/SRT -> MP4.

The source is generated moving QA footage, not copyrighted movie material.
Vision and script responses are deterministic fixtures; Edge TTS is live and must
produce real Burmese speech. Live Gemini Vision is covered by the separate CI test.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from recap_studio.ai_engine import AIStoryEngine
from recap_studio.config import Settings
from recap_studio.database import Database
from recap_studio.pipeline import RecapPipeline


class TestSceneGroundedVideoE2E(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.repo_root = Path(__file__).resolve().parent.parent
        self.settings = Settings(
            data_dir=self.base / "data",
            db_path=self.base / "data" / "e2e.db",
            media_dir=self.base / "data" / "media",
            output_dir=self.base / "data" / "outputs",
            temp_dir=self.base / "data" / "tmp",
            auth_enabled=False,
            auto_acquire_video=False,
            require_vision=True,
            require_real_speech=True,
            edge_tts_enabled=True,
            edge_tts_voice="my-MM-NilarNeural",
            gemini_api_key="",
            deepseek_api_key="",
            groq_api_key="",
            huggingface_api_key="",
            min_match_confidence=0.35,
            render_width=1280,
            render_height=720,
            render_fps=24,
            chunk_duration_sec=15,
            subtitle_color_hex="#FFD700",
        )
        self.settings.ensure_directories()
        self.db = Database(self.settings.db_path)
        self.db.run_migrations()
        self.source = self.base / "moving_scene_source.mp4"
        vf = (
            "drawbox=x='mod(t*100,1000)':y=90:w=130:h=130:color=red:t=fill:enable='between(t,0,3.9)',"
            "drawbox=x='mod(t*100,1000)':y=290:w=130:h=130:color=blue:t=fill:enable='between(t,4,7.9)',"
            "drawbox=x='mod(t*100,1000)':y=490:w=130:h=130:color=green:t=fill:enable='between(t,8,11.9)'"
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=24:duration=12",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=12",
                "-vf", vf,
                "-c:v", "libx264", "-preset", "ultrafast", "-threads", "2",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
                str(self.source),
            ],
            check=True,
            timeout=90,
        )

        scene_data = {
            "scenes": [
                {
                    "scene_id": "scene_red",
                    "start_sec": 0.0,
                    "end_sec": 4.0,
                    "characters": ["red ball"],
                    "actions": ["moves", "rolling"],
                    "location": "upper field",
                    "dialogue_context": "unknown",
                    "plot_event": "A red ball moves across the upper field.",
                    "visual_description": "red moving object in upper part of frame",
                },
                {
                    "scene_id": "scene_blue",
                    "start_sec": 4.0,
                    "end_sec": 8.0,
                    "characters": ["blue ball"],
                    "actions": ["moves", "rolling"],
                    "location": "middle field",
                    "dialogue_context": "unknown",
                    "plot_event": "A blue ball moves across the middle field.",
                    "visual_description": "blue moving object in middle part of frame",
                },
                {
                    "scene_id": "scene_green",
                    "start_sec": 8.0,
                    "end_sec": 12.0,
                    "characters": ["green ball"],
                    "actions": ["moves", "rolling"],
                    "location": "lower field",
                    "dialogue_context": "unknown",
                    "plot_event": "A green ball moves across the lower field.",
                    "visual_description": "green moving object in lower part of frame",
                },
            ]
        }
        self.vision_calls = []

        def vision_override(video_path, frames, prompt):
            self.vision_calls.append({"video": str(video_path), "frames": len(frames), "prompt": prompt})
            return json.dumps(scene_data)

        script = {
            "segments": [
                {
                    "narration_id": "nar_red",
                    "scene_id": "scene_red",
                    "chapter": "အစပိုင်း",
                    "text_my": "အနီရောင်ဘောလုံးလေးက အပေါ်ဘက်မှာ စတင်လှုပ်ရှားလာပါတယ်။",
                    "match_keywords": ["red", "ball", "moves", "upper"],
                    "duration_sec": 4.0,
                },
                {
                    "narration_id": "nar_blue",
                    "scene_id": "scene_blue",
                    "chapter": "အလယ်ပိုင်း",
                    "text_my": "အဲဒီနောက် အပြာရောင်ဘောလုံးလေးက အလယ်ပိုင်းကို ရွေ့လျားလာပါတယ်။",
                    "match_keywords": ["blue", "ball", "moves", "middle"],
                    "duration_sec": 4.0,
                },
                {
                    "narration_id": "nar_green",
                    "scene_id": "scene_green",
                    "chapter": "နောက်ဆုံးပိုင်း",
                    "text_my": "နောက်ဆုံးမှာ အစိမ်းရောင်ဘောလုံးလေးက အောက်ဘက်မှာ ရွေ့လျားသွားပါတယ်။",
                    "match_keywords": ["green", "ball", "moves", "lower"],
                    "duration_sec": 4.0,
                },
            ]
        }
        self.ai = AIStoryEngine(
            self.settings,
            transport_override={"gemini": lambda prompt: json.dumps(script, ensure_ascii=False)},
            vision_override=vision_override,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_moving_video_to_scene_matched_burmese_narration_srt_and_mp4(self) -> None:
        pipeline = RecapPipeline(self.settings, self.db, ai_engine=self.ai)
        result = pipeline.create_and_run(
            title="Moving Scene E2E QA",
            category="3d_animation",
            synopsis=(
                "A red ball moves in the upper field, followed by a blue ball in the middle "
                "and a green ball in the lower field."
            ),
            source_video=self.source,
            aspect_ratio="16:9",
        )

        self.assertEqual(result["status"], "COMPLETED", result.get("error_message"))
        self.assertEqual(len(self.vision_calls), 1)
        self.assertGreaterEqual(self.vision_calls[0]["frames"], 3)
        self.assertEqual(result["vision_provider_used"], "gemini_vision")
        self.assertEqual(result["is_real_burmese_speech"], 1)
        self.assertTrue(str(result["tts_engine_used"]).startswith("edge_tts_"))
        self.assertGreaterEqual(float(result["hallucination_score"]), 0.7)
        self.assertGreater(float(result["matching_confidence"]), 0.35)

        provenance = json.loads(result["clip_provenance_json"])
        self.assertEqual([p["scene_id"] for p in provenance], ["scene_red", "scene_blue", "scene_green"])
        self.assertEqual(len(provenance), 3)
        for item in provenance:
            self.assertGreaterEqual(item["source_start_sec"], 0.0)
            self.assertLessEqual(item["source_end_sec"], 12.0)
            self.assertGreater(item["source_end_sec"], item["source_start_sec"])

        video = Path(result["video_path"])
        audio = Path(result["audio_path"])
        srt = Path(result["srt_path"])
        self.assertTrue(video.is_file() and video.stat().st_size > 5000)
        self.assertTrue(audio.is_file() and audio.stat().st_size > 500)
        self.assertTrue(srt.is_file() and srt.stat().st_size > 100)
        srt_text = srt.read_text(encoding="utf-8")
        self.assertIn("အနီရောင်", srt_text)
        self.assertIn("အပြာရောင်", srt_text)
        self.assertIn("အစိမ်းရောင်", srt_text)

        probe = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration:stream=codec_type,width,height",
                "-of", "json", str(video),
            ],
            capture_output=True, text=True, check=True, timeout=30,
        )
        streams = json.loads(probe.stdout)["streams"]
        video_streams = [s for s in streams if s["codec_type"] == "video"]
        audio_streams = [s for s in streams if s["codec_type"] == "audio"]
        self.assertEqual(len(video_streams), 1)
        self.assertEqual((video_streams[0]["width"], video_streams[0]["height"]), (1280, 720))
        self.assertEqual(len(audio_streams), 1)
        self.assertLess(float(result["peak_ram_mb"]), 512.0)

        report = {
            "status": "PASS",
            "source": "generated moving video QA footage; not a movie",
            "vision_and_script": "deterministic fixtures; live Gemini tested separately in CI",
            "tts": result["tts_engine_used"],
            "real_burmese_speech": True,
            "scene_ids_matched_in_order": [p["scene_id"] for p in provenance],
            "matching_confidence": result["matching_confidence"],
            "resolution": "1280x720",
            "output_video_duration_sec": float(json.loads(probe.stdout)["format"]["duration"]),
            "peak_python_rss_mb": result["peak_ram_mb"],
            "artifacts": {
                "video": "scene-grounded-e2e-output.mp4",
                "audio": "scene-grounded-e2e-output.mp3",
                "subtitles": "scene-grounded-e2e-output.srt",
            },
        }
        shutil.copy2(video, self.repo_root / "scene-grounded-e2e-output.mp4")
        shutil.copy2(audio, self.repo_root / "scene-grounded-e2e-output.mp3")
        shutil.copy2(srt, self.repo_root / "scene-grounded-e2e-output.srt")
        (self.repo_root / "scene-grounded-e2e-summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    unittest.main()
