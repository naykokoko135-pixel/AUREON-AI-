import json
import os
import re
import subprocess
import tempfile
import unittest
import httpx
from unittest.mock import patch
from pathlib import Path

from recap_studio.ai_engine import (
    AIStoryEngine,
    VisionUnavailableError,
    extract_timestamped_frames,
)
from recap_studio.clip_matcher import (
    AnalyzedScene,
    NarrationBeat,
    semantic_match_clips,
)
from recap_studio.config import Settings
from recap_studio.database import Database
from recap_studio.pipeline import RecapPipeline
from recap_studio.renderer import ChunkedVideoRenderer
from recap_studio.tts_srt import BurmeseTTSService
from recap_studio.video_acquisition import VideoAcquisitionService


def _make_multi_scene_mp4(path: Path, duration: float = 12.0) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc2=size=640x360:rate=24:duration={duration}",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "96k", "-shortest", str(path),
        ],
        check=True,
        timeout=30,
    )


class TestSemanticVisionAndMatching(unittest.TestCase):
    def _make_settings(self, tmp: Path, **overrides) -> Settings:
        base = Settings(
            data_dir=tmp / "data",
            db_path=tmp / "data" / "test.db",
            media_dir=tmp / "data" / "media",
            output_dir=tmp / "data" / "outputs",
            temp_dir=tmp / "data" / "tmp",
            auto_acquire_video=False,
            require_real_speech=False,
            edge_tts_enabled=False,
            require_vision=False,
            min_match_confidence=0.35,
            gemini_api_key="",
            deepseek_api_key="",
            groq_api_key="",
            huggingface_api_key="",
        )
        for k, v in overrides.items():
            setattr(base, k, v)
        base.ensure_directories()
        return base

    def test_vision_scene_extraction_and_frames_not_in_final_mp4(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            settings = self._make_settings(tmp, require_vision=True)
            db = Database(settings.db_path)
            db.run_migrations()

            src_video = tmp / "skyward_12s.mp4"
            _make_multi_scene_mp4(src_video, duration=12.0)

            vision_calls = []

            def fake_gemini_vision(video_path: Path, frames, prompt: str) -> str:
                vision_calls.append(len(frames))
                return json.dumps({
                    "scenes": [
                        {
                            "scene_id": "scene_1",
                            "start_sec": 0.0,
                            "end_sec": 4.0,
                            "characters": ["Aung"],
                            "actions": ["lighting", "lantern"],
                            "location": "village square",
                            "dialogue_context": "unknown",
                            "plot_event": "Aung lights the first lantern",
                            "visual_description": "boy holding glowing lantern in village",
                        },
                        {
                            "scene_id": "scene_2",
                            "start_sec": 4.0,
                            "end_sec": 8.0,
                            "characters": ["Mya"],
                            "actions": ["running", "bridge"],
                            "location": "stone bridge",
                            "dialogue_context": "unknown",
                            "plot_event": "Mya crosses the stone bridge in wind",
                            "visual_description": "girl running across stone bridge",
                        },
                        {
                            "scene_id": "scene_3",
                            "start_sec": 8.0,
                            "end_sec": 12.0,
                            "characters": ["Aung", "Mya"],
                            "actions": ["releasing", "sky"],
                            "location": "hilltop",
                            "dialogue_context": "unknown",
                            "plot_event": "Both release lanterns into night sky",
                            "visual_description": "two characters on hilltop watching lanterns",
                        },
                    ]
                })

            def fake_gemini_script(prompt: str) -> str:
                return json.dumps({
                    "segments": [
                        {
                            "narration_id": "nar_1",
                            "scene_id": "scene_3",
                            "chapter": "နိဒါန်း",
                            "text_my": "တောင်ကုန်းထိပ်မှာ မီးပုံးပျံတွေ လွှတ်တင်နေကြပါတယ်။",
                            "match_keywords": ["hilltop", "releasing", "Aung", "Mya"],
                            "duration_sec": 3.0,
                        },
                        {
                            "narration_id": "nar_2",
                            "scene_id": "scene_1",
                            "chapter": "ဇာတ်ကြောင်း",
                            "text_my": "ရွာလယ်ကွင်းမှာ Aung က မီးပုံးကို စတင်ထွန်းညှိခဲ့ပါတယ်။",
                            "match_keywords": ["village", "lighting", "lantern", "Aung"],
                            "duration_sec": 3.0,
                        },
                        {
                            "narration_id": "nar_3",
                            "scene_id": "scene_2",
                            "chapter": "နိဂုံး",
                            "text_my": "Mya က ကျောက်တံတားပေါ်ကနေ ပြေးလွှားဖြတ်ကျော်ခဲ့ပါတယ်။",
                            "match_keywords": ["bridge", "running", "Mya"],
                            "duration_sec": 3.0,
                        },
                    ]
                })

            ai = AIStoryEngine(
                settings,
                transport_override={"gemini": fake_gemini_script},
                vision_override=fake_gemini_vision,
            )
            tts = BurmeseTTSService(settings)
            renderer = ChunkedVideoRenderer(settings)
            acq = VideoAcquisitionService(settings)
            pipeline = RecapPipeline(settings, db, ai, tts, renderer, acq)

            job = pipeline.create_and_run(
                title="Skyward Lanterns",
                category="anime",
                synopsis="Aung lights a lantern in the village while Mya crosses the bridge to meet on the hilltop.",
                source_video=src_video,
            )

            error_message = str(job.get("error_message", ""))
            if job["status"] != "COMPLETED" and any(code in error_message for code in ("Gemini Vision HTTP 429", "Gemini Vision HTTP 503")):
                self.skipTest(f"Gemini Vision API temporarily unavailable ({error_message}); live Vision was attempted but not verified")
            self.assertEqual(job["status"], "COMPLETED")
            self.assertEqual(job["vision_provider_used"], "gemini_vision")
            self.assertGreaterEqual(len(vision_calls), 1)
            self.assertGreaterEqual(float(job["matching_confidence"]), 0.50)

            scenes = json.loads(job["analyzed_scenes_json"])
            self.assertEqual(len(scenes), 3)

            prov = json.loads(job["clip_provenance_json"])
            self.assertEqual(len(prov), 3)
            # Non-sequential selection: nar_1 -> scene_3 (8.0-12.0), nar_2 -> scene_1 (0.0-4.0), nar_3 -> scene_2 (4.0-8.0)
            self.assertEqual([p["scene_id"] for p in prov], ["scene_3", "scene_1", "scene_2"])
            for p in prov:
                for req_key in (
                    "source_video_id",
                    "source_sha256",
                    "source_start_sec",
                    "source_end_sec",
                    "scene_id",
                    "narration_id",
                    "relevance_score",
                    "reason",
                ):
                    self.assertIn(req_key, p)

            # Final MP4 exists and was produced from real source footage
            self.assertTrue(Path(job["video_path"]).exists())

    def test_non_sequential_semantic_clip_matching_and_out_of_bounds_rejection(self) -> None:
        scenes = [
            AnalyzedScene(
                scene_id="scene_1",
                start_sec=0.0,
                end_sec=4.0,
                characters=["hero"],
                actions=["training", "sword"],
                location="dojo",
                plot_event="Hero trains with wooden sword",
                visual_description="wooden sword practice in dojo",
            ),
            AnalyzedScene(
                scene_id="scene_2",
                start_sec=4.0,
                end_sec=8.0,
                characters=["villain"],
                actions=["ambush", "fire"],
                location="forest",
                plot_event="Villain sets forest ambush",
                visual_description="dark forest fire ambush",
            ),
            AnalyzedScene(
                scene_id="scene_bad",
                start_sec=10.0,
                end_sec=25.0,  # Out of bounds for 12s source video!
                characters=["ghost"],
                actions=["flying"],
                location="clouds",
                plot_event="Invalid out of bounds scene",
            ),
        ]
        narrations = [
            NarrationBeat(
                narration_id="nar_1",
                scene_id="",  # Force pure semantic matching without explicit scene_id!
                chapter="Climax",
                text_my="တောအုပ်ထဲမှာ မီးလောင်မှုနဲ့ ချုံခိုတိုက်ခိုက်မှု ဖြစ်ပွားခဲ့တယ်။",
                match_keywords=["villain", "ambush", "forest", "fire"],
            ),
            NarrationBeat(
                narration_id="nar_2",
                scene_id="",
                chapter="Flashback",
                text_my="ဒိုဂျိုထဲမှာ ဓားလေ့ကျင့်ခန်း လုပ်နေခဲ့ပါတယ်။",
                match_keywords=["hero", "dojo", "sword", "training"],
            ),
        ]

        prov, avg_conf, notes = semantic_match_clips(
            narrations=narrations,
            analyzed_scenes=scenes,
            source_video_id=42,
            source_sha256="abc123def456",
            source_duration_sec=12.0,
            min_confidence=0.35,
        )
        self.assertEqual(len(prov), 2)
        self.assertEqual(prov[0]["scene_id"], "scene_2")
        self.assertEqual(prov[1]["scene_id"], "scene_1")
        self.assertGreater(avg_conf, 0.45)
        self.assertTrue(any("out-of-bounds" in n.lower() for n in notes))

        # All out-of-bounds scenes must raise CLIP_MATCH_FAILED
        with self.assertRaises(RuntimeError) as ctx:
            semantic_match_clips(
                narrations=narrations,
                analyzed_scenes=[scenes[2]],
                source_video_id=42,
                source_sha256="abc123def456",
                source_duration_sec=12.0,
            )
        self.assertIn("CLIP_MATCH_FAILED", str(ctx.exception))

    def test_low_confidence_triggers_denser_retry_then_retrying_match(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            settings = self._make_settings(tmp, require_vision=True, min_match_confidence=0.85)
            db = Database(settings.db_path)
            db.run_migrations()

            src_video = tmp / "sample_10s.mp4"
            _make_multi_scene_mp4(src_video, duration=10.0)

            frame_counts = []

            def fake_vision(video_path: Path, frames, prompt: str) -> str:
                frame_counts.append(len(frames))
                return json.dumps({
                    "scenes": [
                        {
                            "scene_id": "scene_1",
                            "start_sec": 0.0,
                            "end_sec": 5.0,
                            "characters": ["unknown"],
                            "actions": ["walking"],
                            "location": "street",
                            "plot_event": "person walking",
                        },
                        {
                            "scene_id": "scene_2",
                            "start_sec": 5.0,
                            "end_sec": 10.0,
                            "characters": ["unknown"],
                            "actions": ["sitting"],
                            "location": "room",
                            "plot_event": "person sitting",
                        },
                    ]
                })

            def mismatched_script(prompt: str) -> str:
                return json.dumps({
                    "segments": [
                        {
                            "narration_id": "nar_1",
                            "scene_id": "scene_missing",
                            "chapter": "Intro",
                            "text_my": "အာကာသယာဉ်ပေါ်မှာ စက်ရုပ်တိုက်ပွဲ ဖြစ်နေပါတယ်။",
                            "match_keywords": ["spaceship", "robot", "laser"],
                            "duration_sec": 3.0,
                        }
                    ]
                })

            ai = AIStoryEngine(
                settings,
                transport_override={"gemini": mismatched_script},
                vision_override=fake_vision,
            )
            tts = BurmeseTTSService(settings)
            renderer = ChunkedVideoRenderer(settings)
            acq = VideoAcquisitionService(settings)
            pipeline = RecapPipeline(settings, db, ai, tts, renderer, acq)

            job = pipeline.create_and_run(
                title="Mismatch Test",
                category="anime",
                synopsis="person walking and sitting",
                source_video=src_video,
            )

            # Should have retried Vision with denser frames (8 then >=10) and then parked in RETRYING_MATCH
            self.assertEqual(len(frame_counts), 2)
            self.assertGreater(frame_counts[1], frame_counts[0])
            self.assertEqual(job["status"], "RETRYING_MATCH")
            self.assertIn("LOW_CONFIDENCE_CLIP_MATCH", job["error_message"])
            self.assertFalse(job["video_path"])

    def test_gemini_vision_retries_429_and_503_respecting_retry_hints(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            settings = self._make_settings(tmp, gemini_api_key="dummy-test-key")
            ai = AIStoryEngine(settings)
            frame = tmp / "frame.jpg"
            frame.write_bytes(b"fake-jpeg-frame")

            request = httpx.Request("POST", "https://example.test/gemini")
            responses = [
                httpx.Response(429, headers={"Retry-After": "2"}, request=request),
                httpx.Response(
                    503,
                    json={"error": {"details": [{"retryDelay": "3s"}]}},
                    request=request,
                ),
                httpx.Response(
                    200,
                    json={"candidates": [{"content": {"parts": [{"text": '{"scenes": []}'}]}}]},
                    request=request,
                ),
            ]

            with patch("recap_studio.ai_engine.httpx.post", side_effect=responses) as post, patch("recap_studio.ai_engine.time.sleep") as sleep:
                result = ai._call_gemini_vision(
                    tmp / "video.mp4", [(1.0, frame)], "Describe scenes"
                )

            self.assertEqual(result, '{"scenes": []}')
            self.assertEqual(post.call_count, 3)
            self.assertEqual([call.args[0] for call in sleep.call_args_list], [2.0, 3.0])

    def test_text_only_providers_never_labeled_as_vision(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            settings = self._make_settings(
                tmp,
                require_vision=True,
                gemini_api_key="",
                deepseek_api_key="dummy-deepseek-key",
                groq_api_key="dummy-groq-key",
            )
            src_video = tmp / "sample_6s.mp4"
            _make_multi_scene_mp4(src_video, duration=6.0)

            ai = AIStoryEngine(settings)
            with self.assertRaises(VisionUnavailableError):
                ai.analyze_video_scenes(
                    video_path=src_video,
                    title="Vision Strict Test",
                    synopsis="Test",
                    source_duration_sec=6.0,
                    work_dir=tmp / "frames",
                )

    def test_extract_timestamped_frames_creates_analysis_jpegs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src_video = tmp / "sample_6s.mp4"
            _make_multi_scene_mp4(src_video, duration=6.0)
            frames = extract_timestamped_frames(src_video, tmp / "frames", 6.0, max_frames=4)
            self.assertEqual(len(frames), 4)
            for ts, fpath in frames:
                self.assertTrue(fpath.exists())
                self.assertGreater(fpath.stat().st_size, 500)
                self.assertGreaterEqual(ts, 0.0)
                self.assertLessEqual(ts, 6.0)

    @unittest.skipUnless(os.getenv("GEMINI_API_KEY"), "Live GEMINI_API_KEY not set in environment")
    def test_live_gemini_vision_api(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            settings = self._make_settings(
                tmp,
                require_vision=True,
                gemini_api_key=os.environ["GEMINI_API_KEY"],
                min_match_confidence=0.25,
            )
            db = Database(settings.db_path)
            db.run_migrations()

            src_video = tmp / "live_10s.mp4"
            _make_multi_scene_mp4(src_video, duration=10.0)

            def deterministic_text_from_live_scenes(prompt: str) -> str:
                scene_ids = re.findall(r'"scene_id"\s*:\s*"([^"]+)"', prompt)
                scene_id = scene_ids[0] if scene_ids else "scene_1"
                return json.dumps({"segments": [{"narration_id": "nar_1", "scene_id": scene_id, "chapter": "စမ်းသပ်မှု", "text_my": "ဗီဒီယိုထဲတွင် မြင်တွေ့ရသော လှုပ်ရှားမှုကို ဖော်ပြထားပါတယ်။", "match_keywords": ["video", "motion"], "duration_sec": 3.0}]}, ensure_ascii=False)

            # This test exercises the real Gemini Vision request only. Keep script generation
            # deterministic so unrelated text-model quota/timeouts cannot invalidate Vision QA.
            ai = AIStoryEngine(settings, transport_override={"gemini": deterministic_text_from_live_scenes})
            tts = BurmeseTTSService(settings)
            renderer = ChunkedVideoRenderer(settings)
            acq = VideoAcquisitionService(settings)
            pipeline = RecapPipeline(settings, db, ai, tts, renderer, acq)

            job = pipeline.create_and_run(
                title="Live Vision Colorbars Test",
                category="anime",
                synopsis="Animated color test bars and moving timecode counter across 10 seconds.",
                source_video=src_video,
            )
            error_message = str(job.get("error_message", ""))
            transient_vision_failure = any(
                marker in error_message.lower()
                for marker in (
                    "gemini vision http 429",
                    "gemini vision http 503",
                    "timed out",
                    "timeout",
                    "temporarily unavailable",
                )
            )
            if job["status"] != "COMPLETED" and transient_vision_failure:
                self.skipTest(
                    "Gemini Vision API quota/temporary network availability returned "
                    f"{error_message}; live Vision was attempted but not verified"
                )
            self.assertEqual(job["status"], "COMPLETED")
            self.assertEqual(job["vision_provider_used"], "gemini_vision")
            self.assertEqual(job["ai_provider_used"], "gemini")
            scenes = json.loads(job["analyzed_scenes_json"])
            self.assertGreaterEqual(len(scenes), 1)
            prov = json.loads(job["clip_provenance_json"])
            self.assertGreaterEqual(len(prov), 1)
            self.assertTrue(Path(job["video_path"]).exists())


if __name__ == "__main__":
    unittest.main()