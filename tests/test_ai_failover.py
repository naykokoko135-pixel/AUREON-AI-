import json
import tempfile
import unittest
from pathlib import Path

from recap_studio.ai_engine import AIStoryEngine, evaluate_hallucination
from recap_studio.config import Settings


class TestAIFailoverAndHallucination(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.settings = Settings(data_dir=Path(self.tmp.name), db_path=Path(self.tmp.name) / "a.db")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_failover_chain_gemini_deepseek_to_groq(self) -> None:
        valid_payload = json.dumps({
            "segments": [
                {
                    "chapter": "အဖွင့်",
                    "text_my": "Skyward Lanterns ဇာတ်လမ်းမှာ လူငယ်တစ်ဦးက ကြယ်ပြမြေပုံကို ရှာတွေ့ခဲ့ပါတယ်။",
                    "scene_cue": "intro",
                    "duration_sec": 3.0,
                }
            ]
        })

        def fail_provider(_: str) -> str:
            raise RuntimeError("Simulated 429 rate limit")

        engine = AIStoryEngine(
            self.settings,
            transport_override={
                "gemini": fail_provider,
                "deepseek": fail_provider,
                "groq": lambda _: valid_payload,
                "huggingface": fail_provider,
            },
        )
        res = engine.generate_recap(
            title="Skyward Lanterns",
            category="anime",
            synopsis="A young courier discovers a star-compass.",
        )
        self.assertEqual(res.provider, "groq")
        self.assertEqual(res.failover_chain, ["gemini", "deepseek", "groq"])
        self.assertTrue(res.hallucination_passed)
        self.assertGreaterEqual(res.hallucination_score, 0.7)

    def test_hallucination_detector_flags_ungrounded_entities(self) -> None:
        score, passed, notes = evaluate_hallucination(
            source_text="A young courier finds a lantern.",
            generated_text="မင်းသား Godzilla နဲ့ Voldemort တို့ 9999 ကြိမ် တိုက်ခိုက်ကြပါတယ်။",
            title="Skyward Lanterns",
        )
        self.assertFalse(passed)
        self.assertLess(score, 0.7)
        self.assertTrue(any("Ungrounded" in n for n in notes))


if __name__ == "__main__":
    unittest.main()
