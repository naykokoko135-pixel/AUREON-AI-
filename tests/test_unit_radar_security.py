import tempfile
import unittest
from pathlib import Path

from recap_studio.database import Database
from recap_studio.radar import (
    DiscoveryCandidate,
    DiscoveryRadar,
    classify_media_format,
    compute_file_sha256,
    is_indian_production,
)
from recap_studio.security import SlidingWindowRateLimiter, TokenManager, verify_credentials


class TestRadarAndSecurity(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Database(Path(self.tmp.name) / "test.db")
        self.db.run_migrations()
        self.radar = DiscoveryRadar(self.db)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_indian_exclusion(self) -> None:
        bollywood = DiscoveryCandidate(
            title="Mumbai Thunder",
            category="international_movie",
            origin_country="IN",
            language="hi",
            synopsis="A Bollywood action thriller.",
            genres=["Bollywood", "Action"],
        )
        self.assertTrue(is_indian_production(bollywood))
        res = self.radar.process_candidate(bollywood)
        self.assertFalse(res["accepted"])
        self.assertEqual(res["reason"], "excluded_indian_production")

    def test_live_action_vs_animation_classification(self) -> None:
        live_action_labeled_anime = DiscoveryCandidate(
            title="Tokyo Detective Starring",
            category="anime",
            origin_country="JP",
            language="ja",
            synopsis="A live-action thriller starring veteran actors filmed in Tokyo.",
            genres=["Thriller"],
            tags=["live-action"],
        )
        self.assertEqual(classify_media_format(live_action_labeled_anime), "live_action")
        res = self.radar.process_candidate(live_action_labeled_anime)
        self.assertFalse(res["accepted"])
        self.assertEqual(res["reason"], "misclassified_live_action_as_animation")

    def test_sha256_duplicate_detection(self) -> None:
        sample_file = Path(self.tmp.name) / "clip.bin"
        sample_file.write_bytes(b"myanmar-recap-studio-test-bytes")
        digest = compute_file_sha256(sample_file)
        self.assertEqual(len(digest), 64)

        cand = DiscoveryCandidate(
            title="Skyward Lanterns",
            category="anime",
            origin_country="JP",
            language="ja",
            synopsis="Courier discovers ancient star-compass.",
            tags=["anime"],
            file_path=sample_file,
        )
        first = self.radar.process_candidate(cand)
        second = self.radar.process_candidate(cand)
        self.assertTrue(first["accepted"])
        self.assertFalse(second["accepted"])
        self.assertEqual(second["reason"], "duplicate_sha256")

    def test_security_tokens_and_rate_limiter(self) -> None:
        tm = TokenManager("super-secret-key-for-tests", ttl_seconds=60)
        token = tm.create_token("admin")
        self.assertEqual(tm.verify_token(token), "admin")
        self.assertIsNone(tm.verify_token(token + "tamper"))
        self.assertTrue(verify_credentials("admin", "pw123", "admin", "pw123"))
        self.assertFalse(verify_credentials("admin", "wrong", "admin", "pw123"))

        limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60)
        self.assertTrue(limiter.allow("127.0.0.1"))
        self.assertTrue(limiter.allow("127.0.0.1"))
        self.assertFalse(limiter.allow("127.0.0.1"))


if __name__ == "__main__":
    unittest.main()
