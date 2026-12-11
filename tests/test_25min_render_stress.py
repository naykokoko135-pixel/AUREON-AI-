"""Opt-in 25-minute 720p renderer stress test using generated test-pattern footage.

This validates renderer duration/chunking/export only. It does NOT validate
Gemini story matching, real movie footage, or Render's 512 MB container limit.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from recap_studio.ai_engine import RecapSegment
from recap_studio.config import Settings
from recap_studio.renderer import ChunkedVideoRenderer


DURATION = 25 * 60
CHUNK = 15


def run(cmd: list[str], timeout: int = 3600) -> None:
    subprocess.run(cmd, check=True, timeout=timeout)


def srt_time(seconds: int) -> str:
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d},000"


class Test25MinuteRenderStress(unittest.TestCase):
    def test_full_25_minute_720p_export(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mrs-25min-") as tmp:
            root = Path(tmp)
            source = root / "generated_test_pattern.mp4"
            narration = root / "narration.wav"
            srt = root / "captions.srt"
            output = root / "recap_25min_720p.mp4"
            work = root / "chunks"
            settings = Settings(
                data_dir=root,
                db_path=root / "db.sqlite",
                media_dir=root / "media",
                output_dir=root / "outputs",
                temp_dir=root / "tmp",
                render_width=1280,
                render_height=720,
                render_fps=24,
                chunk_duration_sec=CHUNK,
                subtitle_font_path="/usr/share/fonts/truetype/noto/NotoSansMyanmar-Regular.ttf",
                subtitle_font_name="Noto Sans Myanmar",
            )
            settings.ensure_directories()

            # A moving FFmpeg test pattern, not a still image or a real film.
            run([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", f"testsrc2=size=1280x720:rate=24:duration={DURATION}",
                "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "32",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(source),
            ])
            # 25-minute audio bed to ensure the exported MP4 has a full-length audio stream.
            run([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", f"sine=frequency=220:sample_rate=16000:duration={DURATION}",
                "-ac", "1", "-c:a", "pcm_s16le", str(narration),
            ])

            count = DURATION // CHUNK
            segments = [
                RecapSegment(
                    chapter=f"Chapter {i + 1}",
                    text_my="စမ်းသပ်ရန် မြန်မာစာ အသံနှင့် စာတန်း။",
                    scene_cue=f"test_scene_{i + 1}",
                    duration_sec=float(CHUNK),
                    scene_id=f"test_scene_{i + 1}",
                    narration_id=f"narration_{i + 1}",
                )
                for i in range(count)
            ]
            provenance = [
                {
                    "segment_index": i,
                    "chapter": f"Chapter {i + 1}",
                    "scene_cue": f"test_scene_{i + 1}",
                    "source_start_sec": float(i * CHUNK),
                    "source_end_sec": float((i + 1) * CHUNK),
                    "duration_sec": float(CHUNK),
                }
                for i in range(count)
            ]
            with srt.open("w", encoding="utf-8") as handle:
                for i in range(count):
                    start = i * CHUNK
                    end = (i + 1) * CHUNK
                    handle.write(
                        f"{i + 1}\\n{srt_time(start)} --> {srt_time(end)}\\n"
                        "စမ်းသပ်ရန် မြန်မာစာ စာတန်း။\\n\\n"
                    )

            result = ChunkedVideoRenderer(settings).render(
                job_id="25min-stress",
                title="25-Minute Renderer Stress Test",
                segments=segments,
                narration_wav=narration,
                srt_path=srt,
                output_mp4=output,
                work_dir=work,
                source_video=source,
                aspect_ratio="16:9",
                provenance=provenance,
            )
            self.assertTrue(output.exists())
            self.assertEqual(result.width, 1280)
            self.assertEqual(result.height, 720)
            self.assertEqual(result.chunks_rendered, count)
            self.assertGreaterEqual(result.duration_sec, DURATION - 2)
            self.assertLessEqual(result.duration_sec, DURATION + 2)
            self.assertTrue(result.has_audio)

            published_output = Path.cwd() / "25min-render-output.mp4"
            shutil.copy2(output, published_output)

            report = {
                "status": "PASS",
                "test_source": "generated FFmpeg moving test pattern (not movie footage)",
                "target_duration_sec": DURATION,
                "output_duration_sec": round(result.duration_sec, 2),
                "resolution": f"{result.width}x{result.height}",
                "chunks_rendered": result.chunks_rendered,
                "peak_python_rss_mb": result.peak_ram_mb,
                "output_bytes": output.stat().st_size,
                "output_file": str(published_output),
                "note": "GitHub runner result; not proof of Render 512 MB container memory.",
            }
            Path(os.getenv("STRESS_REPORT_PATH", "25min-render-summary.json")).write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
