import os
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, os.path.join(os.getcwd(), "CoMEM-Agent-Inference"))

from finance_local.manifests import (  # noqa: E402
    extract_candidate_manifest_from_video,
    load_workflow_manifest,
    normalize_structured_replay,
    save_workflow_manifest,
)


class FinanceManifestTest(unittest.TestCase):
    def test_normalize_structured_replay_marks_manifest_reviewed(self):
        manifest = normalize_structured_replay(
            {
                "task_id": "invoice-reconcile",
                "steps": [
                    {
                        "timestamp": "2026-04-02T12:00:00Z",
                        "action": "login",
                        "visible_text": "Sign in to ERP A",
                        "screenshot_path": "frames/0001.png",
                    }
                ],
            }
        )

        self.assertEqual(manifest.review_status, "approved")
        self.assertEqual(manifest.steps[0].candidate_action, "login")

    def test_load_manifest_requires_review_when_enabled(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "manifest.json"
            manifest = normalize_structured_replay(
                {
                    "task_id": "invoice-reconcile",
                    "steps": [
                        {
                            "timestamp": "2026-04-02T12:00:00Z",
                            "action": "login",
                            "visible_text": "Sign in to ERP A",
                            "screenshot_path": "frames/0001.png",
                        }
                    ],
                }
            )
            manifest.review_status = "pending"
            save_workflow_manifest(manifest, path)

            with self.assertRaises(ValueError):
                load_workflow_manifest(path, require_review=True)

    def test_extract_candidate_manifest_from_frame_directory_marks_pending(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            frame_dir = Path(tmpdir) / "frames"
            frame_dir.mkdir()
            for idx, color in enumerate(((255, 255, 255), (220, 220, 220)), start=1):
                image = Image.new("RGB", (32, 32), color)
                image.save(frame_dir / f"{idx:04d}.png")

            manifest = extract_candidate_manifest_from_video(frame_dir)

            self.assertEqual(manifest.review_status, "pending")
            self.assertGreaterEqual(len(manifest.steps), 1)
            self.assertEqual(manifest.steps[0].review_status, "pending")


if __name__ == "__main__":
    unittest.main()
