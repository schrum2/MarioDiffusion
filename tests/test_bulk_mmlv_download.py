import gzip
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import util.common_settings as common_settings


SCRIPT = Path(__file__).resolve().parents[1] / "Game_MMLV" / "bulk_mmlv_download.py"


class Response:
    status_code = 200
    content = gzip.compress(b"level data")

    def __init__(self, data):
        self.data = data

    def json(self):
        return self.data


class BulkDownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.levels = Path(self.temp.name) / "levels"
        self.levels.mkdir()
        self.metadata = Path(self.temp.name) / "metadata.json"
        self.progress = self.levels / "bulk_mmlv_download_progress.jsonl"
        self.requests = []

    def get(self, url, timeout):
        self.requests.append(url)
        if "/level/download/" in url:
            return Response({"location": "https://example.test/level"})
        if url.endswith("/level"):
            return Response({})
        return Response({"downloads": 5, "likes": 1, "dislikes": 0})

    def run_download(self, *args, answer="y", get=None):
        with patch.object(sys, "argv", [str(SCRIPT), *args, "--show_downloads"]), \
             patch("os.path.expandvars", return_value=str(self.levels)), \
             patch.object(common_settings, "MEGAMAN_METADATA_PATH", str(self.metadata)), \
             patch("requests.get", side_effect=get or self.get), \
             patch("time.sleep"), patch("builtins.input", return_value=answer):
            runpy.run_path(str(SCRIPT), run_name="__main__")

    def test_existing_levels_count_toward_target(self):
        (self.levels / "200000.mmlv").write_text("existing")
        self.run_download("--target", "2")
        self.assertEqual(len(self.requests), 3)
        self.assertTrue((self.levels / "200001.mmlv").exists())
        self.assertFalse(self.progress.exists())

    def test_resume_after_interruption_and_partial_checkpoint(self):
        def interrupted(url, timeout):
            if url.endswith("/200001"):
                raise KeyboardInterrupt()
            return self.get(url, timeout)

        with self.assertRaises(KeyboardInterrupt):
            self.run_download("--target", "2", get=interrupted)
        with self.progress.open("ab") as f:
            f.write(b'{"downloaded":')
        self.requests.clear()
        self.run_download("--target", "2")
        self.assertTrue((self.levels / "200001.mmlv").exists())
        self.assertFalse(any(url.endswith("/200000") for url in self.requests))
        self.assertFalse(self.progress.exists())

    def test_crash_after_level_write_is_counted_on_resume(self):
        replace = os.replace

        def interrupted(src, dst):
            replace(src, dst)
            if str(dst).endswith(".mmlv"):
                raise KeyboardInterrupt()

        with patch("os.replace", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                self.run_download("--target", "1")
        self.requests.clear()
        self.run_download("--target", "1")
        self.assertEqual(self.requests, [])
        self.assertFalse(self.progress.exists())
        self.assertIn("200000", json.loads(self.metadata.read_text()))

    def test_start_fresh_counts_existing_files(self):
        with self.assertRaises(KeyboardInterrupt):
            self.run_download("--target", "2", get=lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
        (self.levels / "200000.mmlv").write_text("existing")
        self.run_download("--target", "1", answer="n")
        self.assertEqual(self.requests, [])
        self.assertFalse(self.progress.exists())

    def test_resume_rejects_changed_options(self):
        with self.assertRaises(KeyboardInterrupt):
            self.run_download("--target", "2", get=lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
        with self.assertRaises(SystemExit):
            self.run_download("--target", "3")
        self.assertTrue(self.progress.exists())

    def test_force_updates_and_counts_existing_level(self):
        level = self.levels / "200000.mmlv"
        level.write_text("old")
        self.run_download("--target", "1", "--force")
        self.assertEqual(level.read_text(), "level data")
        self.assertEqual(len(self.requests), 3)
        self.assertFalse(self.progress.exists())

    def test_failed_and_rejected_levels_do_not_count(self):
        def filtered(url, timeout):
            if url.endswith("/200000"):
                response = Response({})
                response.status_code = 404
                return response
            if url.endswith("/200001"):
                return Response({"downloads": 0})
            return self.get(url, timeout)

        self.run_download("--target", "1", get=filtered)
        self.assertFalse((self.levels / "200000.mmlv").exists())
        self.assertFalse((self.levels / "200001.mmlv").exists())
        self.assertTrue((self.levels / "200002.mmlv").exists())

    def test_random_resume_does_not_repeat_tried_ids(self):
        calls = iter([200000, 200001, 200000, 200002])

        def interrupted(url, timeout):
            if url.endswith("/200001"):
                raise KeyboardInterrupt()
            return self.get(url, timeout)

        with patch("random.randint", side_effect=lambda *a: next(calls)):
            with self.assertRaises(KeyboardInterrupt):
                self.run_download("--target", "3", "--random_ids", get=interrupted)
            self.requests.clear()
            self.run_download("--target", "3", "--random_ids")
        self.assertFalse(any(url.endswith("/200000") for url in self.requests))
        self.assertTrue((self.levels / "200002.mmlv").exists())
        self.assertFalse(self.progress.exists())


if __name__ == "__main__":
    unittest.main()
