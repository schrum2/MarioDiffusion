import json
import tempfile
import unittest
from pathlib import Path

from astar.astar_traversability_check import load_levels


class AStarCaptionIndependenceTests(unittest.TestCase):
    def test_dataset_scenes_load_with_rule_legacy_or_llm_caption_fields(self):
        entries = [
            {"scene": [[0]], "rule_based_caption": "Rule."},
            {"scene": [[1]], "caption": "Legacy."},
            {"scene": [[2]], "gemma_captions": ["LLM."]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "levels.json"
            path.write_text(json.dumps(entries), encoding="utf-8")

            self.assertEqual(
                load_levels(path),
                [([[0]], "Rule."), ([[1]], "Legacy."), ([[2]], None)],
            )

    def test_raw_scenes_load_without_caption_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scenes.json"
            path.write_text(json.dumps([[[0]], [[1]]]), encoding="utf-8")

            self.assertEqual(load_levels(path), [([[0]], None), ([[1]], None)])


if __name__ == "__main__":
    unittest.main()
