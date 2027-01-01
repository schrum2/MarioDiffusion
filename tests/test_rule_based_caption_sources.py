import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import MM_create_ascii_captions as mm_captioner
from Game_MM2 import MarioMaker_create_ascii_captions as mm2_captioner
from split_data import caption_text, detect_caption_key
from tokenizer import Tokenizer
from util.caption_sources import rule_based_caption


ROOT = Path(__file__).resolve().parents[1]


class RuleBasedCaptionSourcesTests(unittest.TestCase):
    def test_shared_field_takes_precedence_over_legacy_formats(self):
        sample = {"rule_based_caption": "New caption.", "caption": "Old caption.",
                  "deterministic_captions": ["Older caption."]}
        self.assertEqual(rule_based_caption(sample), "New caption.")
        self.assertEqual(detect_caption_key([sample]), "rule_based_caption")
        self.assertEqual(caption_text(sample, "rule_based_caption"), "new caption.")
        self.assertEqual(rule_based_caption({"caption": "Legacy."}), "Legacy.")
        self.assertEqual(rule_based_caption({"deterministic_captions": ["Legacy list."]}),
                         "Legacy list.")
        self.assertEqual(caption_text({"caption": "Legacy."}, "rule_based_caption"),
                         "legacy.")
        self.assertEqual(rule_based_caption({"llm_captions": ["LLM."]}), "")

    def test_tokenizer_builds_vocabulary_from_shared_field(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            path.write_text(json.dumps([{"rule_based_caption": "A unique platform."}]))
            tokenizer = Tokenizer()
            tokenizer.build_vocab(path)
        self.assertIn("unique", tokenizer.vocab)

    def test_keyed_generators_write_one_shared_caption(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            source = Path(directory) / "source.json"
            source.write_text(json.dumps([{"scene": [[0]], "llm_captions": ["LLM."]}]))
            with patch.object(mm_captioner, "assign_caption", return_value="Rule."):
                mm_captioner.save_level_data(
                    json.loads(source.read_text()), ROOT / "Game_MM" / "MM.json", path,
                    False, False, caption_mode="keyed")
            sample = json.loads(path.read_text())[0]
            self.assertEqual(sample["rule_based_caption"], "Rule.")
            self.assertEqual(sample["llm_captions"], ["LLM."])
            with patch.object(mm2_captioner, "assign_caption", return_value="Rule."):
                mm2_captioner.generate_captions(
                    source, ROOT / "Game_MM2" / "mm2_tileset_we.json", path, caption_mode="keyed")
            sample = json.loads(path.read_text())[0]
            self.assertEqual(sample["rule_based_caption"], "Rule.")
            self.assertEqual(sample["llm_captions"], ["LLM."])

    def test_batch_types_route_to_expected_data(self):
        train = (ROOT / "batch" / "train-diffusion.bat").read_text()
        evaluate = (ROOT / "batch" / "evaluate_caption_adherence_multi.bat").read_text()
        for source in (train, evaluate):
            self.assertNotIn('"deterministic" set', source)
        self.assertIn('if /I "%TYPE%"=="negative" set DATA_CAPTION_TYPE=regular', train)
        self.assertIn('if /I "%TYPE%"=="mixed" set DATA_CAPTION_TYPE=llm', train)
        self.assertIn('if /I "%TYPE%"=="negative" set DATA_TYPE=regular', evaluate)
        self.assertIn('if /I "%TYPE%"=="mixed" set DATA_TYPE=llm', evaluate)
        self.assertNotIn("--deterministic_caption_key", train)


if __name__ == "__main__":
    unittest.main()
