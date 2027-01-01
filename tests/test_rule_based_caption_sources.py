import json
import tempfile
import unittest
from pathlib import Path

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
        self.assertEqual(rule_based_caption({"llm_captions": ["LLM."]}), "")

    def test_tokenizer_builds_vocabulary_from_shared_field(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            path.write_text(json.dumps([{"rule_based_caption": "A unique platform."}]))
            tokenizer = Tokenizer()
            tokenizer.build_vocab(path)
        self.assertIn("unique", tokenizer.vocab)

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
