import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import MM_create_ascii_captions as mm_captioner
import create_ascii_captions as mario_captioner
import LR_create_ascii_captions as lr_captioner
from generate_prompt_level_pairs import collect_captions
from Game_MM2 import MarioMaker_create_ascii_captions as mm2_captioner
from Game_MM2 import MarioMaker_llm_captions as mm2_llm
from split_data import caption_text, detect_caption_key
from tokenizer import Tokenizer
from util.caption_sources import (
    has_llm_caption_sources, rule_based_caption, rule_based_caption_key,
)


ROOT = Path(__file__).resolve().parents[1]


class RuleBasedCaptionSourcesTests(unittest.TestCase):
    def test_shared_field_takes_precedence_over_legacy_formats(self):
        sample = {"rule_based_caption": "New caption.", "caption": "Old caption."}
        self.assertEqual(rule_based_caption(sample), "New caption.")
        self.assertEqual(rule_based_caption_key(sample), "rule_based_caption")
        self.assertEqual(detect_caption_key([sample]), "rule_based_caption")
        self.assertEqual(caption_text(sample, "rule_based_caption"), "new caption.")
        self.assertEqual(rule_based_caption({"caption": "Legacy."}), "Legacy.")
        self.assertEqual(rule_based_caption_key({"caption": "Legacy."}), "caption")
        self.assertEqual(caption_text({"caption": "Legacy."}, "rule_based_caption"),
                         "legacy.")
        self.assertEqual(rule_based_caption({"llm_captions": ["LLM."]}), "")
        self.assertTrue(has_llm_caption_sources([{"gemma_captions": ["LLM."]}]))
        self.assertTrue(has_llm_caption_sources([{"caption_source_key": "qwen_captions"}]))
        self.assertFalse(has_llm_caption_sources([
            {"rule_based_caption": "Rule.", "shuffled_captions": ["Shuffle."]},
            {"caption": "Legacy."},
        ]))

    def test_tokenizer_builds_vocabulary_from_shared_field(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            path.write_text(json.dumps([{"rule_based_caption": "A unique platform."}]))
            tokenizer = Tokenizer()
            tokenizer.build_vocab(path)
        self.assertIn("unique", tokenizer.vocab)

    def test_prompt_pairs_only_collect_explicit_caption_sources(self):
        entries = [
            {
                "rule_based_caption": "Rule caption.",
                "caption": "Legacy caption.",
                "gemma_captions": ["Gemma one.", "Gemma two."],
                "caption_version": "v1",
            },
            {"caption": "Legacy only."},
        ]
        self.assertEqual(
            collect_captions(entries, ["rule_based_caption", "gemma_captions"]),
            [
                ("Rule caption.", "rule_based_caption", 0, 0),
                ("Gemma one.", "gemma_captions", 0, 0),
                ("Gemma two.", "gemma_captions", 0, 1),
                ("Legacy only.", "caption", 1, 0),
            ],
        )

    def test_mm2_llm_writer_uses_keyed_lists_and_resumes_by_key(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            output = Path(directory) / "output.json"
            path.write_text(json.dumps([{"name": "scene", "scene": [[0, 0], [0, 0]],
                                         "rule_based_caption": "Rule."}]))
            kwargs = dict(dataset_path=path, tileset_path=ROOT / "Game_MM2" / "mm2_tileset_we.json",
                          output_path=output, model="test-model", url="", timeout=1, retries=0,
                          num_captions=2, prompt_log_file=str(Path(directory) / "prompt.txt"))
            with patch.object(mm2_llm, "ensure_ollama_model"), \
                 patch.object(mm2_llm, "call_ollama", return_value='["One.", "Two."]') as call:
                mm2_llm.generate_captions(**kwargs)
                mm2_llm.generate_captions(**kwargs)
            entry = json.loads(output.read_text())[0]
            self.assertEqual(entry["test-model_captions"], ["One.", "Two."])
            self.assertEqual(entry["rule_based_caption"], "Rule.")
            self.assertNotIn("caption1", entry)
            self.assertEqual(call.call_count, 1)
            with patch.object(mm2_llm, "ensure_ollama_model"), \
                 patch.object(mm2_llm, "call_ollama", return_value='["Custom.", "Source."]'):
                mm2_llm.generate_captions(**kwargs, caption_key="custom_captions")
            entry = json.loads(output.read_text())[0]
            self.assertEqual(entry["custom_captions"], ["Custom.", "Source."])
            self.assertEqual(entry["test-model_captions"], ["One.", "Two."])

    def test_mario_and_lr_generators_write_shared_field(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            for module, tileset in ((mario_captioner, ROOT / "Game_Mario" / "Mario.json"),
                                    (lr_captioner, ROOT / "Game_LR" / "LR.json")):
                with self.subTest(module=module.__name__), \
                     patch.object(module, "extract_tileset", return_value=(None, {}, {}, {})), \
                     patch.object(module, "assign_caption", return_value="Rule."):
                    module.save_level_data([[[0]]], tileset, path, False, False)
                    entry = json.loads(path.read_text())[0]
                    self.assertEqual(entry["rule_based_caption"], "Rule.")
                    self.assertNotIn("caption", entry)

    def test_generators_write_one_shared_caption(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            source = Path(directory) / "source.json"
            source.write_text(json.dumps([{"scene": [[0]], "llm_captions": ["LLM."]}]))
            with patch.object(mm_captioner, "assign_caption", return_value="Rule."):
                mm_captioner.save_level_data(
                    json.loads(source.read_text()), ROOT / "Game_MM" / "MM.json", path,
                    False, False)
            sample = json.loads(path.read_text())[0]
            self.assertEqual(sample["rule_based_caption"], "Rule.")
            self.assertEqual(sample["llm_captions"], ["LLM."])
            with patch.object(mm2_captioner, "assign_caption", return_value="Rule."):
                mm2_captioner.generate_captions(
                    source, ROOT / "Game_MM2" / "mm2_tileset_we.json", path)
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
        self.assertIn('if /I "%TYPE%"=="llm" set "RULE_BASED_FLAG=--llm_only"', train)


if __name__ == "__main__":
    unittest.main()
