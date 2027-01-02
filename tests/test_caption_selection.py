import importlib.util
import unittest
from unittest.mock import patch


if importlib.util.find_spec("torch"):
    from level_dataset import LevelDataset


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed")
class CaptionSelectionTests(unittest.TestCase):
    def test_multiple_caption_selection_ignores_numbered_fields(self):
        sample = {"scene": [[0]], "caption": "rule.", "caption1": "obsolete.",
                  "llm_captions": ["one.", "two."]}
        dataset = LevelDataset(data_as_list=[sample], shuffle=False, mode="text",
                               augment=False, multiple_captions=True)
        self.assertEqual(dataset._caption_options(sample), ["rule.", "one.", "two."])

    def test_mixed_source_caps_short_llm_pools_and_shuffles_deterministic_caption(self):
        sample = {
            "scene": [[0]],
            "qwen_captions": ["one LLM caption."],
            "gemma_captions": [f"LLM caption {index}." for index in range(5)],
            "rule_based_caption": "first phrase. second phrase. third phrase.",
        }
        dataset = LevelDataset(
            data_as_list=[sample],
            shuffle=True,
            mode="text",
            augment=True,
            caption_source_keys=["qwen_captions", "gemma_captions"],
            captions_per_key=2,
        )

        self.assertEqual(len(dataset._caption_options(sample)), 1 + 2 + 1)
        self.assertEqual(len(dataset.deterministic_caption_variants[0]), 2)
        for variant in dataset.deterministic_caption_variants[0]:
            self.assertEqual(set(variant[:-1].split(". ")),
                             {"first phrase", "second phrase", "third phrase"})

    def test_deterministic_only_validation_uses_canonical_caption(self):
        caption = "first phrase. second phrase. third phrase."
        dataset = LevelDataset(
            data_as_list=[{"scene": [[0]], "rule_based_caption": caption}],
            shuffle=False,
            mode="text",
            augment=False,
        )

        self.assertEqual(dataset[0], caption)

    def test_rule_based_training_shuffles_each_access_for_new_and_legacy_fields(self):
        for key in ("rule_based_caption", "caption"):
            dataset = LevelDataset(
                data_as_list=[{"scene": [[0]], key: "first. second. third."}],
                shuffle=True, mode="text", augment=True,
            )
            with self.subTest(key=key), patch("level_dataset.random.shuffle",
                                            side_effect=lambda phrases: phrases.reverse()) as shuffle:
                self.assertEqual(dataset[0], "third. second. first.")
                self.assertEqual(dataset[0], "third. second. first.")
                self.assertEqual(shuffle.call_count, 2)

    def test_negative_prompt_uses_rule_based_caption(self):
        dataset = LevelDataset(
            data_as_list=[{"scene": [[0]], "rule_based_caption": "a floor."}],
            shuffle=False, mode="text", augment=False, negative_captions=True,
        )
        positive, negative = dataset[0]
        self.assertIn("floor", positive)
        self.assertTrue(negative)

    def test_mixed_validation_prefers_rule_based_but_llm_only_ignores_it(self):
        sample = {"scene": [[0]], "rule_based_caption": "rule.",
                  "llm_captions": ["LLM."]}
        mixed = LevelDataset(data_as_list=[dict(sample)], shuffle=False, mode="text",
                             augment=False, caption_source_keys=["llm_captions"])
        llm = LevelDataset(data_as_list=[dict(sample)], shuffle=False, mode="text",
                           augment=False, caption_source_keys=["llm_captions"],
                           include_rule_based_caption=False)
        self.assertEqual(mixed[0], "rule.")
        self.assertEqual(llm[0], "LLM.")

    def test_keyed_llm_captions_are_not_phrase_shuffled(self):
        caption = "this is an LLM caption."
        dataset = LevelDataset(
            data_as_list=[{"scene": [[0]], "llm_captions": [caption]}],
            shuffle=True,
            mode="text",
            augment=True,
            caption_source_keys=["llm_captions"],
        )

        self.assertEqual(dataset[0], caption)


if __name__ == "__main__":
    unittest.main()
