import importlib.util
import unittest


if importlib.util.find_spec("torch"):
    from level_dataset import LevelDataset


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed")
class CaptionSelectionTests(unittest.TestCase):
    def test_mixed_source_caps_short_llm_pools_and_shuffles_deterministic_caption(self):
        sample = {
            "scene": [[0]],
            "qwen_captions": ["one LLM caption."],
            "gemma_captions": [f"LLM caption {index}." for index in range(5)],
            "deterministic_captions": "first phrase. second phrase. third phrase.",
        }
        dataset = LevelDataset(
            data_as_list=[sample],
            shuffle=True,
            mode="text",
            augment=True,
            caption_source_keys=["qwen_captions", "gemma_captions"],
            deterministic_caption_key="deterministic_captions",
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
            data_as_list=[{"scene": [[0]], "deterministic_captions": caption}],
            shuffle=False,
            mode="text",
            augment=False,
            deterministic_caption_key="deterministic_captions",
        )

        self.assertEqual(dataset[0], caption)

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
