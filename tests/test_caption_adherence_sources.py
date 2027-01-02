import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from util.caption_sources import has_rule_based_prompt


class RuleBasedPromptTests(unittest.TestCase):
    def test_only_rule_based_or_legacy_keys_use_rule_based_matching(self):
        for key in (None, "caption", "caption2", "rule_based_caption"):
            self.assertTrue(has_rule_based_prompt({"caption_key": key}))
        for key in ("qwen_captions", "caption_model"):
            self.assertFalse(has_rule_based_prompt({"caption_key": key}))
        self.assertFalse(has_rule_based_prompt({"caption_source_key": "gemma"}))


if importlib.util.find_spec("torch"):
    import torch
    import evaluate_caption_adherence as evaluation


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed")
class CaptionAdherenceSourcesTests(unittest.TestCase):
    def setUp(self):
        self.data = [
            {"name": "first", "scene": [[0, 0], [0, 0]],
             "rule_based_caption": "rule", "gemma": ["a", "", "b"],
             "qwen": ["c", "d"]},
            {"name": "second", "scene": [[0, 0, 0], [0, 0, 0]],
             "caption": "legacy", "qwen": ["e"]},
        ]

    def test_expansion_preserves_original_indices_and_requested_sources(self):
        items = evaluation.expand_caption_items(self.data, ["gemma", "qwen"])
        self.assertEqual([(i["prompt"], i["metadata"]["caption_key"],
                           i["metadata"]["caption_index"]) for i in items],
                         [("a", "gemma", 0), ("b", "gemma", 2),
                          ("c", "qwen", 0), ("d", "qwen", 1), ("e", "qwen", 0)])
        mm2 = evaluation.expand_mm2_caption_items(self.data, False, ["gemma", "qwen"])
        self.assertEqual([(i["caption"], i["caption_key"], i["caption_index"])
                          for i in mm2],
                         [("a", "gemma", 0), ("b", "gemma", 2),
                          ("c", "qwen", 0), ("d", "qwen", 1), ("e", "qwen", 0)])
        self.assertEqual([i["metadata"]["caption_key"]
                          for i in evaluation.expand_caption_items(self.data)],
                         ["rule_based_caption", "caption"])

    def test_selection_and_summary_include_all_scenes_and_zero_distances(self):
        entries = [
            {"source_index": 0, "caption_key": key, "caption_index": index,
             "prompt": prompt, "scene": scene, "rule_based_caption": "generated"}
            for key, index, prompt, scene in
            [("a", 0, "one", [[0]]), ("a", 1, "two", [[0]]),
             ("b", 0, "three", [[1]])]
        ]
        with patch.object(evaluation.random, "choice", side_effect=lambda values: values[-1]):
            selected, indices = evaluation.select_output_entries(entries, True)
        self.assertEqual(selected, [entries[2]])
        summary = evaluation.summarize_scene_caption_variation(entries, all_levels_indices=indices)
        group = summary["entries"][0]
        self.assertEqual(group["pair_count"], 3)
        self.assertEqual(group["pairwise_hamming_distances"], [0.0, 1.0, 1.0])
        self.assertEqual([ref["all_levels_index"] for ref in group["generated_scene_refs"]],
                         [None, None, 0])
        self.assertEqual([ref["scene"] for ref in group["generated_scene_refs"]],
                         [[[0]], [[0]], [[1]]])
        self.assertEqual(group["generated_scene_refs"][0]["rule_based_caption"], "generated")

    def test_main_writes_sampled_levels_and_all_variants_for_both_paths(self):
        class FakePipe:
            tokenizer = object()

            def to(self, device):
                return self

            def __call__(self, caption, height, width, **kwargs):
                images = torch.zeros((len(caption), 2, height, width))
                for i, prompt in enumerate(caption):
                    images[i, int(prompt in ("b", "d")), :, :] = 1
                return SimpleNamespace(images=images)

        for game in ("Mario", "MM2"):
            with self.subTest(game=game), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                data_path = root / "data.json"
                data_path.write_text(json.dumps(self.data), encoding="utf-8")
                args = SimpleNamespace(
                    model_path=directory, output_dir="output", json=str(data_path),
                    game=game, evaluate_dataset=False, compare_checkpoints=False,
                    use_clip_score=False, match_scene_width=False, random_width=False,
                    seed=17, all_captions=False, caption_source_keys=["gemma", "qwen"],
                    batch_size=2, no_caption_score=True, save_as_json=True,
                    save_image_samples=False, inference_steps=1, guidance_scale=1,
                    describe_absence=False,
                )
                tileset = "mm2.json" if game == "MM2" else "mario.json"
                with patch.object(evaluation, "parse_args", return_value=args), \
                     patch.object(evaluation, "resolve_game", return_value=(2, tileset, 2, 2)), \
                     patch.object(evaluation, "extract_tileset", return_value=(None, {}, {}, {})), \
                     patch.object(evaluation, "get_pipeline", return_value=FakePipe()), \
                     patch.object(evaluation, "assign_caption", return_value="generated"), \
                     patch.object(evaluation, "mm2_caption_tools",
                                  return_value=(lambda scene: "generated", lambda a, b: 1)):
                    evaluation.main()
                levels = json.loads((root / "output" / "all_levels.json").read_text())
                summary = json.loads((root / "output" / "all_levels_scene_variation.json").read_text())
                self.assertEqual(len(levels), 2)
                for entry in levels:
                    source = self.data[entry["source_index"]]
                    self.assertEqual(entry["prompt"], source[entry["caption_key"]][entry["caption_index"]])
                    self.assertEqual(entry["rule_based_caption"], "generated")
                    self.assertNotIn("caption", entry)
                    self.assertNotIn("score", entry)
                    self.assertEqual(len(entry["scene"][0]), len(source["scene"][0]))
                first = next(group for group in summary["entries"] if group["source_index"] == 0)
                self.assertEqual(first["caption_count"], 4)
                self.assertEqual(first["pair_count"], 6)
                self.assertTrue(all(ref["scene"] for ref in first["generated_scene_refs"]))


if __name__ == "__main__":
    unittest.main()
