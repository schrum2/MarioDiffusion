import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from util.caption_sources import (
    LEGACY_CAPTION_KEY,
    caption_source_filename,
    caption_source_output_files,
    has_rule_based_prompt,
)


class RuleBasedPromptTests(unittest.TestCase):
    def test_only_rule_based_or_legacy_keys_use_rule_based_matching(self):
        self.assertEqual(LEGACY_CAPTION_KEY, "caption")
        for key in (None, "caption", "rule_based_caption"):
            self.assertTrue(has_rule_based_prompt({"caption_key": key}))
        for key in ("qwen_captions", "caption_model", "caption2"):
            self.assertFalse(has_rule_based_prompt({"caption_key": key}))
        self.assertFalse(has_rule_based_prompt({"caption_source_key": "gemma"}))

    def test_caption_source_output_filenames_are_safe_and_discoverable(self):
        self.assertEqual(caption_source_filename("gemma_captions"), "gemma_captions")
        self.assertEqual(caption_source_filename("gemma4:12b_captions"), "gemma4_12b_captions")
        with tempfile.TemporaryDirectory() as directory:
            for name in ("all_levels_gemma_captions.json", "all_levels_qwen.json",
                         "all_levels_full.json", "all_levels_scene_variation.json"):
                Path(directory, name).touch()
            self.assertEqual(caption_source_output_files(directory), {
                "gemma_captions": str(Path(directory, "all_levels_gemma_captions.json")),
                "qwen": str(Path(directory, "all_levels_qwen.json")),
            })


if importlib.util.find_spec("torch"):
    import torch
    import evaluate_caption_adherence as evaluation
    import evaluate_metrics
    from Game_MM2 import evaluate_mm2_metrics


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
        self.assertEqual([(i["prompt"], i["caption_key"], i["caption_index"])
                          for i in mm2],
                         [("a", "gemma", 0), ("b", "gemma", 2),
                          ("c", "qwen", 0), ("d", "qwen", 1), ("e", "qwen", 0)])
        self.assertEqual([i["metadata"]["caption_key"]
                          for i in evaluation.expand_caption_items(self.data)],
                         ["rule_based_caption", "caption"])
        legacy_source = evaluation.expand_caption_items(
            [{"caption": "legacy"}], ["rule_based_caption"])
        self.assertEqual(
            [(item["prompt"], item["metadata"]["caption_key"])
             for item in legacy_source],
            [("legacy", "caption")],
        )
        self.assertEqual([i["caption_key"] for i in
                          evaluation.expand_mm2_caption_items(self.data, False)],
                         ["rule_based_caption", "caption"])
        numbered = [{"scene": [[0]], "caption": "canonical", "caption1": "obsolete"}]
        self.assertEqual([i["prompt"] for i in evaluation.expand_mm2_caption_items(numbered, True)],
                         ["canonical"])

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
        selected_all, indices_all = evaluation.select_output_entries(entries, False)
        self.assertEqual(selected_all, entries)
        self.assertEqual(indices_all, {0: 0, 1: 1, 2: 2})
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
                gemma_levels = json.loads(
                    (root / "output" / "all_levels_gemma.json").read_text())
                qwen_levels = json.loads((root / "output" / "all_levels_qwen.json").read_text())
                summary = json.loads((root / "output" / "all_levels_scene_variation.json").read_text())
                self.assertEqual(len(gemma_levels), 1)
                self.assertEqual(len(qwen_levels), 2)
                self.assertFalse((root / "output" / "all_levels.json").exists())
                for source_key, levels in (("gemma", gemma_levels), ("qwen", qwen_levels)):
                    for entry in levels:
                        source = self.data[entry["source_index"]]
                        self.assertEqual(entry["caption_key"], source_key)
                        self.assertEqual(
                            entry["prompt"],
                            source[source_key][entry["caption_index"]],
                        )
                        self.assertEqual(entry["rule_based_caption"], "generated")
                        self.assertNotIn("caption", entry)
                        self.assertNotIn("score", entry)
                        self.assertEqual(len(entry["scene"][0]), len(source["scene"][0]))
                first = next(group for group in summary["entries"] if group["source_index"] == 0)
                self.assertEqual(first["caption_count"], 4)
                self.assertEqual(first["pair_count"], 6)
                self.assertTrue(all(ref["scene"] for ref in first["generated_scene_refs"]))

    def test_metrics_accept_legacy_and_new_captions_without_scoring_llm_prompts(self):
        data = [
            {"scene": [[0]], "prompt": "new", "rule_based_caption": "new",
             "caption_key": "rule_based_caption"},
            {"scene": [[0]], "prompt": "old", "caption": "old"},
            {"scene": [[0]], "prompt": "llm", "rule_based_caption": "generated",
             "caption_key": "qwen"},
            {"scene": [[0]], "prompt": "llm null score", "rule_based_caption": "generated",
             "caption_key": "qwen", "score": None},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "levels.json"
            out = Path(directory) / "metrics.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with patch.object(evaluate_metrics, "average_min_edit_distance", return_value=0), \
                 patch.object(evaluate_metrics, "count_broken_feature_mentions", return_value=(0, 3)), \
                 patch.object(evaluate_metrics, "calculate_phrase_metrics", return_value={}), \
                 patch.object(evaluate_metrics, "percent_perfect_match", return_value={}) as perfect:
                evaluate_metrics.evaluate_all_levels(str(path), str(out), "Mario", "sample", False)
            self.assertEqual(perfect.call_args.args[0], [("new", "new"), ("old", "old")])
            self.assertTrue(out.exists())
            with patch.object(evaluate_mm2_metrics, "build_id_to_char", return_value={}), \
                 patch.object(evaluate_mm2_metrics, "broken_structure_metrics", return_value={}), \
                 patch.object(evaluate_mm2_metrics, "average_min_edit_distance", return_value=(0, 3, 0)), \
                 patch.object(evaluate_mm2_metrics, "source_group_metrics", return_value=None), \
                 patch.object(evaluate_mm2_metrics, "compare_captions", return_value=1) as compare, \
                 patch.object(evaluate_mm2_metrics, "phrase_targeting_metrics", return_value={}):
                result = evaluate_mm2_metrics.compute_metrics(str(path), use_gpu=False)
            self.assertEqual(result["average_caption_score"], 1)
            self.assertEqual(compare.call_count, 2)


if __name__ == "__main__":
    unittest.main()
