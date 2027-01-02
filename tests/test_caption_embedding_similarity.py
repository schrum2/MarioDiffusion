import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from MM2_Files.evaluate_caption_embedding_similarity import (
    embed,
    main,
    parse_args,
    read_caption_sets,
    summarize,
)


class CaptionEmbeddingSimilarityTests(unittest.TestCase):
    def test_phrase_averaging_and_whole_caption_embedding(self):
        vectors = {
            "first": torch.tensor([1.0, 0.0]),
            "second": torch.tensor([0.0, 1.0]),
            "first. second": torch.tensor([-1.0, 0.0]),
        }
        with patch("MM2_Files.evaluate_caption_embedding_similarity.encode",
                   side_effect=lambda texts, *_: torch.stack([vectors[t] for t in texts])):
            split = embed(["first. second"], None, None, 2, "cpu")
            whole = embed(["first. second"], None, None, 2, "cpu", split=False)
        self.assertTrue(torch.allclose(split["first. second"], torch.tensor([1.0, 1.0]) / math.sqrt(2)))
        self.assertTrue(torch.equal(whole["first. second"], vectors["first. second"]))

    def test_summary_reports_all_pairs_and_scene_statistics(self):
        captions = [["a", "b", "c", "d", "e"], ["a", "a", "a", "a", "a"]]
        vectors = {
            "a": torch.tensor([1.0, 0.0]),
            "b": torch.tensor([1.0, 0.0]),
            "c": torch.tensor([0.0, 1.0]),
            "d": torch.tensor([0.0, 1.0]),
            "e": torch.tensor([-1.0, 0.0]),
        }
        result = summarize(captions, vectors, per_scene=True, scene_indices=[1, 4])
        first, second = result["scenes"]
        self.assertEqual(first["scene_index"], 1)
        self.assertEqual(second["scene_index"], 4)
        self.assertEqual(len(first["pair_similarities"]), 10)
        self.assertEqual(first["pair_similarities"]["1-5"], -1.0)
        self.assertEqual(first["average"], 0.0)
        self.assertAlmostEqual(first["standard_deviation"], math.sqrt(0.4))
        self.assertEqual(second["average"], 1.0)
        self.assertEqual(result["pair_count"], 20)
        self.assertEqual(result["average_pairwise_cosine_similarity"], 0.5)
        self.assertAlmostEqual(result["average_scene_standard_deviation"], math.sqrt(0.4) / 2)
        self.assertEqual(result["standard_deviation_of_scene_averages"], 0.5)

    def test_read_requires_complete_caption_lists_and_preserves_indices(self):
        entries = [
            {"model_captions": "not a list"},
            {"model_captions": ["one", "two"]},
            {"model_captions": [" a ", "b", "c", "d", "e"]},
            {"model_captions": ["a", "b", "", "d", "e"]},
            {"model_captions": ["f", "g", "h", "i", "j"]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            path.write_text(json.dumps(entries), encoding="utf-8")
            sets, indices, skipped = read_caption_sets(path, "model_captions")
            self.assertEqual(indices, [2, 4])
            self.assertEqual(sets[0][0], "a")
            self.assertEqual(skipped, 3)
            self.assertEqual(read_caption_sets(path, "model_captions", limit=1)[1:], ([2], 2))
            self.assertEqual(read_caption_sets(path, "model_captions", expected_captions=2)[1], [1])

    def test_numbered_captions_are_not_read_as_a_caption_list(self):
        entry = {"caption": "a", **{f"caption{i}": str(i) for i in range(1, 6)}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            path.write_text(json.dumps({"entries": [entry]}), encoding="utf-8")
            self.assertEqual(read_caption_sets(path, None)[2], 1)
            self.assertEqual(read_caption_sets(path, None, expected_captions=6), ([], [], 1))

    def test_rejects_invalid_counts(self):
        for flag, value in (("--expected_captions", "1"), ("--batch_size", "0"), ("--limit", "0")):
            with self.subTest(flag=flag), self.assertRaises(SystemExit):
                parse_args(["--input", "data.json", "--caption_key", "llm_captions", flag, value])

    def test_main_writes_per_scene_output(self):
        entries = [{"model_captions": []},
                   {"model_captions": ["a", "b", "c", "d", "e"]}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            output = Path(directory) / "scores.json"
            path.write_text(json.dumps(entries), encoding="utf-8")
            model = unittest.mock.Mock()
            with patch("MM2_Files.evaluate_caption_embedding_similarity.load_pretrained_encoder",
                       return_value=(model, None, 2)), \
                 patch("MM2_Files.evaluate_caption_embedding_similarity.encode",
                       side_effect=lambda texts, *_: torch.tensor([[1.0, 0.0]] * len(texts))):
                main(["--input", str(path), "--caption_key", "model_captions",
                      "--encoder", "test-model", "--per_scene", "--output", str(output)])
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(result["skipped_count"], 1)
            scene = result["encoders"]["test-model"]["scenes"][0]
            self.assertEqual(scene["scene_index"], 1)
            self.assertEqual(len(scene["pair_similarities"]), 10)
            self.assertEqual(scene["average"], 1.0)

    def test_baseline_does_not_reorder_llm_captions(self):
        entries = [
            {"model_captions": ["first. second.", "other. text."]},
            {"model_captions": ["third. fourth.", "more. words."]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            path.write_text(json.dumps(entries), encoding="utf-8")
            model = unittest.mock.Mock()
            with patch("MM2_Files.evaluate_caption_embedding_similarity.load_pretrained_encoder",
                       return_value=(model, None, 2)), \
                 patch("MM2_Files.evaluate_caption_embedding_similarity.encode",
                       side_effect=lambda texts, *_: torch.tensor([[1.0, 0.0]] * len(texts))) as encode:
                result = main(["--input", str(path), "--caption_key", "model_captions",
                               "--expected_captions", "2", "--encoder", "test-model",
                               "--whole_captions", "--baseline"])
            encoded = [text for call in encode.call_args_list for text in call.args[0]]
            self.assertCountEqual(encoded, [caption for entry in entries
                                            for caption in entry["model_captions"]])
            self.assertIn("floor_unrelated_scenes", result["encoders"]["test-model"])
            self.assertNotIn("ceiling_reordered_phrases", result["encoders"]["test-model"])


if __name__ == "__main__":
    unittest.main()
