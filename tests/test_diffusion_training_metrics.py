import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from util.training_metrics import metric_improved, validate_best_model_criterion


class TrainingMetricTests(unittest.TestCase):
    def test_selected_metric_controls_best_model(self):
        self.assertTrue(metric_improved("val_loss", 0.5, -0.8, 0.6, 0.9))
        self.assertFalse(metric_improved("val_loss", 0.7, 1.0, 0.6, 0.9))
        self.assertTrue(metric_improved("caption_score", 0.7, 1.0, 0.6, 0.9))
        self.assertFalse(metric_improved("caption_score", 0.5, 0.8, 0.6, 0.9))

    def test_missing_or_nonfinite_metric_does_not_improve(self):
        for value in (None, float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                self.assertFalse(metric_improved("val_loss", value, 1.0, 0.6, 0.9))
                self.assertFalse(metric_improved("caption_score", 0.5, value, 0.6, 0.9))

    def test_caption_selection_requires_available_metric(self):
        validate_best_model_criterion("val_loss", True, False, "val.json")
        validate_best_model_criterion("caption_score", True, True, "val.json")
        with self.assertRaises(ValueError):
            validate_best_model_criterion("unknown", True, True, "val.json")
        for conditional, scoring, val_json in ((False, True, "val.json"),
                                               (True, False, "val.json"),
                                               (True, True, None)):
            with self.subTest(conditional=conditional, scoring=scoring, val_json=val_json):
                with self.assertRaises(ValueError):
                    validate_best_model_criterion("caption_score", conditional, scoring, val_json)


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in
                         ("torch", "diffusers", "transformers", "accelerate")),
                     "training dependencies are not installed")
class CaptionEvaluationTests(unittest.TestCase):
    def test_clip_only_uses_batch_scenes_without_rule_based_scoring(self):
        import torch
        import evaluate_caption_adherence as evaluation

        scenes = torch.nn.functional.one_hot(torch.tensor([[[0]], [[1]]]), 2).permute(0, 3, 1, 2).float()
        dataset = SimpleNamespace(mode="diff_text", negative_captions=False,
                                  data=[{"scene": [[1]]}, {"scene": [[0]]}])

        class Loader:
            def __init__(self):
                self.dataset = dataset

            def __iter__(self):
                return iter([(scenes, ["first prompt", "second prompt"])])

            def __len__(self):
                return 1

        class Pipeline:
            def __call__(self, **kwargs):
                return SimpleNamespace(images=scenes)

        def image_embedding(image, *_):
            return torch.nn.functional.one_hot(torch.tensor(image), 2).float().unsqueeze(0)

        with patch.object(evaluation, "mmlv_caption_tools", side_effect=AssertionError("rule-based scoring used")), \
             patch.object(evaluation, "render_scene_image", side_effect=lambda sample, game: int(sample.argmax())), \
             patch.object(evaluation, "render_scene_image_from_scene", side_effect=lambda scene, game: scene[0][0]), \
             patch.object(evaluation, "compute_clip_image_embedding", side_effect=image_embedding), \
             patch.object(evaluation, "compute_clip_text_embedding", return_value=torch.tensor([[1.0, 0.0]])):
            result = evaluation.calculate_caption_score_and_samples(
                "cpu", Pipeline(), Loader(), 1, 1.0, 42, None, None, None, False, 1, 1,
                output=False, game="MMLV", compute_score=False, compute_clip=True)

        self.assertIsNone(result["avg_score"])
        self.assertEqual(result["all_prompts"], ["first prompt", "second prompt"])
        self.assertEqual(result["scene_clip_all_scores"], [1.0, 1.0])
        self.assertEqual(result["hamming_all_scores"], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
