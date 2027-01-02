import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from util.training_metrics import configure_validation_metrics, metric_improved, resolve_best_model_criterion, validate_best_model_criterion


class TrainingMetricTests(unittest.TestCase):
    def test_default_and_explicit_criteria(self):
        self.assertEqual(resolve_best_model_criterion(None, True, None, "val.json"), "caption_score")
        self.assertEqual(resolve_best_model_criterion(None, True, ["llm_captions"], "val.json"), "val_loss")
        self.assertEqual(resolve_best_model_criterion(None, False, None, "val.json"), "val_loss")
        self.assertEqual(resolve_best_model_criterion(None, True, None, None), "val_loss")
        self.assertEqual(resolve_best_model_criterion("val_loss", True, None, "val.json"), "val_loss")

    def test_selected_metric_controls_best_model(self):
        self.assertTrue(metric_improved("val_loss", 0.5, -0.8, 0.6, 0.9))
        self.assertFalse(metric_improved("val_loss", 0.7, 1.0, 0.6, 0.9))
        self.assertTrue(metric_improved("caption_score", 0.7, 1.0, 0.6, 0.9))
        self.assertFalse(metric_improved("caption_score", 0.5, 0.8, 0.6, 0.9))

    def test_validation_metric_policy(self):
        configure = configure_validation_metrics
        self.assertEqual(configure(None, True, None, "val.json", False, True),
                         ("caption_score", True, True))
        self.assertEqual(configure(None, True, ["llm_captions"], "val.json", False, True),
                         ("val_loss", True, True))
        self.assertEqual(configure(None, True, ["llm_captions"], "val.json", False, True,
                                   False),
                         ("val_loss", False, True))
        self.assertEqual(configure(None, True, ["llm_captions"], "val.json", False, True,
                                   True),
                         ("val_loss", True, True))
        self.assertEqual(configure(None, True, None, "val.json", False, True,
                                   True),
                         ("caption_score", True, True))
        self.assertEqual(configure("val_loss", True, None, "val.json", False, True),
                         ("val_loss", True, True))
        self.assertEqual(configure(None, False, None, "val.json", False, False),
                         ("val_loss", False, False))
        for conditional, keys, clip in ((True, None, True),
                                        (True, ["llm_captions"], True),
                                        (True, None, False),
                                        (False, None, False)):
            with self.subTest(conditional=conditional, keys=keys, clip=clip):
                self.assertEqual(configure(None, conditional, keys, None, False, clip),
                                 ("val_loss", False, False))
        for args in (
            ("caption_score", True, None, None, False, True),
            (None, True, None, None, True, True),
            ("caption_score", True, ["llm_captions"], "val.json", False, True),
            ("caption_score", True, ["llm_captions"], "val.json", False, True,
             True),
            (None, True, ["llm_captions"], "val.json", True, True, False),
            (None, True, None, "val.json", False, False),
            ("caption_score", False, None, "val.json", False, True),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                configure(*args)

    def test_caption_score_is_plot_only_for_mixed_captions(self):
        self.assertEqual(
            configure_validation_metrics("val_loss", True, ["llm_captions"], "val.json",
                                         False, True, True),
            ("val_loss", True, True))
        with self.assertRaises(ValueError):
            configure_validation_metrics("caption_score", True, ["llm_captions"], "val.json",
                                         False, True, True)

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
    def test_checkpoint_comparison_without_caption_scoring(self):
        import evaluate_caption_adherence as evaluation

        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "checkpoint-1").mkdir()
            (Path(directory) / "checkpoint-ema-1").mkdir()
            (Path(directory) / "checkpoint-ema-best").mkdir()
            args = SimpleNamespace(model_path=directory, json="test.json", game="MMLV",
                                   no_caption_score=True, use_clip_score=False, resume=False,
                                   inference_steps=1, guidance_scale=1.0, seed=42,
                                   describe_absence=False, random_width=False,
                                   match_scene_width=False)
            result = {"avg_score": None, "avg_clip_score": None, "avg_scene_clip_score": None}
            pipe = SimpleNamespace(to=lambda device: object())
            with patch.object(evaluation, "resolve_game", return_value=(1, "tiles.json", 1, 1)), \
                 patch.object(evaluation, "resolve_eval_width_range", return_value=None), \
                 patch.object(evaluation, "get_pipeline", return_value=pipe), \
                 patch.object(evaluation, "calculate_caption_score_and_samples", return_value=result) as calculate, \
                 patch.object(evaluation, "plot_scores_by_width"), \
                 patch.object(evaluation, "Plotter", side_effect=AssertionError("caption plot created")):
                evaluation.track_caption_adherence(args, "cpu", object(), None, None, None)
            self.assertFalse(calculate.call_args.kwargs["compute_score"])
            self.assertEqual(calculate.call_count, 1)
            rows = (Path(directory) / "test_scores_by_epoch.jsonl").read_text().splitlines()
            self.assertIsNone(json.loads(rows[0])["score"])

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
