import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "diffusers", "transformers")),
                     "training dependencies are not installed")
class EMATrainingTests(unittest.TestCase):
    def setUp(self):
        import torch
        from diffusers.training_utils import EMAModel
        from util.ema_training import cpu_parameters

        self.torch = torch
        self.model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.model.weight.fill_(0)
        self.ema = EMAModel(cpu_parameters(self.model), decay=0.9)

    def test_updates_only_after_successful_optimizer_steps(self):
        from util.ema_training import update_ema

        with self.torch.no_grad():
            self.model.weight.fill_(2)
        update_ema(self.ema, self.model, False, False)
        update_ema(self.ema, self.model, True, True)
        self.assertEqual(self.ema.optimization_step, 0)
        update_ema(self.ema, self.model, True, False)
        self.assertEqual(self.ema.optimization_step, 1)
        self.assertEqual(self.ema.shadow_params[0].item(), 2)
        with self.torch.no_grad():
            self.model.weight.fill_(4)
        update_ema(self.ema, self.model, True, False)
        self.assertAlmostEqual(self.ema.shadow_params[0].item(), 4 - 2 * (2 / 11), places=5)
        self.assertEqual(self.ema.shadow_params[0].device.type, "cpu")

    def test_swap_restores_weights_on_exception(self):
        from util.ema_training import ema_weights, update_ema

        update_ema(self.ema, self.model, True, False)
        with self.torch.no_grad():
            self.model.weight.fill_(5)
        with self.assertRaisesRegex(RuntimeError, "evaluation failed"):
            with ema_weights(self.ema, self.model):
                self.assertEqual(self.model.weight.item(), 0)
                raise RuntimeError("evaluation failed")
        self.assertEqual(self.model.weight.item(), 5)

    def test_resume_preserves_shadow_and_step(self):
        from diffusers.training_utils import EMAModel
        from util.ema_training import cpu_parameters, update_ema

        with self.torch.no_grad():
            self.model.weight.fill_(2)
        update_ema(self.ema, self.model, True, False)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ema_state.pt"
            self.torch.save(self.ema.state_dict(), path)
            resumed = EMAModel(cpu_parameters(self.model), decay=0.9)
            resumed.load_state_dict(self.torch.load(path, map_location="cpu", weights_only=True))
            with self.torch.no_grad():
                self.model.weight.fill_(6)
            update_ema(self.ema, self.model, True, False)
            update_ema(resumed, self.model, True, False)
        self.assertEqual(resumed.optimization_step, self.ema.optimization_step)
        self.torch.testing.assert_close(resumed.shadow_params[0], self.ema.shadow_params[0])

    def test_checkpoint_loader_ignores_ema_siblings(self):
        from evaluate_tile_distribution import collect_checkpoint_dirs
        from models.pipeline_loader import _latest_checkpoint_with_unet

        with tempfile.TemporaryDirectory() as directory:
            for name in ("checkpoint-1", "checkpoint-ema-2", "checkpoint-ema-best"):
                (Path(directory) / name / "unet").mkdir(parents=True)
            self.assertEqual(_latest_checkpoint_with_unet(directory),
                             str(Path(directory) / "checkpoint-1"))
            self.assertEqual(collect_checkpoint_dirs(directory),
                             [(1, str(Path(directory) / "checkpoint-1"))])


@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "plotting dependencies are not installed")
class EMAPlotTests(unittest.TestCase):
    def test_plot_includes_available_ema_metrics(self):
        from unittest.mock import patch
        from util.plotter import general_update_plot

        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "log.jsonl"
            log.write_text(json.dumps({"epoch": 1, "loss": 2, "val_loss": 3,
                                       "ema_val_loss": 2.5}) + "\n")
            with patch("util.plotter.save_figure_safely") as save:
                general_update_plot(str(log), "loss", "val_loss", "Training", "Validation",
                                    str(Path(directory) / "plot.png"))
                labels = [line.get_label() for line in save.call_args.args[0].axes[0].lines]
        self.assertEqual(labels, ["Training", "Validation", "EMA Validation"])


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in
                         ("torch", "diffusers", "transformers", "accelerate", "mario_gpt", "scipy", "matplotlib")),
                     "training dependencies are not installed")
class EMACliTests(unittest.TestCase):
    def test_ema_is_opt_in_and_schedule_is_configurable(self):
        from unittest.mock import patch
        from train_diffusion import parse_args

        with patch("sys.argv", ["train_diffusion.py", "--mixed_precision", "no"]):
            self.assertFalse(parse_args().use_ema)
        with patch("sys.argv", ["train_diffusion.py", "--mixed_precision", "no", "--use_ema",
                                "--ema_decay", "0.95", "--ema_min_decay", "0.1",
                                "--ema_update_after_step", "10", "--ema_warmup",
                                "--ema_inv_gamma", "2", "--ema_power", "0.75"]):
            args = parse_args()
        self.assertTrue(args.use_ema and args.ema_warmup)
        self.assertEqual((args.ema_decay, args.ema_min_decay, args.ema_update_after_step,
                          args.ema_inv_gamma, args.ema_power), (0.95, 0.1, 10, 2, 0.75))


if __name__ == "__main__":
    unittest.main()
