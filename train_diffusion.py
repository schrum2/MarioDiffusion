import argparse
import math
import os
import sys
from contextlib import nullcontext
import torch
from diffusers import UNet2DModel, UNet2DConditionModel, DDPMScheduler
from diffusers.optimization import get_cosine_schedule_with_warmup 
from diffusers.training_utils import EMAModel
from util.ema_training import cpu_parameters, ema_weights, update_ema
from tqdm.auto import tqdm
import random
import numpy as np
from accelerate import Accelerator
from level_dataset import LevelDataset, visualize_samples, convert_to_level_format
from tokenizer import Tokenizer 
import json
from datetime import datetime
from models.text_model import TransformerModel
from models.text_diffusion_pipeline import TextConditionalDDPMPipeline
from models.latent_diffusion_pipeline import UnconditionalDDPMPipeline
from evaluate_caption_adherence import calculate_caption_score_and_samples, load_clip_model
from captions.MM2_caption_match import caption_tools as mm2_caption_tools
from MM_create_ascii_captions import assign_caption as mm_assign_caption
from captions.util import extract_tileset
import util.common_settings as common_settings
from util.plotter import plot_scores_by_width
from torch.distributions import Categorical
from models.block2vec_model import Block2Vec
import models.sentence_transformers_helper as st_helper
import models.text_model as text_model
import glob
import models.general_training_helper as gen_train_help
import re
import gc
from torch.utils.data import DataLoader
from models.pipeline_loader import get_pipeline
from create_ascii_captions import assign_caption
import astar.astar_traversability_check
from util.energy_tracking import track_energy
from util import run_report
from util.training_metrics import configure_validation_metrics, metric_improved
from util.caption_sources import LEGACY_CAPTION_KEY, RULE_BASED_CAPTION_KEY, rule_based_caption


# REVISION CANDIDATE: mse_loss, reconstruction_loss, and combined_loss are self-contained
# (no dependency on main()'s local state) and could move to a shared training_utils.py
# alongside general_training_helper.py, shrinking this file and grouping loss logic together.
def mse_loss(pred, target, scene_oh=None, noisy_scenes=None, **kwargs):
    """Standard MSE loss between prediction and target."""
    return torch.nn.functional.mse_loss(pred, target)


def reconstruction_loss(pred, target, scene_oh, noisy_scenes, timesteps=None, scheduler=None, **kwargs):
    """
    Reconstruction loss using negative log-likelihood (cross-entropy) as in DDPM for categorical data.
    Args:
        pred: predicted noise, shape [batch, classes, H, W]
        scene_oh: original scene, one-hot, shape [batch, classes, H, W]
        noisy_scenes: x_t, shape [batch, classes, H, W]
        timesteps: [batch] (long tensor of timesteps for each sample)
        scheduler: DDPMScheduler instance (needed for alphas_cumprod)
    """
    if timesteps is None or scheduler is None:
        raise ValueError("timesteps and scheduler must be provided for reconstruction_loss")
    # Get alpha_hat for each sample in the batch
    alpha_hat = scheduler.alphas_cumprod[timesteps].to(pred.device)  # [batch]
    sqrt_alpha_hat = torch.sqrt(alpha_hat)[:, None, None, None]      # [batch, 1, 1, 1]
    sqrt_one_minus_alpha_hat = torch.sqrt(1. - alpha_hat)[:, None, None, None]  # [batch, 1, 1, 1]
    # Reconstruct logits for x_0 (original image)
    logits = (1.0 / sqrt_alpha_hat) * (noisy_scenes - sqrt_one_minus_alpha_hat * pred)  # [batch, classes, H, W]
    # Prepare targets as class indices
    target_indices = scene_oh.argmax(dim=1)  # [batch, H, W]
    # Categorical expects [batch, H, W, classes]
    logits = logits.permute(0, 2, 3, 1)  # [batch, H, W, classes]
    dist = Categorical(logits=logits)
    rec_loss = -dist.log_prob(target_indices).sum(dim=(1,2)).mean()
    return rec_loss


def combined_loss(pred, target, scene_oh=None, noisy_scenes=None, timesteps=None, scheduler=None, **kwargs):
    """Combined MSE and reconstruction loss."""
    mse = mse_loss(pred, target)
    rec = reconstruction_loss(pred, target, scene_oh, noisy_scenes, timesteps=timesteps, scheduler=scheduler)
    # REVISION CANDIDATE: 0.001 is hardcoded here; since common_settings.py already centralizes
    # other tunables (NUM_INFERENCE_STEPS, GUIDANCE_SCALE), this combo-loss weight is a natural
    # candidate to move there too, or promote to a CLI arg, per the TODO below.
    return mse + 0.001 * rec  # 0.001 can be made a parameter


# --- Remote-orchestration support -------------------------------------------------------
# A lightweight, dependency-free way for an external orchestrator process to ask a running
# job to save a checkpoint and exit cleanly, without needing OS signals (which behave
# inconsistently for subprocesses across Windows/Linux). The orchestrator (or a human) simply
# creates a file named STOP_REQUEST_FILENAME inside the run's output_dir; this script polls
# for it once per training step and, when seen, saves a checkpoint at the current epoch and
# exits with STOP_REQUEST_EXIT_CODE so a caller can distinguish "stopped on request" from a
# normal completion (exit 0) or a crash (any other non-zero code).
STOP_REQUEST_FILENAME = "STOP_REQUEST"
STOP_REQUEST_EXIT_CODE = 75


def checkpoint_stop_requested(output_dir):
    """True if an external orchestrator has asked this run to checkpoint and stop."""
    return os.path.exists(os.path.join(output_dir, STOP_REQUEST_FILENAME))


def parse_args():
    parser = argparse.ArgumentParser(description="Train a text-conditional diffusion model for tile-based level generation")
    
    # Dataset args
    parser.add_argument("--pkl", type=str, default=None, help="Path to tokenizer pkl file")
    parser.add_argument("--json", type=str, default="Game_Mario/DATA/Mar1and2_LevelsAndCaptions-regular-train.json", help="Path to dataset json file")
    parser.add_argument("--val_json", type=str, default=None, help="Optional path to validation dataset json file")
    parser.add_argument("--num_tiles", type=int, default=None, help="Number of tile types. If omitted, defaults to the per-game value below.")
    parser.add_argument("--batch_size", type=int, default=32, help="Training batch size") # TODO: Consider reducing to 16 to help generalization
    parser.add_argument("--augment", action="store_true", help="Enable data augmentation")
    parser.add_argument("--multiple_captions", action="store_true", help="Select randomly from each sample's '<model>_captions' lists and rule-based caption instead of phrase-shuffle augmentation. This becomes the only augmentation (phrase shuffling and scene flipping are disabled). Off by default; unconditional and negative-prompt training never select.")
    parser.add_argument("--caption_source_keys", nargs="+", type=str, default=None, help="Dataset keys holding lists of LLM captions. Rule-based captions are included by default.")
    parser.add_argument("--llm_only", action="store_true", help="Exclude rule-based captions and train only on --caption_source_keys.")
    parser.add_argument("--captions_per_key", type=int, default=None, help="Maximum number of captions sampled per LLM source and per sample; also limits the number of rule-based phrase-order shuffles.")
    parser.add_argument("--complete_levels", action="store_true", help="Treat scenes as variable-size complete levels: group them into --num_buckets size buckets and pad each up to its bucket's shared shape with the null/void tile (--pad_tile_id). Use with datasets built via 'create_megaman_json_data.py --scan_mode whole'.")
    parser.add_argument("--num_buckets", type=int, default=5, help="Number of size buckets when --complete_levels is set.")
    parser.add_argument("--pad_tile_id", type=int, default=None, help="Tile id used to fill the pad region under --complete_levels (the null/void tile). Defaults to the 'null'-descriptor tile resolved from --tileset.")

    # New text conditioning args
    parser.add_argument("--mlm_model_dir", type=str, default="mlm", help="Path to pre-trained text embedding model")
    parser.add_argument("--pretrained_language_model", type=str, default=None, help="Link to a pre-trained language model, everything after huggingface.co/. This will override the mlm_model_dir argument.")
    parser.add_argument("--text_conditional", action="store_true", help="Enable text conditioning")
    parser.add_argument("--negative_prompt_training", action="store_true", help="Enable training with negative prompts")
    parser.add_argument("--split_pretrained_sentences", action="store_true", default=False, help="Instead of encoding the whole prompt at once using the pretrained model, enable splitting the prompt into compoent sentences.")
    
    # Model args
    parser.add_argument("--model_dim", type=int, default=128, help="Base dimension of UNet model")
    parser.add_argument("--dim_mults", nargs="+", type=int, default=[1, 2, 4], help="Dimension multipliers for UNet")
    parser.add_argument("--num_res_blocks", type=int, default=2, help="Number of residual blocks per downsampling")
    parser.add_argument("--down_block_types", nargs="+", type=str, 
                       default=["CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D"], 
                       help="Down block types for UNet")
    parser.add_argument("--up_block_types", nargs="+", type=str, 
                       default=["CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D"], 
                       help="Up block types for UNet")
    parser.add_argument("--attention_head_dim", type=int, default=8, help="Number of attention heads")
    
    # Training args
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Max gradient norm for clipping")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--num_epochs", type=int, default=500, help="Number of training epochs")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--use_ema", action="store_true", help="Maintain CPU EMA weights for sampling, evaluation, and the exported model.")
    parser.add_argument("--ema_decay", type=float, default=0.9999, help="Maximum EMA decay (0 <= decay < 1); larger values smooth weights over more optimizer steps. Diffusers gradually increases the decay at the start.")
    parser.add_argument("--ema_min_decay", type=float, default=0.0, help="Minimum EMA decay after averaging begins (default 0). Must not exceed --ema_decay.")
    parser.add_argument("--ema_update_after_step", type=int, default=0, help="Optimizer steps before EMA averaging begins; weights are copied directly until then.")
    parser.add_argument("--ema_warmup", action="store_true", help="Use the diffusers power-law EMA decay warmup instead of its default step-based schedule.")
    parser.add_argument("--ema_inv_gamma", type=float, default=1.0, help="Positive inverse time scale for EMA warmup (default 1); only used with --ema_warmup.")
    parser.add_argument("--ema_power", type=float, default=2/3, help="Positive exponent for EMA warmup (default 2/3); only used with --ema_warmup.")
    parser.add_argument("--lr_warmup_percentage", type=float, default=0.05, help="Learning rate warmup portion") 
    parser.add_argument("--lr_scheduler_cycles", type=float, default=0.5, help="Number of cycles for the cosine learning rate scheduler")
    parser.add_argument(
        "--lr_scheduler_type",
        type=str,
        default="cosine",
        choices=["cosine", "plateau"],
        help="Learning rate schedule. 'cosine' (default): warmup then cosine decay over the full --num_epochs, "
             "as before. 'plateau': warmup, then hold at peak LR and only reduce (via ReduceLROnPlateau) when "
             "validation loss stops improving. Unlike 'cosine', this doesn't assume a fixed final epoch count, "
             "so it composes naturally with --use_early_stopping or with runs of unpredictable length."
    )
    parser.add_argument("--lr_plateau_factor", type=float, default=0.5, help="[plateau scheduler] Multiply LR by this factor when validation loss plateaus.")
    parser.add_argument("--lr_plateau_patience", type=int, default=3, help="[plateau scheduler] Number of validation checks (not epochs) with no improvement before reducing LR.")
    parser.add_argument("--lr_plateau_threshold", type=float, default=1e-4, help="[plateau scheduler] Minimum relative improvement in val_loss to count as progress.")
    parser.add_argument("--lr_plateau_min_lr", type=float, default=1e-7, help="[plateau scheduler] Floor below which LR will not be reduced further.")
    parser.add_argument("--save_image_epochs", type=int, default=20, help="Save generated levels every N epochs")
    parser.add_argument("--save_model_epochs", type=int, default=20, help="Save model every N epochs")
    parser.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"], help="Mixed precision type")
    parser.add_argument("--gradient_checkpointing", action="store_true", help="Enable gradient checkpointing to reduce VRAM usage at the cost of slower training")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of DataLoader worker processes")
    parser.add_argument("--no_pin_memory", dest="pin_memory", action="store_false", help="Disable pinned memory for host-to-device transfers when CUDA is available")
    parser.add_argument("--no_tf32", dest="use_tf32", action="store_false", help="Disable TF32 matmul kernels on supported NVIDIA GPUs")
    parser.set_defaults(pin_memory=True, use_tf32=True)
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--validate_epochs", type=int, default=5, help="Calculate validation loss every N epochs")
    parser.add_argument("--max_iterations", type=float, default=float("inf"), help="Maximum number of training iterations (global steps). Training will stop when this is exceeded. Default is infinity (no limit).")
    
    # Output args
    parser.add_argument("--output_dir", type=str, default="level-diffusion-output", help="Output directory")
    parser.add_argument("--best_model_criterion", type=str, default=None, choices=["val_loss", "caption_score"],
                        help="Best checkpoint and early-stopping criterion. By default, deterministic-caption training uses caption_score and LLM-caption training uses val_loss. Caption score cannot select checkpoints when any LLM source is used.")
    
    # Diffusion scheduler args
    parser.add_argument("--num_train_timesteps", type=int, default=1000, help="Number of diffusion timesteps")
    parser.add_argument("--num_inference_timesteps", type=int, default=common_settings.NUM_INFERENCE_STEPS, help="Number of diffusion timesteps during inference (samples, caption adherence)")
    parser.add_argument("--beta_schedule", type=str, default="linear", help="Beta schedule type")
    parser.add_argument("--beta_start", type=float, default=0.0001, help="Beta schedule start value")
    parser.add_argument("--beta_end", type=float, default=0.02, help="Beta schedule end value")
    
    parser.add_argument("--config", type=str, default=None, help="Path to JSON config file with training parameters.")
    parser.add_argument("--auto_resume", action="store_true", default=False,
                         help="If output_dir already exists and contains checkpoints, resume automatically "
                              "without the interactive (y/n) prompt. Needed for unattended/orchestrated runs, "
                              "since a headless process has no stdin to answer the prompt with.")

    # For caption score calculation
    parser.add_argument("--tileset", default=None, help="Descriptions of individual tile types. If omitted, defaults to the per-game value below.")
    parser.add_argument("--describe_absence", action="store_true", default=False, help="Indicate when there are no occurrences of an item or structure")
    parser.add_argument("--plot_validation_caption_score", action="store_true", default=False, help="Plot rule-based caption adherence for deterministic captions; enabled automatically whenever deterministic captions are used with validation data.")
    parser.add_argument("--plot_clip_score", action="store_true", default=False, help="Plot validation CLIP scores (automatically enabled for conditional training with validation data)")

    # Dataset augmentation / checkpointed dataset saving
    parser.add_argument("--auto_augment", action="store_true", help="Enable dataset growth from generated captions after reaching a target caption score")
    parser.add_argument("--auto_augment_threshold", type=float, default=0.8, help="Validation caption score threshold to begin dataset augmentation")
    parser.add_argument("--no_traversability_check", dest="traversability_check", action="store_false", default=True, help="Disable the level traversability check before adding generated samples to the training set")

    parser.add_argument("--auto_augment_max_new_samples", type=int, default=10, help="Max new samples to add per augmentation run")    
    parser.add_argument("--auto_augment_max_dataset_size",type=int,default=7000,help="Maximum total size the training dataset is allowed to grow to")
    parser.add_argument("--auto_augment_save_images", action="store_true", help="Save images for newly added augmented samples")
    parser.add_argument("--auto_augment_json", type=str, default="augmented_dataset.json", help="Path (relative to output_dir if not absolute) to save the augmented training dataset JSON. Accumulates samples across epochs unless --auto_augment_save_checkpoints_dataset is enabled for per-epoch files.")
    parser.add_argument("--auto_augment_save_checkpoints_dataset", action="store_true", help="Save a checkpoint of the training dataset along with the augmented JSON after each augmentation run")

    # CLIP-based alignment scoring. Complements the deterministic
    # caption-adherence score above and, unlike it, works for free-form LLM captions since it
    # doesn't rely on parsing the caption back into structured claims.
    parser.add_argument("--no_clip_score", action="store_false", dest="use_clip_score", help="Disable CLIP scoring (not permitted for conditional training with validation data).")
    parser.add_argument("--clip_model_name", type=str, default="openai/clip-vit-base-patch32", help="Hugging Face CLIP model to use when --use_clip_score is set.")

    # For block2vec embedding model
    parser.add_argument("--block_embedding_model_path", type=str, default=None, help="Path to trained block embedding model (.pt)")

    # Allows for optional loss function: default is MSE and cross-entropy is the alternative
    parser.add_argument(
        "--loss_type",
        type=str,
        default="COMBO",
        choices=["MSE", "REC", "COMBO"],
        help="Loss function to use: 'MSE' for mean squared error (default), 'REC' for reconstuction loss, 'COMBO' for both (TODO: add weight parameter)",
    )

    parser.add_argument(
        "--game",
        type=str,
        default="Mario",
        choices=common_settings.GAME_CLI_CHOICES,
        help="Which game to create a model for (affects sample style and tile count)"
    )

    parser.add_argument(
        "--sprite_temperature_n",
        type=int,
        default=None,
        help="If set, enables per-sprite temperature scaling with the specified n (e.g., 2, 4, 8) during inference."
    )

    parser.add_argument("--use_early_stopping", action="store_true", help="Stop training if validation/caption performance stagnate")
    parser.add_argument(
        "--patience",
        type=int,
        default=30,
        help="Number of epochs to wait for improvement before early stopping."
    )

    args = parser.parse_args()
    if args.mixed_precision == "fp16" and not torch.cuda.is_available():
        print("Warning: No CUDA device found, falling back from fp16 to no mixed precision.")
        args.mixed_precision = "no"
    return args

# TODO: We'll probably want to move this somewhere else eventually
# REVISION CANDIDATE: self-contained utility, no dependency on main()'s local state -
# a good fit for the same training_utils.py mentioned above.
def compute_sprite_scaling_factors(json_path, num_tiles, n):
    """
    Computes per-sprite scaling factors for temperature scaling.
    Args:
        json_path (str): Path to your level JSON file.
        num_tiles (int): Number of tile types.
        n (int): The temperature scaling root (e.g., 2, 4, 8).
    Returns:
        torch.Tensor: Scaling factors of shape [num_tiles].
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    counts = [0] * num_tiles
    for entry in data:
        # Assumes entry['level'] is a 2D array of tile indices
        level = entry.get('level')
        if level is not None:
            for row in level:
                for tile in row:
                    counts[tile] += 1
    # Avoid division by zero for unused tiles
    counts = [c if c > 0 else 1 for c in counts]
    scalings = [c ** (1 / n) for c in counts]
    min_scaling = min(scalings)
    scalings = [s / min_scaling for s in scalings]
    return torch.tensor(scalings, dtype=torch.float32)

# REVISION CANDIDATE: find_latest_checkpoint, copy_log_up_to_epoch, and
# infer_global_step_from_log are self-contained (no dependency on main()'s local state)
# and could also move to training_utils.py alongside the loss functions above.
def find_latest_checkpoint(output_dir):
    """Find the latest checkpoint directory and extract its epoch number."""
    checkpoints = glob.glob(os.path.join(output_dir, "checkpoint-*"))
    if not checkpoints:
        return None, None
    # Extract epoch numbers and find the max
    pattern = re.compile(r"checkpoint-(\d+)")
    epochs = [(int(pattern.search(os.path.basename(c)).group(1)), c) for c in checkpoints if pattern.search(os.path.basename(c))]
    if not epochs:
        return None, None
    latest_epoch, latest_ckpt = max(epochs, key=lambda x: x[0])
    return latest_ckpt, latest_epoch

def copy_log_up_to_epoch(output_dir, log_file, resume_epoch, log_pattern):
    """
    Find the most recent previous log in output_dir (excluding log_file itself),
    and copy entries up to resume_epoch into log_file.
    """
    # Find all previous log files except the new one
    log_files = [
        f for f in glob.glob(os.path.join(output_dir, log_pattern))
        if os.path.abspath(f) != os.path.abspath(log_file)
    ]
    if not log_files:
        raise RuntimeError(f"No previous log files found in {output_dir} matching pattern {log_pattern}.")

    # Pick the most recent one by modification time
    prev_log_file = max(log_files, key=os.path.getmtime)
    print(f"Copying log entries from {prev_log_file} up to epoch {resume_epoch} into {log_file}")

    with open(prev_log_file, 'r') as fin, open(log_file, 'w') as fout:
        for line in fin:
            try:
                entry = json.loads(line)
                if entry.get("epoch", -1) <= resume_epoch:
                    fout.write(line)
            except Exception as e:
                raise RuntimeError(f"Malformed log line in {prev_log_file}: {line.strip()} ({e})")
    print(f"Truncated log file {log_file} to only include entries up to epoch {resume_epoch}")

def infer_global_step_from_log(log_file):
    """
    Reads the last valid 'step' value from the log file.
    Returns 0 if the log is empty or no step is found.
    """
    global_step = 0
    try:
        with open(log_file, 'r') as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    if "step" in entry:
                        global_step = entry["step"]
                except Exception:
                    continue
    except Exception as e:
        raise RuntimeError(f"Could not read log file {log_file} to infer global step: {e}")
    return global_step

# Measures whole-run energy (codecarbon for CPU/RAM, plus a utilization-based GPU
# estimate since this hardware exposes no NVML power telemetry), prints one summary on
# completion and saves it to <output_dir>/energy_report.json. See util/energy_tracking.py.
@track_energy(project_name="train_diffusion")
def main():
    args = parse_args()

    """
        The following logic defines the loss function variable based on user input.
        Note: The model expects one-hot encoded targets for both loss types..
    """
    if args.loss_type == "MSE":
        loss_fn = mse_loss
    elif args.loss_type == "REC":
        loss_fn = reconstruction_loss
    elif args.loss_type == "COMBO":
        loss_fn = combined_loss
    else:
        raise ValueError(f"Unknown loss type: {args.loss_type}")
    # Print the selected loss function to console
    print(f"Using loss function: {args.loss_type}")

    # Was a hand-rolled if-elif chain duplicating common_settings.get_game_config(), which
    # already maps each --game choice to its tile count and tileset path. Note the previous
    # MM-Full branch pointed at '../TheVGLC/MegaMan/MM.json', which was confirmed incorrect;
    # get_game_config() resolves MM-Full to MM_FULL_TILESET instead.
    game_config = common_settings.get_game_config(args.game)
    args.num_tiles = game_config["tile_count"]
    args.tileset = game_config["tileset"]

    print("Setting num tiles to {} and tileset to {}".format(args.num_tiles, args.tileset))

    # Check if config file is provided before training loop begins
    if hasattr(args, 'config') and args.config:
        config = gen_train_help.load_config_from_json(args.config)
        args = gen_train_help.update_args_from_config(args, config)
        print("Training will use parameters from the config file.")

    if (not 0 <= args.ema_min_decay <= args.ema_decay < 1 or args.ema_update_after_step < 0
            or not math.isfinite(args.ema_inv_gamma) or args.ema_inv_gamma <= 0
            or not math.isfinite(args.ema_power) or args.ema_power <= 0):
        raise ValueError("EMA decay must satisfy 0 <= min_decay <= decay < 1, update_after_step "
                         "must be nonnegative, and warmup parameters must be finite and positive")

    # Resolve after loading the config so CLI and JSON overrides have identical behavior.
    # Rule-based adherence is measured only against deterministic captions. When LLM sources
    # are included, validation loss remains the only checkpoint/early-stopping criterion.
    # When validation data is available, also track both conditional CLIP scores.
    (args.best_model_criterion, args.plot_validation_caption_score,
     args.plot_clip_score) = configure_validation_metrics(
        args.best_model_criterion, args.text_conditional, args.caption_source_keys,
        args.val_json, args.plot_validation_caption_score, args.use_clip_score,
        not args.llm_only)
    if args.auto_augment and args.best_model_criterion != "caption_score":
        raise ValueError("--auto_augment requires --best_model_criterion caption_score")
    if not args.val_json and args.use_early_stopping:
        raise ValueError("--use_early_stopping requires --val_json")
    if not args.val_json and args.lr_scheduler_type == "plateau":
        raise ValueError("--lr_scheduler_type plateau requires --val_json")
    if args.val_json:
        print(f"Best checkpoint and early stopping criterion: {args.best_model_criterion}")
    else:
        print("No validation dataset: validation metrics and best checkpoint selection are disabled; the final model uses the last weights.")

    # Check if output directory already exists
    if os.path.exists(args.output_dir):
        checkpoints = glob.glob(os.path.join(args.output_dir, "checkpoint-*"))
        if checkpoints:
            if args.auto_resume:
                print(f"Output directory '{args.output_dir}' already exists and contains checkpoints. "
                      f"--auto_resume is set, resuming automatically.")
            else:
                user_input = input(f"Output directory '{args.output_dir}' already exists and contains checkpoints. Resume training from last checkpoint? (y/n): ").strip().lower()
                if user_input != 'y':
                    print("Exiting. Please remove the directory or choose a different output directory.")
                    exit()
            resume_training = True
        else:
            raise RuntimeError(f"Output directory '{args.output_dir}' already exists but contains no checkpoints. Please remove it or choose a different name.")
    else:
        os.makedirs(args.output_dir)
        resume_training = False

    # Energy report lives with the model it measured; a resumed run adds to its history.
    run_report.set_path(os.path.join(args.output_dir, run_report.MODEL_REPORT_NAME),
                        append=resume_training)

    if args.negative_prompt_training and not args.text_conditional:
        raise ValueError("Negative prompt training requires text conditioning to be enabled")
    
    if args.split_pretrained_sentences and not args.pretrained_language_model:
        raise ValueError("Sentence splitting requires the use of a pretrained language model")

    if args.caption_source_keys:
        if args.negative_prompt_training:
            raise ValueError("Keyed captions cannot be combined with --negative_prompt_training")
        if not args.text_conditional:
            raise ValueError("Keyed captions must be combined with --text_conditional")
        if any(key in (RULE_BASED_CAPTION_KEY, LEGACY_CAPTION_KEY) for key in args.caption_source_keys):
            raise ValueError("Rule-based captions are included by default, not through --caption_source_keys")
    if args.llm_only and not args.caption_source_keys:
        raise ValueError("--llm_only requires --caption_source_keys")

    if args.captions_per_key is not None:
        if args.captions_per_key < 1:
            raise ValueError(f"--captions_per_key must be a positive integer, got {args.captions_per_key}")

    # --multiple_captions only makes sense for text-conditional, non-negative training; clear
    # the flag (rather than erroring) for the incompatible modes so unconditional and
    # negative-prompt runs still work when it is passed.
    if args.multiple_captions and not args.caption_source_keys:  # caption_source_keys handles its own selection
        if not args.text_conditional:
            raise ValueError("--multiple_captions must be combined with --text_conditional")
        elif args.negative_prompt_training:
            raise ValueError("--multiple_captions not compatible with --negative_prompt_training")
    if (args.multiple_captions or args.llm_only) and args.augment:
        # LLM and legacy multi-caption selection does not use phrase-shuffle augmentation.
        print("Note: --augment is ignored while multiple-caption selection is active; caption selection is the only augmentation.")
        args.augment = False

    """
    If sprite temperature scaling is enabled and the model is unconditional, 
    then compute the scaling factors.
    Note: Applying per-sprite temperature scaling could conflict with the intent of the prompt
    on conditional models. Thus, this argument is only for unconditional models.
    """
    sprite_scaling_factors = None
    if (not args.text_conditional) and (args.sprite_temperature_n is not None):
        raise ValueError("temperature scaling not currently implemented")
        sprite_scaling_factors = compute_sprite_scaling_factors(
            args.json, args.num_tiles, args.sprite_temperature_n
        )
        print(f"Sprite scaling factors: {sprite_scaling_factors}")


    # Set random seeds for reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = args.use_tf32
        torch.backends.cudnn.allow_tf32 = args.use_tf32
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high" if args.use_tf32 else "highest")
    
    # Setup accelerator
    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=args.gradient_accumulation_steps
    )
    
    # Initialize tokenizer
    if args.pkl:
        tokenizer = Tokenizer()
        tokenizer.load(args.pkl)
    else:
        tokenizer = None

    # Load text embedding model if text conditioning is enabled
    text_encoder = None
    tokenizer_hf = None #We don't need the huggingface tokenizer if we're using our own, varible initialization done to avoid future errors
    if args.text_conditional and args.pretrained_language_model: #Default to huggingface model, if it exists
        # Shared loader handles mean-pooled encoders (MiniLM, GTE) and the CLIP text tower.
        text_encoder, tokenizer_hf, model_embedding_dim = st_helper.load_pretrained_encoder(
            args.pretrained_language_model, accelerator.device)
        text_encoder.eval() # Set to evaluation mode
        print(f"Loaded text encoder from {args.pretrained_language_model}")
    elif args.text_conditional and args.mlm_model_dir:
        text_encoder = TransformerModel.from_pretrained(args.mlm_model_dir).to(accelerator.device)
        text_encoder.eval()  # Set to evaluation mode
        model_embedding_dim = text_encoder.embedding_dim #Done to allow for cross-functionality with the huggingface model
        print(f"Loaded text encoder from {args.mlm_model_dir}")
    
    data_mode = "diff_text"

    # Load block embedding model if specified
    block_embeddings = None
    embedding_dim = None
    if args.block_embedding_model_path:
        try:
            block2vec = Block2Vec.from_pretrained(args.block_embedding_model_path)
            block_embeddings = block2vec.get_embeddings()
            embedding_dim = block_embeddings.shape[1]
            print(f"Loaded block embeddings from {args.block_embedding_model_path} with dimension {embedding_dim}")
            print("Block embedding model loaded successfully.")
        except Exception as e:
            print(f"Error loading block embedding model: {e}")
            raise
    else:
        print("No block embedding model specified. One-hot encoding enabled.")

    # Under --complete_levels the dataset pads variable-size levels to per-bucket shapes.
    # Resolve the pad tile (default: the 'null'-descriptor tile from the tileset) and the
    # UNet spatial divisor so bucket pad dimensions stay denoisable.
    pad_tile_id = args.pad_tile_id
    unet_factor = 2 ** (len(args.dim_mults) - 1)
    if args.complete_levels and pad_tile_id is None:
        _, _, char_to_id, tile_descriptors = extract_tileset(args.tileset)
        null_chars = [c for c, d in tile_descriptors.items() if 'null' in d]
        if not null_chars:
            raise ValueError("--complete_levels needs a pad tile: no 'null' tile in --tileset; pass --pad_tile_id explicitly.")
        pad_tile_id = char_to_id[null_chars[0]]
        print(f"Resolved pad_tile_id={pad_tile_id} ('{null_chars[0]}') from {args.tileset}")

    train_dataloader, val_dataloader, sample_shapes = gen_train_help.create_dataloaders(json_path=args.json,
                                        val_json=args.val_json, tokenizer=tokenizer, data_mode=data_mode,
                                        augment=args.augment, num_tiles=args.num_tiles,
                                        negative_prompt_training=args.negative_prompt_training,
                                        block_embeddings=block_embeddings, batch_size=args.batch_size,
                                        persistent_workers=(not args.auto_augment),
                                        multiple_captions=args.multiple_captions,
                                        caption_source_keys=args.caption_source_keys,
                                        captions_per_key=args.captions_per_key,
                                        include_rule_based_caption=not args.llm_only,
                                        require_captions=args.text_conditional,
                                        bucket_levels=args.complete_levels, num_buckets=args.num_buckets,
                                        pad_tile_id=pad_tile_id, unet_factor=unet_factor,
                                        num_workers=args.num_workers,
                                        pin_memory=(args.pin_memory and torch.cuda.is_available()))

    caption_score_dataloader = val_dataloader
    if args.caption_source_keys and not args.llm_only and args.plot_validation_caption_score:
        rule_samples = [sample for sample in val_dataloader.dataset.data if rule_based_caption(sample)]
        if not rule_samples:
            raise ValueError("Mixed validation requires at least one rule-based caption for adherence scoring")
        rule_dataset = LevelDataset(
            data_as_list=rule_samples, tokenizer=tokenizer, shuffle=False, mode=data_mode,
            augment=False, num_tiles=args.num_tiles, block_embeddings=block_embeddings,
            bucket_levels=args.complete_levels, num_buckets=args.num_buckets,
            pad_tile_id=pad_tile_id, unet_factor=unet_factor)
        caption_score_dataloader = DataLoader(
            rule_dataset,
            batch_sampler=gen_train_help.BucketBatchSampler(
                rule_dataset, args.batch_size, drop_last=False, shuffle=False),
            num_workers=args.num_workers, pin_memory=(args.pin_memory and torch.cuda.is_available()))

    # Persist the BucketBatchSampler's scene shapes alongside the model so post-training
    # tools (evaluate_caption_adherence.py, run_diffusion.py) can randomize generated sizes
    # over the same range the model was trained on, without re-reading the training dataset.
    # shapes are (height, width) tuples; "widths" is kept for backward compatibility.
    if sample_shapes:
        sample_widths = [w for (_h, w) in sample_shapes]
        with open(os.path.join(args.output_dir, "training_widths.json"), "w") as f:
            json.dump({
                "shapes": sorted([list(s) for s in sample_shapes]),
                "widths": sorted(sample_widths),
                "min": min(sample_widths),
                "max": max(sample_widths),
            }, f, indent=4)

    # Also, if the caption is already present in the training dataset, we can skip it to avoid duplicates
    # Important: two captions could have their phrases in different orders but still be essentially the same, so we should check for that as well
    # Idea: at start of training, get all the captions, sort the phrases in a cannonical form and store in a set.
    # Then for each new caption, we can check if it's already in the set before adding to the dataset and only add if it's new. 
    # Make sure this caption is also put in cannonical form first.
    
    def canonicalize_caption(caption):
        phrases = [phrase.strip() for phrase in caption.split('.') if phrase.strip()]
        phrases = sorted(set(phrases))
        return ". ".join(phrases) + "." if phrases else ""

    # TODO: Only do the following code if using augment
    seen_caption_set = set() 
    train_dataset = train_dataloader.dataset 
    for i in range(len(train_dataset)): 
        sample = train_dataset[i] 
        if isinstance(sample, (list, tuple)) and len(sample) > 1: 
            caption_text = sample[1] 
        else:
            caption_text = str(sample) 
        seen_caption_set.add(canonicalize_caption(caption_text)) 

    if args.complete_levels and sample_shapes:
        # Scenes vary in size across buckets; the UNet is fully convolutional so sample_size is
        # only the config default. Use the largest bucket shape so it covers every bucket.
        scene_height = max(h for (h, _w) in sample_shapes)
        scene_width = max(w for (_h, w) in sample_shapes)
    else:
        first_sample = train_dataloader.dataset[0]
        scene_height = first_sample[0].shape[1]
        scene_width = first_sample[0].shape[2]

    print(f"Scene height: {scene_height}")
    print(f"Scene width: {scene_width}")

    if args.text_conditional:
        sample_captions, sample_negative_captions = gen_train_help.get_random_training_samples(train_dataloader, args.negative_prompt_training, args.output_dir, game=args.game, block_embeddings=block_embeddings)

    # if there is no block embedding model, set the channels to num_tiles
    in_channels = embedding_dim if args.block_embedding_model_path else args.num_tiles
    # else set channels to the embedding dimension of the model
    out_channels = in_channels


    # Setup the UNet model - use conditional version if text conditioning is enabled
    if args.text_conditional:
        model = UNet2DConditionModel(
            sample_size=(scene_height, scene_width),  # Fixed size for your level scenes
            in_channels=in_channels,  # Number of tile types (for one-hot encoding)
            out_channels=out_channels,
            layers_per_block=args.num_res_blocks,
            block_out_channels=[args.model_dim * mult for mult in args.dim_mults],
            down_block_types=args.down_block_types,
            up_block_types=args.up_block_types,
            cross_attention_dim=model_embedding_dim,  # Match the embedding dimension
            attention_head_dim=args.attention_head_dim,  # Number of attention heads
        )
        # Add flag for negative prompt support if enabled
        if args.negative_prompt_training:
            model.negative_prompt_support = True
    else:
        model = UNet2DModel(
            sample_size=(scene_height, scene_width),  # Fixed size for your level scenes
            in_channels=in_channels,  # Number of tile types (for one-hot encoding)
            out_channels=out_channels,
            layers_per_block=args.num_res_blocks,
            block_out_channels=[args.model_dim * mult for mult in args.dim_mults],
            down_block_types = [item.replace("CrossAttn", "") for item in args.down_block_types],
            up_block_types=[item.replace("CrossAttn", "") for item in args.up_block_types],
            attention_head_dim=args.attention_head_dim,  # Number of attention heads: only matters if some AttnDownBlock2D or AttnUpBlock2D are used
        )

    if args.gradient_checkpointing:
        model.enable_gradient_checkpointing()
    
    # Setup the noise scheduler
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=args.num_train_timesteps,
        beta_schedule=args.beta_schedule,
        beta_start=args.beta_start,
        beta_end=args.beta_end,
    )
    
    # Setup optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=0.01,  # Add weight decay to prevent overfitting
        betas=(0.9, 0.999)  # Default AdamW betas
    )
    
    # Setup learning rate scheduler
    total_training_steps = (len(train_dataloader) * args.num_epochs) // args.gradient_accumulation_steps
    warmup_steps = int(total_training_steps * args.lr_warmup_percentage)  

    print(f"Warmup period will be {warmup_steps} steps out of {total_training_steps}")

    # REVISION CANDIDATE: build_lr_scheduler is self-contained (no dependency on main()'s local
    # state beyond the args/optimizer/warmup_steps it's passed) and could move to
    # training_utils.py alongside the loss functions above.
    def build_lr_scheduler(optimizer, warmup_steps, total_training_steps):
        """
        Builds the LR scheduler selected by --lr_scheduler_type.
        'cosine': warmup then cosine decay to ~0 over total_training_steps, stepped once per
            optimizer step (unchanged default behavior).
        'plateau': warmup is applied manually (see apply_manual_warmup below) since
            ReduceLROnPlateau has no warmup concept of its own; after warmup, LR is held
            constant until validation loss plateaus, at which point ReduceLROnPlateau reduces
            it. Stepped once per validation check (with the val_loss metric), not per batch.
        """
        if args.lr_scheduler_type == "plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=args.lr_plateau_factor,
                patience=args.lr_plateau_patience,
                threshold=args.lr_plateau_threshold,
                min_lr=args.lr_plateau_min_lr,
            )
        else:
            scheduler = get_cosine_schedule_with_warmup(
                optimizer=optimizer,
                num_cycles=args.lr_scheduler_cycles,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_training_steps,
            )
        return scheduler

    def apply_manual_warmup(optimizer, step, warmup_steps, base_lr):
        """
        Only used when --lr_scheduler_type plateau: linearly ramps LR from 0 to base_lr over
        the first warmup_steps optimizer steps, since ReduceLROnPlateau has no warmup of its
        own and would otherwise start straight at the (possibly too-high) target LR.
        """
        if warmup_steps <= 0 or step >= warmup_steps:
            return
        warmup_lr = base_lr * float(step + 1) / float(warmup_steps)
        for param_group in optimizer.param_groups:
            param_group["lr"] = warmup_lr

    lr_scheduler = build_lr_scheduler(optimizer, warmup_steps, total_training_steps)
    
    # Prepare for training with accelerator
    model, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, lr_scheduler
    )
    
    # Training loop
    global_step = 0
    progress_bar = tqdm(total=args.num_epochs * len(train_dataloader), disable=not accelerator.is_local_main_process)
    progress_bar.set_description("Steps")
    
    # Get formatted timestamp for filenames
    formatted_date = datetime.now().strftime(r'%Y%m%d-%H%M%S')

    # Create log files
    log_file = os.path.join(args.output_dir, f"training_log_{formatted_date}.jsonl")
    config_file = os.path.join(args.output_dir, f"hyperparams_{formatted_date}.json")

    dataset_growth_log_file = None
    if args.auto_augment:
        dataset_growth_log_file = os.path.join(
            args.output_dir,
            f"dataset_growth_log_{formatted_date}.jsonl"
        )

    # Save hyperparameters to JSON file
    if accelerator.is_local_main_process:
        hyperparams = vars(args)
        with open(config_file, "w") as f:
            json.dump(hyperparams, f, indent=4)
        interactive_defaults = {
            "game": args.game,
            "load_data": os.path.abspath(args.json),
            "caption_source_keys": args.caption_source_keys,
            "tileset": args.tileset,
        }
        with open(os.path.join(args.output_dir, "interactive_defaults.json"), "w") as f:
            json.dump(interactive_defaults, f, indent=4)
        print(f"Saved configuration to: {config_file}")

    if args.auto_augment:
        augmented_samples_dir = os.path.join(
            args.output_dir,
            "augmented_samples"
        )

        os.makedirs(augmented_samples_dir, exist_ok=True)
  
    # Add function to log metrics
    def log_metrics(epoch, loss, lr, step=None, val_loss=None, ema_val_loss=None):
        if accelerator.is_local_main_process:
            log_entry = {
                "epoch": epoch,
                "loss": loss,
                "lr": lr,
                "step": step if step is not None else epoch * len(train_dataloader),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            if val_loss is not None:
                log_entry["val_loss"] = val_loss
            if ema_val_loss is not None:
                log_entry["ema_val_loss"] = ema_val_loss
            with open(log_file, 'a') as f:
                f.write(json.dumps(log_entry) + '\n')

    def log_dataset_growth(epoch, dataset_size, added_samples=0, step=None):
        if (
            accelerator.is_local_main_process and
            dataset_growth_log_file is not None
        ):
            log_entry = {
                "epoch": epoch,
                "dataset_size": dataset_size,
                "new_samples_added": added_samples,
                "step": step if step is not None else global_step,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }

            with open(dataset_growth_log_file, 'a') as f:
                    f.write(json.dumps(log_entry) + '\n')

    # Initialize plotter if we're on the main process
    plotter, plot_thread = None, None

    caption_score_plotter, caption_score_plot_thread = None, None
    text_clip_score_plotter, text_clip_score_plot_thread = None, None
    scene_clip_score_plotter, scene_clip_score_plot_thread = None, None
    dataset_growth_plotter, dataset_growth_plot_thread = None, None
    clip_model, clip_processor = None, None
    
    caption_score_log_file = os.path.join(args.output_dir, f"caption_score_log_{formatted_date}.jsonl")
    caption_score_by_width_png = os.path.join(args.output_dir, f"caption_score_by_width_{formatted_date}.png")
    clip_score_log_file = os.path.join(args.output_dir, f"clip_score_log_{formatted_date}.jsonl")

    if accelerator.is_local_main_process:
        plotter, plot_thread = gen_train_help.start_plotter(log_file=log_file, output_dir=args.output_dir,
                                            left_key='loss', right_key='val_loss', left_label='Training Loss', 
                                            right_label='Validation Loss', png_name='training_loss')
        
        caption_score_plotter = None
        if args.plot_validation_caption_score:
            # Caption score plotter
            caption_score_plotter, caption_score_plot_thread = gen_train_help.start_plotter(
                                            log_file=caption_score_log_file, output_dir=args.output_dir,
                                            left_key='caption_score', right_key=None, left_label='Caption Match Score', 
                                            right_label=None, png_name='caption_score')

        if args.plot_clip_score and args.use_clip_score:
            text_clip_score_plotter, text_clip_score_plot_thread = gen_train_help.start_plotter(
                                            log_file=clip_score_log_file, output_dir=args.output_dir,
                                            left_key='text_clip_score', right_key=None, left_label='Text-Image CLIP Score',
                                            right_label=None, png_name='text_clip_score')

            scene_clip_score_plotter, scene_clip_score_plot_thread = gen_train_help.start_plotter(
                                            log_file=clip_score_log_file, output_dir=args.output_dir,
                                            left_key='scene_clip_score', right_key=None, left_label='Scene-Image CLIP Score',
                                            right_label=None, png_name='scene_clip_score')

        if args.auto_augment:
            dataset_growth_plotter, dataset_growth_plot_thread = gen_train_help.start_plotter(
                log_file=dataset_growth_log_file,
                output_dir=args.output_dir,
                left_key='dataset_size',
                right_key=None,
                left_label='Dataset Size',
                right_label=None,
                png_name='dataset_growth'
            )
    
    # Validation runs on every process, although only the main process writes plots.
    if args.plot_clip_score:
        clip_model, clip_processor = load_clip_model(args.clip_model_name, accelerator.device)
        print(f"Loaded CLIP model {args.clip_model_name} for scoring generated samples.")
    if args.plot_validation_caption_score or args.plot_clip_score:
        _, id_to_char, char_to_id, tile_descriptors = extract_tileset(args.tileset)

    # Only used with early stopping
    patience = args.patience if hasattr(args, 'patience') else 30
    early_stop = False
    epochs_since_improvement = 0
    
    best_val_loss = float('inf')
    best_caption_score = float('-inf')
    # True once at least one "checkpoint-best" has been saved to disk (see save_checkpoint(...,
    # dir_name="checkpoint-best") below). Replaces the old in-memory best_model_state clone.
    have_best_checkpoint = False
    # Track the epoch of the last improvement
    best_epoch = 0
    ema_model = None
    ema_best_val_loss = float('inf')
    ema_best_caption_score = float('-inf')
    ema_best_epoch = 0
    have_ema_best_checkpoint = False
    ema_settings = dict(decay=args.ema_decay, min_decay=args.ema_min_decay,
                        update_after_step=args.ema_update_after_step, use_ema_warmup=args.ema_warmup,
                        inv_gamma=args.ema_inv_gamma, power=args.ema_power)
    # If resuming training, load the latest checkpoint
    start_epoch = 0
    global_step = 0

    if resume_training:
        latest_ckpt, latest_epoch = find_latest_checkpoint(args.output_dir)
        # Handles log file(s) before resuming
        copy_log_up_to_epoch(args.output_dir, log_file, latest_epoch, "training_log_*.jsonl")
        if args.text_conditional and args.plot_validation_caption_score and caption_score_log_file:
            copy_log_up_to_epoch(args.output_dir, caption_score_log_file, latest_epoch, "caption_score_log_*.jsonl")
        if args.text_conditional and args.plot_clip_score and clip_score_log_file:
            copy_log_up_to_epoch(args.output_dir, clip_score_log_file, latest_epoch, "clip_score_log_*.jsonl")

        if args.auto_augment and dataset_growth_log_file:
            copy_log_up_to_epoch(
                args.output_dir,
                dataset_growth_log_file,
                latest_epoch,
                "dataset_growth_log_*.jsonl"
            )

        if latest_ckpt is not None:
            # Use pipeline's from_pretrained to load everything from the checkpoint directory
            pipeline = get_pipeline(latest_ckpt)
            model = pipeline.unet
            noise_scheduler = pipeline.scheduler

            # Re-create the optimizer for the new model parameters
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=args.learning_rate,
                weight_decay=0.01,
                betas=(0.9, 0.999)
            )

            # Load optimizer state if it exists
            optimizer_path = os.path.join(latest_ckpt, "optimizer.pt")
            if os.path.exists(optimizer_path):
                optimizer.load_state_dict(torch.load(optimizer_path, map_location="cpu"))

            # When resuming:
            lr_scheduler_config_path = os.path.join(latest_ckpt, "lr_scheduler_config.json")
            if os.path.exists(lr_scheduler_config_path):
                with open(lr_scheduler_config_path, "r") as f:
                    scheduler_config = json.load(f)
                # Re-create whichever scheduler type this run was configured with.
                # scheduler_config["type"] is the source of truth (saved alongside each
                # checkpoint) so resuming still works correctly if --lr_scheduler_type isn't
                # re-passed identically on the command line.
                saved_scheduler_type = scheduler_config.get("type", "cosine")
                if saved_scheduler_type == "plateau" and not args.val_json:
                    raise ValueError("Resuming a plateau scheduler requires --val_json")
                if saved_scheduler_type == "plateau":
                    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                        optimizer,
                        mode="min",
                        factor=scheduler_config["factor"],
                        patience=scheduler_config["patience"],
                        threshold=scheduler_config["threshold"],
                        min_lr=scheduler_config["min_lr"],
                    )
                else:
                    lr_scheduler = get_cosine_schedule_with_warmup(
                        optimizer=optimizer,
                        num_cycles=scheduler_config["num_cycles"],
                        num_warmup_steps=scheduler_config["num_warmup_steps"],
                        num_training_steps=scheduler_config["num_training_steps"],
                    )
                # Now load the state dict into the new scheduler
                lr_scheduler_path = os.path.join(latest_ckpt, "lr_scheduler.pt")
                if os.path.exists(lr_scheduler_path):
                    lr_scheduler.load_state_dict(torch.load(lr_scheduler_path, map_location="cpu"))
            else:
                # Fallback to old behavior or raise an error
                raise RuntimeError("lr_scheduler_config.json not found in checkpoint. Cannot resume scheduler correctly.")

            # rewrap with accelerator
            model, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
                model, optimizer, train_dataloader, lr_scheduler
            )

            # After loading the pipeline and re-preparing with accelerator:
            early_stop_path = os.path.join(latest_ckpt, "early_stop_state.json")
            early_stop_state = {}
            if os.path.exists(early_stop_path):
                with open(early_stop_path, "r") as f:
                    early_stop_state = json.load(f)
                best_val_loss = early_stop_state.get("best_val_loss", float('inf'))
                best_caption_score = early_stop_state.get("best_caption_score", float('-inf'))
                best_epoch = early_stop_state.get("best_epoch", 0)
                epochs_since_improvement = early_stop_state.get("epochs_since_improvement", 0)
            else:
                best_val_loss = float('inf')
                best_caption_score = float('-inf')
                best_epoch = 0
                epochs_since_improvement = 0
                
            # A numbered checkpoint can precede checkpoint-best (e.g. after interruption),
            # or have been created under another criterion. Never load a future/incompatible
            # best into the resumed run; its best tracking must restart instead.
            have_best_checkpoint = bool(args.val_json) and os.path.isdir(os.path.join(args.output_dir, "checkpoint-best"))
            best_info_path = os.path.join(args.output_dir, "best_model_info.json")
            if have_best_checkpoint and os.path.exists(best_info_path):
                with open(best_info_path, "r") as f:
                    best_info = json.load(f)
                have_best_checkpoint = (
                    early_stop_state.get("best_model_criterion") == args.best_model_criterion
                    and best_info.get("criterion") == args.best_model_criterion
                    and best_info.get("best_epoch") == best_epoch
                    and best_epoch <= latest_epoch
                )
            else:
                have_best_checkpoint = False
            if not have_best_checkpoint:
                if args.val_json:
                    print("No compatible best checkpoint for this resume point; tracking a new best from resumed validation.")
                best_val_loss = float('inf')
                best_caption_score = float('-inf')
                best_epoch = 0
                epochs_since_improvement = 0

            if args.use_ema:
                ema_state_path = os.path.join(latest_ckpt, "ema_state.pt")
                if not os.path.exists(ema_state_path):
                    raise ValueError("Cannot resume with --use_ema: checkpoint has no EMA state")
                ema_model = EMAModel(cpu_parameters(accelerator.unwrap_model(model)), **ema_settings)
                ema_model.load_state_dict(torch.load(ema_state_path, map_location="cpu", weights_only=True))
                if any(getattr(ema_model, key) != value for key, value in ema_settings.items()):
                    raise ValueError("EMA settings must match the resumed checkpoint")
                ema_best_val_loss = early_stop_state.get("ema_best_val_loss", float('inf'))
                ema_best_caption_score = early_stop_state.get("ema_best_caption_score", float('-inf'))
                ema_best_epoch = early_stop_state.get("ema_best_epoch", 0)
                ema_info_path = os.path.join(args.output_dir, "best_ema_model_info.json")
                if os.path.isdir(os.path.join(args.output_dir, "checkpoint-ema-best")) and os.path.exists(ema_info_path):
                    with open(ema_info_path) as f:
                        ema_info = json.load(f)
                    have_ema_best_checkpoint = (
                        early_stop_state.get("best_model_criterion") == args.best_model_criterion
                        and ema_info.get("criterion") == args.best_model_criterion
                        and ema_info.get("best_epoch") == ema_best_epoch <= latest_epoch
                    )
                if not have_ema_best_checkpoint:
                    ema_best_val_loss, ema_best_caption_score = float('inf'), float('-inf')
                    ema_best_epoch, epochs_since_improvement = 0, 0
            elif os.path.exists(os.path.join(latest_ckpt, "ema_state.pt")):
                raise ValueError("Resuming an EMA run requires --use_ema")

            start_epoch = latest_epoch + 1
            global_step = infer_global_step_from_log(log_file)
            print(f"Resumed training from epoch {start_epoch}, global_step {global_step}")
        else:
            raise RuntimeError(f"No checkpoint found in {args.output_dir}. Please check the directory or remove it to start fresh.")

    if args.use_ema and ema_model is None:
        ema_model = EMAModel(cpu_parameters(accelerator.unwrap_model(model)), **ema_settings)
            
    # REVISION CANDIDATE: extracted from the inline "Save model every N epochs" block below so
    # that both the periodic save and the new remote checkpoint-stop request (see
    # checkpoint_stop_requested() above) share one implementation.
    def save_checkpoint(epoch, dir_name=None, ema_only=False):
        """
        Saves a full checkpoint (model/optimizer/scheduler/early-stop state) to
        output_dir/dir_name, defaulting to output_dir/checkpoint-{epoch}. Passing an explicit
        dir_name (e.g. "checkpoint-best") gives a stable location that's overwritten in place
        rather than accumulating one directory per save.
        """
        checkpoint_dir = os.path.join(args.output_dir, dir_name if dir_name is not None else f"checkpoint-{epoch}")
        # save the model
        if args.text_conditional:
            pipeline = TextConditionalDDPMPipeline(
                unet=accelerator.unwrap_model(model),
                scheduler=noise_scheduler,
                text_encoder=text_encoder,
                tokenizer=tokenizer_hf if args.pretrained_language_model else None,
                supports_pretrained_split=args.split_pretrained_sentences,
                block_embeddings=block_embeddings
            ).to(accelerator.device)
            # Save negative prompt support flag if enabled
            if args.negative_prompt_training:
                pipeline.supports_negative_prompt = True
        else:
            pipeline = UnconditionalDDPMPipeline(
                unet=accelerator.unwrap_model(model),
                scheduler=noise_scheduler,
                block_embeddings=block_embeddings
            )
            if sprite_scaling_factors is not None:
                pipeline.give_sprite_scaling_factors(sprite_scaling_factors)
        # Wait for all processes to synchronize before saving
        accelerator.wait_for_everyone()
        if not accelerator.is_main_process:
            accelerator.wait_for_everyone()
            return checkpoint_dir
        if ema_only:
            with ema_weights(ema_model, accelerator.unwrap_model(model)):
                pipeline.save_pretrained(checkpoint_dir)
            accelerator.wait_for_everyone()
            return checkpoint_dir
        pipeline.save_pretrained(checkpoint_dir)
        if ema_model is not None:
            torch.save(ema_model.state_dict(), os.path.join(checkpoint_dir, "ema_state.pt"))
            if dir_name != "checkpoint-best":
                ema_dir_name = (f"checkpoint-ema-{epoch}" if dir_name is None
                                else dir_name.replace("checkpoint-", "checkpoint-ema-", 1))
                with ema_weights(ema_model, accelerator.unwrap_model(model)):
                    pipeline.save_pretrained(os.path.join(args.output_dir, ema_dir_name))
        # Save optimizer state
        optimizer_path = os.path.join(checkpoint_dir, "optimizer.pt")
        torch.save(optimizer.state_dict(), optimizer_path)
        # Save LR scheduler state
        lr_scheduler_path = os.path.join(checkpoint_dir, "lr_scheduler.pt")
        torch.save(lr_scheduler.state_dict(), lr_scheduler_path)

        # Save early stopping state
        early_stop_state = {
            "best_val_loss": best_val_loss,
            "best_caption_score": best_caption_score,
            "best_epoch": best_epoch,
            "epochs_since_improvement": epochs_since_improvement,
            "best_model_criterion": args.best_model_criterion
        }
        if ema_model is not None:
            early_stop_state.update(ema_best_val_loss=ema_best_val_loss,
                                    ema_best_caption_score=ema_best_caption_score,
                                    ema_best_epoch=ema_best_epoch)
        early_stop_path = os.path.join(checkpoint_dir, "early_stop_state.json")
        with open(early_stop_path, "w") as f:
            json.dump(early_stop_state, f)

        # When saving checkpoint: record enough to reconstruct whichever scheduler type this
        # run used (see build_lr_scheduler / the resume block above).
        if args.lr_scheduler_type == "plateau":
            scheduler_config = {
                "type": "plateau",
                "factor": args.lr_plateau_factor,
                "patience": args.lr_plateau_patience,
                "threshold": args.lr_plateau_threshold,
                "min_lr": args.lr_plateau_min_lr,
            }
        else:
            scheduler_config = {
                "type": "cosine",
                "num_warmup_steps": warmup_steps,
                "num_training_steps": total_training_steps,
                "num_cycles": args.lr_scheduler_cycles,
            }
        with open(os.path.join(checkpoint_dir, "lr_scheduler_config.json"), "w") as f:
            json.dump(scheduler_config, f)
        accelerator.wait_for_everyone()
        return checkpoint_dir

    stop_request_path = os.path.join(args.output_dir, STOP_REQUEST_FILENAME)
    stopped_on_request = False
    last_completed_epoch = None

    for epoch in range(start_epoch, args.num_epochs):
        if args.use_early_stopping and early_stop:
            print(f"Early stopping at epoch {epoch+1} due to no improvement in {args.best_model_criterion} for {patience} epochs.")
            break

        if global_step >= args.max_iterations:
            print(f"Reached maximum training iterations ({args.max_iterations}). Stopping training.")
            break

        model.train()
        train_loss = 0.0
        
        for batch in train_dataloader:
            # Check once per step for a remote checkpoint-and-stop request. Checking every
            # step (rather than only once per epoch) keeps response time to roughly one
            # batch's duration even on long epochs.
            if checkpoint_stop_requested(args.output_dir):
                stopped_on_request = True
                break

            # Add explicit memory clearing at start of batch
            if args.auto_augment and torch.cuda.is_available():
                torch.cuda.empty_cache()

            with accelerator.accumulate(model):
                loss = process_diffusion_batch(
                    args, model, batch, noise_scheduler, loss_fn, tokenizer_hf, text_encoder, accelerator
                )
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                if ema_model is not None:
                    update_ema(ema_model, accelerator.unwrap_model(model), accelerator.sync_gradients,
                               accelerator.optimizer_step_was_skipped)
                if args.lr_scheduler_type == "plateau":
                    # ReduceLROnPlateau is stepped once per validation (with the val_loss
                    # metric) further down, not once per batch. During the warmup window we
                    # still need to ramp LR up manually since ReduceLROnPlateau has no warmup
                    # concept of its own.
                    apply_manual_warmup(optimizer, global_step, warmup_steps, args.learning_rate)
                else:
                    lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            train_loss += loss.detach().item()

            # Update progress bar
            progress_bar.update(1)
            logs = {"loss": loss.detach().item(), "step": global_step}
            progress_bar.set_postfix(**logs)
            
            # Detach tensors and clear memory
            del loss
            #if torch.cuda.is_available():
            #    torch.cuda.synchronize()

            
                        
            global_step += 1

        if stopped_on_request:
            print(f"\nCheckpoint-and-stop requested (found {stop_request_path}); "
                  f"saving checkpoint at epoch {epoch} and exiting without finishing this epoch.")
            saved_dir = save_checkpoint(epoch)
            try:
                os.remove(stop_request_path)
            except OSError:
                pass
            print(f"Checkpoint saved to {saved_dir}. Exiting with code {STOP_REQUEST_EXIT_CODE}.")
            progress_bar.close()
            sys.exit(STOP_REQUEST_EXIT_CODE)

        # Calculate average training loss for the epoch
        avg_train_loss = train_loss / len(train_dataloader)
        
        # Calculate validation loss if validation dataset exists and it's time to validate
        val_loss = None
        avg_caption_score = None
        avg_clip_score = None
        avg_scene_clip_score = None
        ema_val_loss = None
        ema_caption_score = None
        ema_clip_score = None
        ema_scene_clip_score = None
        width_scores = {}
        bad_generated_scenes = []
        val_loss_improved = False
        caption_score_improved = False
        if val_dataloader is not None and (epoch % args.validate_epochs == 0 or epoch == args.num_epochs - 1):
            model.eval()
            val_loss = 0.0
            # Deterministic validation: process_diffusion_batch draws its noise/timesteps from
            # this generator instead of the global (continuously-advancing) RNG stream. Reseeding
            # it fresh from args.seed every epoch means the same val batch sees the exact same
            # noise/timesteps every time it's evaluated, so val_loss differences across epochs
            # reflect real changes in the model rather than which random timesteps happened to be
            # sampled that epoch. This assumes val_dataloader iterates batches in a fixed order
            # (no shuffling), which is standard for validation loaders.
            val_generator = torch.Generator(device=accelerator.device).manual_seed(args.seed)
            with torch.no_grad():
                for val_batch in val_dataloader:
                    val_batch_loss = process_diffusion_batch(
                        args, model, val_batch, noise_scheduler, loss_fn, tokenizer_hf, text_encoder, accelerator,
                        generator=val_generator
                    )
                    val_loss += val_batch_loss.item()
                    # Clear memory after each validation batch
                    del val_batch_loss
                    #if torch.cuda.is_available():
                    #    torch.cuda.empty_cache()

            val_loss /= len(val_dataloader)

            # For the 'plateau' scheduler: step once per validation with the fresh val_loss,
            # not once per batch like the cosine scheduler. Held off until warmup has finished
            # so the manual warmup ramp (see apply_manual_warmup) and ReduceLROnPlateau's own
            # LR reductions don't fight over control of the LR.
            if args.lr_scheduler_type == "plateau" and global_step >= warmup_steps:
                lr_scheduler.step(val_loss)

            if args.text_conditional and (args.plot_validation_caption_score or args.plot_clip_score):
                # Compute caption match score for this data
                pipeline = TextConditionalDDPMPipeline(
                    unet=accelerator.unwrap_model(model), 
                    scheduler=noise_scheduler,
                    text_encoder=text_encoder,
                    tokenizer=tokenizer_hf if args.pretrained_language_model else None,
                    supports_pretrained_split=args.split_pretrained_sentences,
                    block_embeddings=block_embeddings
                ).to(accelerator.device)
                # Only use the positive captions for scoring

                # TODO: These should be argparse parameters
                # REVISION CANDIDATE: guidance_scale is read directly from common_settings here,
                # while num_inference_timesteps (used just below) is exposed as a CLI arg that
                # merely defaults to common_settings.NUM_INFERENCE_STEPS. Consider making both
                # CLI args with common_settings defaults, or neither, for consistency.
                guidance_scale = common_settings.GUIDANCE_SCALE
                # Match each caption's generation width to its source scene's width so multi-width
                # validation sets (e.g. 16 and 32 wide) are scored fairly instead of forcing every
                # caption to the single fixed scene_width. per_width_scores collects each sample's
                # score under the width it was generated at, for the per-width adherence plot below.
                # MM2 validation needs the MM2 tools; the SMB defaults misread the
                # MM2 tile vocabulary.
                if args.game == "MM2" and args.plot_validation_caption_score:
                    mm2_assign_fn, mm2_compare_fn = mm2_caption_tools(args.tileset)
                else:
                    mm2_assign_fn = mm2_compare_fn = None

                per_width_scores = {}
                result = calculate_caption_score_and_samples(
                    accelerator.device, pipeline, caption_score_dataloader, args.num_inference_timesteps, guidance_scale, args.seed,
                    id_to_char=id_to_char, char_to_id=char_to_id, tile_descriptors=tile_descriptors, describe_absence=args.describe_absence,
                    output=False, height=scene_height, width=scene_width,
                    match_scene_width=True, per_width_scores=per_width_scores,
                    game=args.game,
                    # Generating samples for CLIP does not imply rule-based caption scoring.
                    # LLM prompts cannot be compared meaningfully by the caption matcher.
                    compute_score=args.plot_validation_caption_score,
                    # MM2 caption tools (set just above); None for other games.
                    assign_caption_fn=mm2_assign_fn, compare_captions_fn=mm2_compare_fn,
                    # CLIP scores
                    compute_clip=args.plot_clip_score and args.use_clip_score,
                    clip_model=clip_model, clip_processor=clip_processor
                )
                # Standard, part of old MarioDiffusion, used in AIIDE 2025
                avg_caption_score, all_samples, all_prompts, compare_all_scores = result["avg_score"], result["all_samples"], result["all_prompts"], result["compare_all_scores"]
                # New CLIP scores
                avg_clip_score = result.get("avg_clip_score", None)
                avg_scene_clip_score = result.get("avg_scene_clip_score", None)

                # Collapse the per-width score lists into a mean score per width for this epoch.
                width_scores = {w: sum(s) / len(s) for w, s in per_width_scores.items() if s}
                
                # If auto-augmentation is enabled and the caption score meets the threshold, identify bad samples and add them to the training dataset
                if args.auto_augment and avg_caption_score is not None and avg_caption_score >= args.auto_augment_threshold:
                    # Calculate how many samples we can add without exceeding the max dataset size
                    remaining_capacity = ( 
                        args.auto_augment_max_dataset_size 
                        - len(train_dataset.data)
                    )
                    
                    max_to_add = max(
                        0,
                        min( 
                            args.auto_augment_max_new_samples,
                            remaining_capacity
                        )
                    )

                    bad_indices = [i for i, score in enumerate(compare_all_scores) if score < 1.0]

                    if bad_indices and max_to_add > 0:  # Only proceed if there are bad samples and we have capacity to add them
                        # MEMORY FIX: Convert all_samples only once and process incrementally.
                        # all_samples is a stacked (N,C,H,W) tensor for single-width runs, but a list
                        # of per-sample (C,H,W) tensors when widths differ (match_scene_width), since
                        # varying widths can't be stacked. Convert each separately in the list case.
                        if isinstance(all_samples, list):
                            bad_scenes_list = [convert_to_level_format(s.unsqueeze(0))[0].tolist() for s in all_samples]
                        else:
                            bad_scenes_list = convert_to_level_format(all_samples).tolist()

                        trav_game = astar.astar_traversability_check.RENDER_GAME_TO_TRAV[args.game]

                        for i in bad_indices:
                            # Stop once we've collected enough samples
                            if len(bad_generated_scenes) >= max_to_add:
                                break
                            try:
                                caption, details = assign_caption(
                                    bad_scenes_list[i],
                                    id_to_char,
                                    char_to_id,
                                    tile_descriptors,
                                    describe_locations=False,
                                    describe_absence=args.describe_absence,
                                    debug=False,
                                    return_details=True
                                )

                                if "broken" in caption:
                                    continue

                                canonical_caption = canonicalize_caption(caption)
                                if canonical_caption in seen_caption_set:
                                    continue

                                # Skip scenes that aren't traversable
                                if args.traversability_check and args.augment:
                                    traversable, _, _ = astar.astar_traversability_check.evaluate(
                                        trav_game,
                                        bad_scenes_list[i],
                                        id_to_char,
                                        tile_descriptors,
                                        100000,   # A* state-expansion budget per scene
                                        False,    # allow_weird (LodeRunner-only sideways digging)
                                    )
                                    if not traversable:
                                        continue

                                seen_caption_set.add(canonical_caption)

                                bad_generated_scenes.append({
                                    "prompt": all_prompts[i],
                                    "scene": bad_scenes_list[i],
                                    "score": compare_all_scores[i],
                                    RULE_BASED_CAPTION_KEY: caption
                                })

                            except Exception as e:
                                print(f"[Auto-Augment] Failed processing sample {i}: {e}")
                                continue

                        # MEMORY FIX: Explicitly free large intermediate tensors
                        del bad_scenes_list
                        del all_samples
                        del all_prompts
                        del compare_all_scores
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                    old_dataset_size = len(train_dataset.data)

                    if accelerator.is_local_main_process and len(bad_generated_scenes) > 0:
                        added_samples_path = os.path.join(
                            augmented_samples_dir,
                            f"added_samples_epoch_{epoch}.json"
                        )

                        with open(added_samples_path, 'w') as f:
                            json.dump(
                                [
                                    {
                                        "scene": sample["scene"],
                                        RULE_BASED_CAPTION_KEY: sample[RULE_BASED_CAPTION_KEY],
                                        "score": sample["score"],
                                        "prompt": sample["prompt"]
                                    }
                                    for sample in bad_generated_scenes
                                ],
                                f,
                                indent=4
                            )

                        print(f"[Auto-Augment] Saved added samples to {added_samples_path}")

                    # Save augmented samples to JSON if requested
                    if args.auto_augment_json and accelerator.is_local_main_process:
                        # Resolve path relative to output_dir if not absolute
                        save_path = args.auto_augment_json if os.path.isabs(args.auto_augment_json) else os.path.join(args.output_dir, args.auto_augment_json)
                        if args.auto_augment_save_checkpoints_dataset:
                            base, ext = os.path.splitext(save_path)
                            save_path = f"{base}_epoch_{epoch}{ext}"

                        existing_data = []

                        if os.path.exists(save_path):
                            with open(save_path, 'r') as f:
                                existing_data = json.load(f)

                        for sample in bad_generated_scenes:
                            existing_data.append({
                                "scene": sample["scene"],
                                RULE_BASED_CAPTION_KEY: sample[RULE_BASED_CAPTION_KEY]
                            })

                        with open(save_path, 'w') as f:
                            json.dump(existing_data, f, indent=4)

                        print(f"[Auto-Augment] Saved augmented dataset to {save_path}")

                    # train_dataset holds a direct reference to the underlying dataset object.
                    # Mutating train_dataset.data here is safe; the new DataLoader shares the same object.
                    for sample in bad_generated_scenes:
                        train_dataset.data.append({
                            "scene": sample["scene"],
                            RULE_BASED_CAPTION_KEY: sample[RULE_BASED_CAPTION_KEY]
                        })
                        if train_dataset.deterministic_caption_variants:
                            train_dataset.deterministic_caption_variants.append([
                                train_dataset._augment_caption(sample[RULE_BASED_CAPTION_KEY])
                                for _ in range(train_dataset.captions_per_key)
                            ])

                    new_dataset_size = len(train_dataset.data)

                    print(f"[Auto-Augment] Dataset grown to {new_dataset_size} samples (+{len(bad_generated_scenes)})")

                    # Recreate DataLoader only — do NOT re-prepare model/optimizer/scheduler
                    
                    # Try to gracefully shutdown workers from the previous DataLoader to avoid leaking
                    def _shutdown_dataloader_workers(dataloader):
                        try:
                            iterator = getattr(dataloader, "_iterator", None)
                            if iterator is not None:
                                shutdown = getattr(iterator, "_shutdown_workers", None)
                                if callable(shutdown):
                                    shutdown()
                            shutdown_fn = getattr(dataloader, "_shutdown_workers", None)
                            if callable(shutdown_fn):
                                shutdown_fn()
                        except Exception as e:
                            print(f"[Auto-Augment] Warning shutting down previous dataloader workers: {e}")

                    try:
                        _shutdown_dataloader_workers(train_dataloader)
                    except Exception:
                        pass

                    # Create a new DataLoader with multiple workers, but do NOT use persistent_workers.
                    # This retains parallel data loading without keeping worker processes and dataset copies alive across
                    # augmentation steps (safer memory usage than persistent_workers=True).
                    # Rebuild with BucketBatchSampler so newly added samples are re-bucketed by shape
                    new_sampler = gen_train_help.BucketBatchSampler(train_dataset, args.batch_size, drop_last=True, shuffle=True)
                    raw_new_loader = DataLoader(
                        train_dataset,
                        batch_sampler=new_sampler,
                        num_workers=4,
                        persistent_workers=False,
                    )
                    # Re-bucketing may surface new shapes from augmented samples; refresh benchmark shapes.
                    sample_shapes = new_sampler.shapes

                    train_dataloader = accelerator.prepare(raw_new_loader)

                    # Force garbage collection and GPU cache cleanup
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    # Update progress bar total to reflect the larger dataset for remaining epochs
                    added_batches = (new_dataset_size - old_dataset_size) // args.batch_size
                    remaining_epochs = args.num_epochs - epoch - 1

                    progress_bar.total += added_batches * remaining_epochs
                    progress_bar.refresh()

            if ema_model is not None:
                with ema_weights(ema_model, accelerator.unwrap_model(model)):
                    ema_val_loss = 0.0
                    val_generator = torch.Generator(device=accelerator.device).manual_seed(args.seed)
                    with torch.no_grad():
                        for val_batch in val_dataloader:
                            ema_val_loss += process_diffusion_batch(
                                args, model, val_batch, noise_scheduler, loss_fn, tokenizer_hf,
                                text_encoder, accelerator, generator=val_generator
                            ).item()
                    ema_val_loss /= len(val_dataloader)
                    if args.text_conditional and (args.plot_validation_caption_score or args.plot_clip_score):
                        ema_result = calculate_caption_score_and_samples(
                            accelerator.device, pipeline, caption_score_dataloader,
                            args.num_inference_timesteps, guidance_scale, args.seed,
                            id_to_char=id_to_char, char_to_id=char_to_id,
                            tile_descriptors=tile_descriptors, describe_absence=args.describe_absence,
                            output=False, height=scene_height, width=scene_width, match_scene_width=True,
                            game=args.game, compute_score=args.plot_validation_caption_score,
                            assign_caption_fn=mm2_assign_fn, compare_captions_fn=mm2_compare_fn,
                            compute_clip=args.plot_clip_score and args.use_clip_score,
                            clip_model=clip_model, clip_processor=clip_processor
                        )
                        ema_caption_score = ema_result["avg_score"]
                        ema_clip_score = ema_result.get("avg_clip_score")
                        ema_scene_clip_score = ema_result.get("avg_scene_clip_score")

            model.train()

            # Log caption match score
            if args.text_conditional and args.plot_validation_caption_score and accelerator.is_local_main_process and caption_score_log_file:
                with open(caption_score_log_file, 'a') as f:
                    log_entry = {
                        "epoch": epoch,
                        "caption_score": avg_caption_score,
                        **({"ema_caption_score": ema_caption_score} if ema_model is not None else {}),
                        "width_scores": width_scores,
                        "step": global_step,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    }
                    f.write(json.dumps(log_entry) + '\n')
                # Redraw the per-width adherence plot (one line per scene width). No-ops when there
                # is no per-width data, so it is safe on single-width runs.
                # TODO: Do width-based CLIP scores?
                plot_scores_by_width(caption_score_log_file, caption_score_by_width_png)

            if args.text_conditional and args.plot_clip_score and accelerator.is_local_main_process and clip_score_log_file:
                with open(clip_score_log_file, 'a') as f:
                    log_entry = {
                        "epoch": epoch,
                        "text_clip_score": avg_clip_score,
                        "scene_clip_score": avg_scene_clip_score,
                        **({"ema_text_clip_score": ema_clip_score,
                            "ema_scene_clip_score": ema_scene_clip_score} if ema_model is not None else {}),
                        "step": global_step,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    }
                    f.write(json.dumps(log_entry) + '\n')

            # Track the individual metric extrema for reporting, but select and stop using
            # only the requested criterion. A loss improvement must not reset patience for a
            # caption-selected run (or vice versa). Missing/non-finite values cannot improve.
            selected_improved = metric_improved(args.best_model_criterion, val_loss, avg_caption_score,
                                                best_val_loss, best_caption_score)
            val_loss_improved = metric_improved("val_loss", val_loss, avg_caption_score,
                                               best_val_loss, best_caption_score)
            caption_score_improved = metric_improved("caption_score", val_loss, avg_caption_score,
                                                    best_val_loss, best_caption_score)

            if caption_score_improved:
                best_caption_score = avg_caption_score

            if val_loss_improved:
                best_val_loss = val_loss

            if selected_improved:
                best_epoch = epoch
                have_best_checkpoint = True
                epochs_since_improvement = 0

                # Saved to disk immediately (into a stable "checkpoint-best" dir, overwritten
                # in place each time) rather than held only in memory until training finishes.
                # This means a crash partway through a long run doesn't lose the best model
                # found so far, and we're not holding a full extra copy of the model/optimizer
                # state resident in memory for the entire run.
                save_checkpoint(epoch, dir_name="checkpoint-best")

                if accelerator.is_local_main_process:
                    # The *_at_best values describe this checkpoint. The separate best_*
                    # extrema may have occurred at other epochs before this one.
                    best_model_info = {
                        "best_epoch": best_epoch,
                        "criterion": args.best_model_criterion,
                        "val_loss_at_best": val_loss,
                        "caption_score_at_best": avg_caption_score,
                        "text_clip_score_at_best": avg_clip_score,
                        "scene_clip_score_at_best": avg_scene_clip_score,
                        "best_val_loss": best_val_loss if best_val_loss != float('inf') else None,
                        "best_caption_score": best_caption_score if best_caption_score != float('-inf') else None,
                    }
                    with open(os.path.join(args.output_dir, "best_model_info.json"), "w") as f:
                        json.dump(best_model_info, f)

                print(f"New best model at epoch {epoch} ({args.best_model_criterion}); saved to checkpoint-best.")

            ema_selected_improved = False
            if ema_model is not None:
                ema_selected_improved = metric_improved(
                    args.best_model_criterion, ema_val_loss, ema_caption_score,
                    ema_best_val_loss, ema_best_caption_score)
                if metric_improved("val_loss", ema_val_loss, ema_caption_score,
                                   ema_best_val_loss, ema_best_caption_score):
                    ema_best_val_loss = ema_val_loss
                if metric_improved("caption_score", ema_val_loss, ema_caption_score,
                                   ema_best_val_loss, ema_best_caption_score):
                    ema_best_caption_score = ema_caption_score
                if ema_selected_improved:
                    ema_best_epoch = epoch
                    have_ema_best_checkpoint = True
                    epochs_since_improvement = 0
                    save_checkpoint(epoch, dir_name="checkpoint-ema-best", ema_only=True)
                    if accelerator.is_local_main_process:
                        with open(os.path.join(args.output_dir, "best_ema_model_info.json"), "w") as f:
                            json.dump({
                                "best_epoch": epoch, "criterion": args.best_model_criterion,
                                "val_loss_at_best": ema_val_loss, "caption_score_at_best": ema_caption_score,
                                "text_clip_score_at_best": ema_clip_score,
                                "scene_clip_score_at_best": ema_scene_clip_score,
                                "best_val_loss": ema_best_val_loss if ema_best_val_loss != float('inf') else None,
                                "best_caption_score": ema_best_caption_score if ema_best_caption_score != float('-inf') else None,
                            }, f)
                    print(f"New best EMA model at epoch {epoch} ({args.best_model_criterion}); saved to checkpoint-ema-best.")

            stopping_improved = ema_selected_improved if ema_model is not None else selected_improved
            stopping_have_best = have_ema_best_checkpoint if ema_model is not None else have_best_checkpoint
            stopping_best_epoch = ema_best_epoch if ema_model is not None else best_epoch
            if args.use_early_stopping and stopping_have_best and not stopping_improved:
                epochs_since_improvement = epoch - stopping_best_epoch
                print(f"No improvement in {args.best_model_criterion} for {epochs_since_improvement}/{patience} epochs.")
                if epochs_since_improvement >= patience:
                    early_stop = True
        
        # Log metrics including validation loss
        log_metrics(epoch, avg_train_loss, lr_scheduler.get_last_lr()[0], val_loss=val_loss,
                    ema_val_loss=ema_val_loss, step=global_step)

        if args.auto_augment:
            log_dataset_growth(
                epoch,
                len(train_dataset.data),
                len(bad_generated_scenes),
                step=global_step
            )

        # Print epoch summary (similar to train_mlm.py)
        if val_dataloader is not None and (epoch % args.validate_epochs == 0 or epoch == args.num_epochs - 1):
            val_result = f"{val_loss:.4f}" if val_loss is not None else "N/A"
            caption_result = f"{avg_caption_score:.4f}" if avg_caption_score is not None else "N/A"
            status_message = (
                f"Epoch {epoch+1} of {args.num_epochs}, "
                f"Loss: {avg_train_loss:.4f}, "
                f"Val Loss: {val_result}, "
                f"Caption Score: {caption_result}, "
                f"Best criterion: {args.best_model_criterion}"
            )
            if ema_model is not None:
                ema_loss_result = f"{ema_val_loss:.4f}" if ema_val_loss is not None else "N/A"
                ema_caption_result = f"{ema_caption_score:.4f}" if ema_caption_score is not None else "N/A"
                status_message += f", EMA Val Loss: {ema_loss_result}, EMA Caption Score: {ema_caption_result}"
            if args.use_early_stopping:
                status_message += f", No improvement in {args.best_model_criterion} for {epochs_since_improvement} of {patience} epochs."
        else:
            status_message = (
                f"Epoch {epoch+1} of {args.num_epochs}, "
                f"Loss: {avg_train_loss:.4f}"
            )
            if args.val_json:
                status_message += f", Best criterion: {args.best_model_criterion}"
            if args.use_early_stopping:
                status_message += f", No improvement in {args.best_model_criterion} for {epochs_since_improvement} of {patience} epochs."
        print(status_message)

        # Generate and save sample levels every N epochs
        if epoch % args.save_image_epochs == 0 or epoch == args.num_epochs - 1:
            # Switch to eval mode
            model.eval()
            sample_ema = ema_weights(ema_model, accelerator.unwrap_model(model)) if ema_model is not None else nullcontext()
            with sample_ema:
                # Create the appropriate pipeline for generation
                if args.text_conditional:
                    pipeline = TextConditionalDDPMPipeline(
                        unet=accelerator.unwrap_model(model),
                        scheduler=noise_scheduler,
                        text_encoder=text_encoder,
                        tokenizer=tokenizer_hf if args.pretrained_language_model else None,
                        supports_pretrained_split=args.split_pretrained_sentences,
                        block_embeddings=block_embeddings
                    ).to(accelerator.device)

                    # Use the raw negative captions instead of tokens
                    with torch.no_grad():
                        samples = pipeline(
                            batch_size=4,
                            generator=torch.Generator(device=accelerator.device).manual_seed(args.seed),
                            num_inference_steps=args.num_inference_timesteps,
                            output_type="tensor",
                            height=scene_height,
                            width=scene_width,
                            caption=sample_captions,
                            show_progress_bar=False,
                            negative_prompt=sample_negative_captions if args.negative_prompt_training else None
                        ).images
                else:
                    pipeline = UnconditionalDDPMPipeline(
                        unet=accelerator.unwrap_model(model),
                        scheduler=noise_scheduler,
                        block_embeddings=block_embeddings
                    )
                    if sprite_scaling_factors is not None:
                        pipeline.give_sprite_scaling_factors(sprite_scaling_factors)

                    # Generate samples at up to the first four scene shapes.
                    for i, (sh, sw) in enumerate(sample_shapes[:4]):
                        with torch.no_grad():
                            samples = pipeline(
                                batch_size=4 // min(len(sample_shapes), 4),
                                height=sh,
                                width=sw,
                                generator=torch.Generator(device=accelerator.device).manual_seed(args.seed),
                                num_inference_steps=args.num_inference_timesteps,
                                output_type="tensor",
                                show_progress_bar=False,
                            ).images
                        visualize_samples(samples, os.path.join(args.output_dir, f"samples_epoch_{epoch}"), start_index=i, game=args.game)

                if args.text_conditional:
                    visualize_samples(samples, os.path.join(args.output_dir, f"samples_epoch_{epoch}"), prompts=sample_captions, game=args.game)

        # Save model every N epochs
        if epoch % args.save_model_epochs == 0 or epoch == args.num_epochs - 1:
            save_checkpoint(epoch)
        last_completed_epoch = epoch

    try:
        # The root pipeline below is overwritten with the best model, so preserve the last
        # completed weights first. A numbered copy also lets resume pick the final epoch,
        # including after early stopping between the regular checkpoint intervals.
        if last_completed_epoch is not None:
            if last_completed_epoch % args.save_model_epochs != 0 and last_completed_epoch != args.num_epochs - 1:
                save_checkpoint(last_completed_epoch)
            save_checkpoint(last_completed_epoch, dir_name="checkpoint-last")
            print(f"Last model from epoch {last_completed_epoch} saved to checkpoint-last.")
        # Clean up plotting resources
        if accelerator.is_local_main_process and plotter:
            # Better thread cleanup
            gen_train_help.kill_plotter(plotter, plot_thread)

            gen_train_help.kill_plotter(caption_score_plotter, caption_score_plot_thread)
            gen_train_help.kill_plotter(text_clip_score_plotter, text_clip_score_plot_thread)
            gen_train_help.kill_plotter(scene_clip_score_plotter, scene_clip_score_plot_thread)

            # Final redraw of the per-width adherence plot so it reflects the last logged epoch.
            if args.plot_validation_caption_score:
                plot_scores_by_width(caption_score_log_file, caption_score_by_width_png)

            gen_train_help.kill_plotter(
                dataset_growth_plotter,
                dataset_growth_plot_thread
            )

        # Force CUDA cleanup
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        # Ensure all processes are synchronized
        accelerator.wait_for_everyone()

    finally:
        # Close progress bar and TensorBoard writer
        progress_bar.close()

        # Replace model with best ever encountered. This is now loaded back from the
        # "checkpoint-best" directory saved to disk during training (see save_checkpoint(...,
        # dir_name="checkpoint-best") in the validation block above) rather than from an
        # in-memory clone -- best_model_info.json was already written at that point too.
        if have_ema_best_checkpoint or (ema_model is None and have_best_checkpoint):
            best_ckpt_dir = os.path.join(args.output_dir, "checkpoint-ema-best" if ema_model is not None else "checkpoint-best")
            export_best_epoch = ema_best_epoch if ema_model is not None else best_epoch
            print(f"\nLoading best model from {best_ckpt_dir} (best epoch {export_best_epoch}, criterion: {args.best_model_criterion})")
            best_pipeline = get_pipeline(best_ckpt_dir)
            accelerator.unwrap_model(model).load_state_dict(best_pipeline.unet.state_dict())

        else:
            if ema_model is not None:
                ema_model.copy_to(accelerator.unwrap_model(model).parameters())
            if not args.val_json:
                print("\nNo validation dataset; the final model reflects the last epoch trained.")
            else:
                print("\nNo checkpoint-best was saved; the final model reflects the last epoch trained.")
        
        # Final model save
        if args.text_conditional:
            pipeline = TextConditionalDDPMPipeline(
                unet=accelerator.unwrap_model(model), 
                scheduler=noise_scheduler,
                text_encoder=text_encoder,
                tokenizer=tokenizer_hf if args.pretrained_language_model else None,
                supports_pretrained_split=args.split_pretrained_sentences, 
                block_embeddings=block_embeddings
            ).to(accelerator.device)
        else:
            pipeline = UnconditionalDDPMPipeline(
                unet=accelerator.unwrap_model(model), 
                scheduler=noise_scheduler,
                block_embeddings=block_embeddings
            )
            if sprite_scaling_factors is not None:
                pipeline.give_sprite_scaling_factors(sprite_scaling_factors)
            
        pipeline.save_pretrained(args.output_dir)
        if ema_model is not None and not have_ema_best_checkpoint and accelerator.is_main_process:
            with open(os.path.join(args.output_dir, "best_ema_model_info.json"), "w") as f:
                json.dump({"best_epoch": None, "criterion": args.best_model_criterion if args.val_json else None,
                           "reason": "No EMA checkpoint had a finite selection metric; exported the last EMA weights."}, f)
        # # Save the final optimizer and learing rate scheduler states??
        # optimizer_path = os.path.join(args.output_dir, "optimizer.pt")
        # torch.save(optimizer.state_dict(), optimizer_path)
        # lr_scheduler_path = os.path.join(args.output_dir, "lr_scheduler.pt")
        # torch.save(lr_scheduler.state_dict(), lr_scheduler_path)
        
# REVISION CANDIDATE: main() calls gen_train_help.load_config_from_json and
# gen_train_help.update_args_from_config, not these local copies below - these appear to be
# dead duplicates left over from a move to general_training_helper.py. Worth confirming
# nothing else imports these from this module, then deleting.
# Add function to load config from JSON
def load_config_from_json(config_path):
    """Load hyperparameters from a JSON config file."""
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
            print(f"Configuration loaded from {config_path}")
            
            # Print the loaded config for verification
            print("Loaded hyperparameters:")
            for key, value in config.items():
                print(f"  {key}: {value}")
                
            return config
    except (json.JSONDecodeError, FileNotFoundError) as e:
        print(f"Error loading config file: {e}")
        raise e

def update_args_from_config(args, config):
    """Update argparse namespace with values from config."""
    # Convert config dict to argparse namespace
    for key, value in config.items():
        if hasattr(args, key):
            setattr(args, key, value)
    return args

def prepare_conditioned_batch(args, tokenizer_hf, text_encoder, scenes, captions, timesteps, device, negative_captions=None):
    """
    Prepares the batch for training with text conditioning.

    Embedding shape expectations:
    - If args.split_pretrained_sentences: 
        combined_embeddings shape is [batch, num_phrases, embedding_dim]
    - If args.pretrained_language_model (no split): 
        combined_embeddings shape is [batch, 1, embedding_dim]
    - Else (token embedding): 
        combined_embeddings shape is [batch, num_tokens, embedding_dim]

    Returns:
        combined_embeddings: torch.Tensor
        scenes_for_train: torch.Tensor
        timesteps_for_train: torch.Tensor
    """
    #Prepares the batch for training with text conditioning.
    with torch.no_grad():         
        if args.split_pretrained_sentences:
            # Each caption is split into phrases; embedding shape: [batch, num_phrases, embedding_dim]
            combined_embeddings = st_helper.get_embeddings_split(batch_size=len(captions),
                                                       tokenizer=tokenizer_hf,
                                                       model=text_encoder,
                                                       captions=captions,
                                                       neg_captions=negative_captions,
                                                       device=device)
        elif args.pretrained_language_model:
            # Each caption is embedded as a single vector; shape: [batch, 1, embedding_dim]
            combined_embeddings = st_helper.get_embeddings(batch_size=len(captions),
                                                       tokenizer=tokenizer_hf,
                                                       model=text_encoder,
                                                       captions=captions,
                                                       neg_captions=negative_captions,
                                                       device=device)
            
        else:
            # Token-level embedding; shape: [batch, num_tokens, embedding_dim]
            combined_embeddings = text_model.get_embeddings(batch_size=len(captions),
                                                       tokenizer=text_encoder.tokenizer,
                                                       text_encoder=text_encoder,
                                                       captions=captions,
                                                       neg_captions=negative_captions,
                                                       device=device)

        repeat_factor = 3 if args.negative_prompt_training else 2
        if args.split_pretrained_sentences:
            # [batch, num_phrases, embedding_dim]
            assert combined_embeddings.ndim == 3, "Expected [batch, num_phrases, embedding_dim] for split_pretrained_sentences"
            assert combined_embeddings.shape[0] == len(captions)*repeat_factor, f"Batch size mismatch in split_pretrained_sentences: shape {combined_embeddings.shape} and captions {len(captions)}"
        elif args.pretrained_language_model:
            # [batch, 1, embedding_dim]
            assert combined_embeddings.ndim == 3, "Expected [batch, 1, embedding_dim] for pretrained_language_model"
            assert combined_embeddings.shape[0] == len(captions)*repeat_factor, f"Batch size mismatch in pretrained_language_model: shape {combined_embeddings.shape} and captions {len(captions)}"
            assert combined_embeddings.shape[1] == 1, f"Expected singleton phrase dimension for pretrained_language_model: shape {combined_embeddings.shape}"
        else:
            # [batch, num_tokens, embedding_dim]
            assert combined_embeddings.ndim == 3, "Expected [batch, num_tokens, embedding_dim] for token embedding"
            assert combined_embeddings.shape[0] == len(captions)*repeat_factor, f"Batch size mismatch in token embedding: shape {combined_embeddings.shape} and captions {len(captions)}"

        if args.negative_prompt_training:
            scenes_for_train = torch.cat([scenes] * 3)  # Repeat scenes three times
            timesteps_for_train = torch.cat([timesteps] * 3)  # Repeat timesteps three times
        else:
            # Original classifier-free guidance with just uncond and cond
            scenes_for_train = torch.cat([scenes] * 2)  # Repeat scenes twice
            timesteps_for_train = torch.cat([timesteps] * 2)  # Repeat timesteps twice

        return combined_embeddings, scenes_for_train, timesteps_for_train

def process_diffusion_batch(
    args, model, batch, noise_scheduler, loss_fn, tokenizer_hf, text_encoder, accelerator, generator=None
):
    """
    Handles a single batch for training or validation.

    generator: optional torch.Generator used to draw the timesteps and noise below. Training
        calls leave this as None, so they keep drawing from the global (continuously-advancing)
        RNG stream as before -- that randomness is desirable during training. Validation calls
        pass a generator that's reseeded to the same value every epoch, so the same batch is
        always scored against the same noise/timesteps; this removes RNG sampling as a source
        of epoch-to-epoch val_loss noise, so val_loss differences actually reflect the model.
    """ 
    if args.negative_prompt_training:
        scenes, captions, negative_captions = batch
    else:
        scenes, captions = batch
        negative_captions = None

    scenes = scenes.to(accelerator.device)

    timesteps = torch.randint(
        0, noise_scheduler.config.num_train_timesteps, (scenes.shape[0],), device=accelerator.device,
        generator=generator
    ).long()
    

    if args.text_conditional: #Here's the big difference between the two training modes
        #If we're using text conditioning, we need to prepare the embeddings
        combined_embeddings, scenes_for_train, timesteps_for_train = prepare_conditioned_batch(
            args, tokenizer_hf, text_encoder, scenes, captions, timesteps, accelerator.device, negative_captions=negative_captions
        )
    else: #Otherwise they can be set as is
        combined_embeddings, scenes_for_train, timesteps_for_train = None, scenes, timesteps

    # torch.randn_like() has no generator= parameter, so build the noise tensor with torch.randn()
    # against the same shape/dtype/device instead in order to support a deterministic generator.
    noise = torch.randn(
        scenes_for_train.shape, dtype=scenes_for_train.dtype, device=scenes_for_train.device,
        generator=generator
    )
    noisy_scenes = noise_scheduler.add_noise(scenes_for_train, noise, timesteps_for_train)
    
    if args.text_conditional:
        noise_pred = model(noisy_scenes, timesteps_for_train, encoder_hidden_states=combined_embeddings).sample
    else: # unconditional model does not allow encoder_hidden_states parameter
        noise_pred = model(noisy_scenes, timesteps_for_train).sample

    target_noise = noise
    batch_loss = loss_fn(
        noise_pred, target_noise, scenes_for_train, noisy_scenes,
        timesteps=timesteps_for_train, scheduler=noise_scheduler
    )
    return batch_loss

if __name__ == "__main__":
     main()