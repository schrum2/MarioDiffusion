import argparse
import os
import torch
from torch.utils.data import DataLoader
import random
import numpy as np
from datetime import datetime
from level_dataset import LevelDataset, visualize_samples
from util.caption_sources import (
    LEGACY_CAPTION_KEY, RULE_BASED_CAPTION_KEY, caption_source_filename,
    has_rule_based_prompt, rule_based_caption, rule_based_caption_key,
)
import json
from models.fdm_pipeline import FDMPipeline
from level_dataset import visualize_samples, convert_to_level_format, samples_to_scenes
from create_ascii_captions import assign_caption, save_level_data
from MM_create_ascii_captions import assign_caption as mm_assign_caption
from captions.MM_caption_match import compare_captions as mm_compare_captions
from LR_create_ascii_captions import assign_caption as lr_assign_caption
from LR_create_ascii_captions import save_level_data as lr_save_level_data
from captions.util import extract_tileset 
from captions.caption_match import compare_captions
from captions.MM2_caption_match import caption_tools as mm2_caption_tools
from captions.MMLV_caption_match import caption_tools as mmlv_caption_tools
from captions.MMLV_caption_match import check_dataset as mmlv_check_dataset, describe_report as mmlv_describe_report
from captions.LR_caption_match import compare_captions as lr_compare_captions
from tqdm.auto import tqdm
import util.common_settings as common_settings
from util.metrics import edit_distance_tensor, jensen_shannon_divergence, tile_distribution
from util.plotter import Plotter, plot_scores_by_width
from util.size_utils import dataset_width_range, unet_width_factor, sample_random_width
from models.pipeline_loader import get_pipeline
from models.general_training_helper import BucketBatchSampler


def load_clip_model(model_name, device):
    """Load a pretrained CLIP model/processor from Hugging Face for computing CLIPScore-style
    text-image alignment. Imported lazily so `transformers` is only required when
    --use_clip_score is actually passed."""
    from transformers import CLIPModel, CLIPProcessor
    clip_model = CLIPModel.from_pretrained(model_name).to(device)
    clip_model.eval()
    clip_processor = CLIPProcessor.from_pretrained(model_name)
    return clip_model, clip_processor


def compute_clip_score(image, text, clip_model, clip_processor, device):
    """Cosine similarity between the CLIP image embedding of a rendered scene and the CLIP
    text embedding of the caption used to generate it. Returns a plain Python float
    (roughly in [-1, 1], typically small and positive for related image/text pairs)."""
    image_embeds = compute_clip_image_embedding(image, clip_model, clip_processor, device)
    text_embeds = compute_clip_text_embedding(text, clip_model, clip_processor, device)
    similarity = (image_embeds * text_embeds).sum(dim=-1)
    return similarity.item()


def compute_clip_image_embedding(image, clip_model, clip_processor, device):
    """Return the normalized CLIP image embedding for a single PIL image."""
    inputs = clip_processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        image_embeds = clip_model.get_image_features(**inputs)
    image_embeds = image_embeds / image_embeds.norm(p=2, dim=-1, keepdim=True)
    return image_embeds


def compute_clip_text_embedding(text, clip_model, clip_processor, device):
    """Return the normalized CLIP text embedding for a single caption string."""
    inputs = clip_processor(text=[text], return_tensors="pt", padding=True, truncation=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        text_embeds = clip_model.get_text_features(**inputs)
    text_embeds = text_embeds / text_embeds.norm(p=2, dim=-1, keepdim=True)
    return text_embeds


def compute_clip_image_similarity(image_a, image_b, clip_model, clip_processor, device):
    """Cosine similarity between two CLIP image embeddings."""
    image_a_embeds = compute_clip_image_embedding(image_a, clip_model, clip_processor, device)
    image_b_embeds = compute_clip_image_embedding(image_b, clip_model, clip_processor, device)
    similarity = (image_a_embeds * image_b_embeds).sum(dim=-1)
    return similarity.item()


def render_scene_image(sample, game):
    """Render a single generated sample (channels, height, width) to a PIL image via the
    existing tile-based visualizer, for use with CLIP scoring. Mirrors the same
    visualize_samples call pattern used elsewhere in this file for saving per-sample PNGs,
    just without writing anything to disk (output_dir=None returns the PIL image directly)."""
    return visualize_samples(sample.unsqueeze(0), output_dir=None, game=game)


def render_scene_image_from_scene(scene, game):
    """Render a source-level scene grid (list of rows or a numpy array) to a PIL image."""
    if scene is None:
        return None
    scene_array = np.asarray(scene, dtype=np.int64)
    if scene_array.ndim != 2:
        raise ValueError(f"Expected a 2D scene grid, got shape {scene_array.shape}")
    if scene_array.size == 0:
        return None

    num_tiles = int(scene_array.max()) + 1 if scene_array.size else 1
    scene_tensor = torch.zeros((num_tiles, scene_array.shape[0], scene_array.shape[1]), dtype=torch.float32)
    for row_idx, row in enumerate(scene_array):
        for col_idx, tile_id in enumerate(row):
            tile_id = int(tile_id)
            if tile_id < 0 or tile_id >= num_tiles:
                raise ValueError(f"Tile ID {tile_id} is out of range for a {num_tiles}-tile scene")
            scene_tensor[tile_id, row_idx, col_idx] = 1.0
    return visualize_samples(scene_tensor.unsqueeze(0), output_dir=None, game=game)


def compute_hamming_distance(source_scene, generated_scene):
    """Edit (Hamming) distance between a source-dataset scene and a model-generated scene,
    both given as 2D grids (list of rows) of tile IDs. Returns None if either scene is
    missing or their shapes don't match (in which case a per-tile comparison isn't
    meaningful), otherwise the number of differing tiles as an int."""
    if source_scene is None or generated_scene is None:
        return None
    source_tensor = torch.as_tensor(np.asarray(source_scene, dtype=np.int64))
    generated_tensor = torch.as_tensor(np.asarray(generated_scene, dtype=np.int64))
    if source_tensor.shape != generated_tensor.shape:
        return None
    return edit_distance_tensor(source_tensor, generated_tensor)


def compute_jensen_shannon(source_scene, generated_scene):
    """Jensen-Shannon divergence between the tile-type distributions of a source-dataset scene
    and a model-generated scene, both given as 2D grids (list of rows) of tile IDs. Unlike
    compute_hamming_distance, this doesn't require the two scenes to share a shape - only a
    shared tile vocabulary, which is inferred as the highest tile ID seen across either scene
    so both distributions come out the same length. Returns None if either scene is missing or
    empty, otherwise a float in [0, 1] (0 meaning identical tile distributions)."""
    if source_scene is None or generated_scene is None:
        return None
    source_array = np.asarray(source_scene, dtype=np.int64)
    generated_array = np.asarray(generated_scene, dtype=np.int64)
    if source_array.size == 0 or generated_array.size == 0:
        return None
    num_tiles = int(max(source_array.max(), generated_array.max())) + 1
    source_dist = tile_distribution(source_array, num_tiles=num_tiles)
    generated_dist = tile_distribution(generated_array, num_tiles=num_tiles)
    return jensen_shannon_divergence(source_dist, generated_dist)


def summarize_scene_caption_variation(entries, clip_image_embeddings=None, clip_text_embeddings=None, clip_model=None, clip_processor=None, device=None, all_levels_indices=None):
    """Aggregate all generated output scenes from the same source scene into paired variation
    metrics. Each input `entry` is one item from an `all_levels.json` export and is assumed to
    carry source grouping metadata (at least `source_group_id`; also `source_index`/`source_name`
    when available). The summary includes hamming distance, CLIP image similarity, and CLIP text
    similarity across distinct scene variants generated from the same source scene."""
    groups = {}
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        source_group_id = entry.get("source_group_id")
        if source_group_id is None:
            source_index = entry.get("source_index")
            source_name = entry.get("source_name") or entry.get("source_id")
            if source_index is not None:
                source_group_id = f"{source_index}:{source_name or 'unknown'}"
            else:
                source_group_id = f"entry_{idx}"

        group = groups.setdefault(
            source_group_id,
            {
                "source_group_id": source_group_id,
                "source_index": entry.get("source_index"),
                "source_name": entry.get("source_name") or entry.get("source_id"),
                "generated_entries": [],
            },
        )
        group["generated_entries"].append({
            "all_levels_index": idx if all_levels_indices is None else all_levels_indices.get(idx),
            "_embedding_index": idx,
            "prompt": entry.get("prompt"),
            RULE_BASED_CAPTION_KEY: rule_based_caption(entry) or None,
            "caption_key": entry.get("caption_key", entry.get("caption_source_key")),
            "caption_source_key": entry.get("caption_source_key"),
            "caption_index": entry.get("caption_index"),
            "scene": entry.get("scene"),
        })

    def get_embedding_for_index(index, embeddings):
        if embeddings is None:
            return None
        if isinstance(embeddings, dict):
            return embeddings.get(index)
        if isinstance(embeddings, (list, tuple)) and index < len(embeddings):
            return embeddings[index]
        return None

    if clip_text_embeddings is None and clip_model is not None and clip_processor is not None and device is not None:
        clip_text_embeddings = {}
        for entry_idx, entry in enumerate(entries):
            if not isinstance(entry, dict):
                continue
            text = entry.get("prompt") or rule_based_caption(entry)
            if text:
                clip_text_embeddings[entry_idx] = compute_clip_text_embedding(text, clip_model, clip_processor, device).detach().cpu()

    summary_entries = []
    for source_group_id, group in groups.items():
        variants = group["generated_entries"]
        if len(variants) < 2:
            summary_entries.append({
                "source_group_id": source_group_id,
                "source_index": group.get("source_index"),
                "source_name": group.get("source_name"),
                "caption_count": len(variants),
                "pair_count": 0,
                "average_pairwise_hamming_distance": None,
                "average_pairwise_clip_image_similarity": None,
                "average_pairwise_clip_text_similarity": None,
                "generated_scene_refs": [
                    {
                        "all_levels_index": variant["all_levels_index"],
                        "caption_key": variant.get("caption_key"),
                        "caption_source_key": variant.get("caption_source_key"),
                        "caption_index": variant.get("caption_index"),
                        RULE_BASED_CAPTION_KEY: variant.get(RULE_BASED_CAPTION_KEY),
                        "prompt": variant.get("prompt"),
                        "scene": variant.get("scene"),
                    }
                    for variant in variants
                ],
            })
            continue

        pair_count = 0
        hamming_values = []
        clip_image_values = []
        clip_text_values = []
        for left_idx in range(len(variants)):
            for j in range(left_idx + 1, len(variants)):
                left = variants[left_idx]
                right = variants[j]
                left_scene = left.get("scene")
                right_scene = right.get("scene")
                if left_scene is None or right_scene is None:
                    continue
                pair_count += 1
                hamming_value = compute_hamming_distance(left_scene, right_scene)
                if hamming_value is not None:
                    hamming_values.append(float(hamming_value))

                left_embed = get_embedding_for_index(left["_embedding_index"], clip_image_embeddings)
                right_embed = get_embedding_for_index(right["_embedding_index"], clip_image_embeddings)
                if left_embed is not None and right_embed is not None:
                    left_array = np.asarray(left_embed, dtype=np.float32).reshape(-1)
                    right_array = np.asarray(right_embed, dtype=np.float32).reshape(-1)
                    clip_image_values.append(float(np.dot(left_array, right_array)))

                left_text = left.get("prompt") or left.get(RULE_BASED_CAPTION_KEY)
                right_text = right.get("prompt") or right.get(RULE_BASED_CAPTION_KEY)
                if left_text and right_text:
                    left_text_embed = get_embedding_for_index(left["_embedding_index"], clip_text_embeddings)
                    right_text_embed = get_embedding_for_index(right["_embedding_index"], clip_text_embeddings)
                    if left_text_embed is not None and right_text_embed is not None:
                        left_text_array = np.asarray(left_text_embed, dtype=np.float32).reshape(-1)
                        right_text_array = np.asarray(right_text_embed, dtype=np.float32).reshape(-1)
                        clip_text_values.append(float(np.dot(left_text_array, right_text_array)))

        summary_entries.append({
            "source_group_id": source_group_id,
            "source_index": group.get("source_index"),
            "source_name": group.get("source_name"),
            "caption_count": len(variants),
            "pair_count": pair_count,
            "average_pairwise_hamming_distance": (sum(hamming_values) / len(hamming_values)) if hamming_values else None,
            "average_pairwise_clip_image_similarity": (sum(clip_image_values) / len(clip_image_values)) if clip_image_values else None,
            "average_pairwise_clip_text_similarity": (sum(clip_text_values) / len(clip_text_values)) if clip_text_values else None,
            "generated_scene_refs": [
                {
                    "all_levels_index": variant["all_levels_index"],
                    "caption_key": variant.get("caption_key"),
                    "caption_source_key": variant.get("caption_source_key"),
                    "caption_index": variant.get("caption_index"),
                    RULE_BASED_CAPTION_KEY: variant.get(RULE_BASED_CAPTION_KEY),
                    "prompt": variant.get("prompt"),
                    "scene": variant.get("scene"),
                }
                for variant in variants
            ],
            "pairwise_hamming_distances": hamming_values,
            "pairwise_clip_image_similarities": clip_image_values,
            "pairwise_clip_text_similarities": clip_text_values,
        })

    return {
        "summary_version": 1,
        "generated_from_all_levels": all_levels_indices is None,
        "entries": summary_entries,
    }


def score_dataset_captions(args, device, clip_model, clip_processor, game):
    """Compute text-based CLIP scores for the captions already stored in a dataset JSON,
    without generating anything from a model. For each entry that has a "scene", the scene
    is rendered to an image once and compared against every requested caption via CLIP
    cosine similarity.

    Which caption field(s) are scored is controlled by --caption_source_keys: if given, each
    of those keys is scored independently; otherwise the rule-based caption is used.

    For a key whose value is a list of captions (e.g. multiple LLM-generated captions under
    one key), this adds two fields per entry:
      - clip_scores_<key>: list of per-caption CLIP scores, in the same order as the captions
      - avg_clip_<key>: average of that entry's clip_scores_<key>
    For the plain "caption" field (a single string, the common case), it instead adds a single
    "clip_score" field, consistent with the "clip_score" naming already used elsewhere in this
    file for a single caption/scene pairing.

    Returns (data, overall_avg_score, scored_entry_count), where `data` is the same list of
    dataset entries (dicts) mutated in place with the new score field(s), suitable for dumping
    straight back out to JSON.
    """
    with open(args.json, "r", encoding="utf-8") as f:
        data = json.load(f)

    all_scores = []
    scored_entries = 0
    for entry in tqdm(data, desc="Scoring dataset captions with CLIP"):
        if not isinstance(entry, dict):
            continue

        scene = entry.get("scene")
        if scene is None:
            continue

        if args.caption_source_keys:
            sources = []
            for requested_key in args.caption_source_keys:
                key, value = requested_key, entry.get(requested_key)
                if requested_key == RULE_BASED_CAPTION_KEY and not value:
                    value = rule_based_caption(entry)
                    key = rule_based_caption_key(entry)
                if value:
                    sources.append((key, value))
        else:
            caption = rule_based_caption(entry)
            sources = [(None, caption)] if caption else []
        if not sources:
            continue

        scene_image = render_scene_image_from_scene(scene, game)
        if scene_image is None:
            continue
        image_embed = compute_clip_image_embedding(scene_image, clip_model, clip_processor, device)

        entry_scored = False
        for key, value in sources:
            is_list = isinstance(value, list)
            captions = value if is_list else [value]

            scores = []
            for caption in captions:
                if not caption:
                    scores.append(None)
                    continue
                text_embed = compute_clip_text_embedding(caption, clip_model, clip_processor, device)
                score = (image_embed * text_embed).sum(dim=-1).item()
                scores.append(score)
                all_scores.append(score)

            valid_scores = [s for s in scores if s is not None]
            avg_score = (sum(valid_scores) / len(valid_scores)) if valid_scores else None

            if (key is None or key in (RULE_BASED_CAPTION_KEY, LEGACY_CAPTION_KEY)) and not is_list:
                # Single-caption case: match the "clip_score" naming already used elsewhere
                # in this file for one caption/scene pairing, rather than a list + average.
                entry["clip_score"] = scores[0] if scores else None
            else:
                entry[f"clip_scores_{key}"] = scores
                entry[f"avg_clip_{key}"] = avg_score

            entry_scored = True

        if entry_scored:
            scored_entries += 1

    overall_avg = (sum(all_scores) / len(all_scores)) if all_scores else None
    return data, overall_avg, scored_entries


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate rule-based caption adherence and optionally generate from other prompt sources")
    
    # Dataset args
    parser.add_argument("--model_path", type=str, default=None, help="Path to the trained diffusion model. Required unless --evaluate_dataset is set, since that mode scores captions already in --json and never generates from a model.")
    parser.add_argument("--json", type=str, default="SMB1_LevelsAndCaptions.json", help="Path to dataset json file")
    parser.add_argument("--game", type=str, default=None, choices=["Mario", "LR", "MM-Simple", "MM-Full", "MMLV", "MM2"], help="Game to evaluate: selects the tileset, scene shape, tile count, and the tiles used for rendering. This is the main way to pick a game, and how Mega Man should be resolved. When omitted, the game is derived from --num_tiles (+ --mm) for backward compatibility.")
    parser.add_argument("--num_tiles", type=int, default=common_settings.MARIO_TILE_COUNT, help="Number of tile types")
    # Note: "--mm"/MM-Simple/MM-Full are Mega Man; the "MM2" game is Mario Maker 2.
    parser.add_argument("--mm", action="store_true", help="Backward-compatible shorthand for Mega Man when --game is not given: routes the 13-tile case to MM-Simple instead of Mario (they share a tile count). Prefer --game MM-Simple / --game MM-Full.")
    parser.add_argument("--batch_size", type=int, default=32, help="Training batch size")
        
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--all_captions", action="store_true", help="Save every requested caption variant in each source-specific all_levels_<key>.json file.")
    parser.add_argument("--caption_source_keys", nargs="+", type=str, default=None, help="Generate variants for captions under the listed source keys. Each all_levels_<key>.json contains one random caption from that key per source scene (or all with --all_captions); the variation summary contains every variant. Also selects fields for --evaluate_dataset.")
    parser.add_argument("--evaluate_dataset", action="store_true", help="Score the dataset itself instead of generating from a model: render each entry's 'scene' and compute the text-based CLIP score against its rule-based caption or --caption_source_keys. Use --save_as_json to write the scored dataset back out.")
    parser.add_argument("--inference_steps", type=int, default=common_settings.NUM_INFERENCE_STEPS, help="Number of denoising steps") # Large reduction from the 500 used during training
    parser.add_argument("--guidance_scale", type=float, default=common_settings.GUIDANCE_SCALE, help="Guidance scale for classifier-free guidance")
    parser.add_argument("--save_as_json", action="store_true", help="Save generated levels as JSON")
    parser.add_argument("--no_caption_score", action="store_true", help="Skip rule-based caption-adherence scoring and just generate a sample for each prompt. LLM prompts are always excluded from rule-based scores.")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted checkpoint comparison run")

    # CLIP-based alignment scoring (off by default). Complements the deterministic
    # caption-adherence score above and, unlike it, works for free-form LLM captions since it
    # doesn't rely on parsing the caption back into structured claims.
    parser.add_argument("--no_clip_score", action="store_false", dest="use_clip_score", help="Disable CLIP scoring (enabled by default).")
    parser.add_argument("--clip_model_name", type=str, default="openai/clip-vit-base-patch32", help="Hugging Face CLIP model to use when --use_clip_score is set.")

    # Used to generate captions when generating images
    parser.add_argument("--tileset", default=common_settings.MARIO_TILESET, help="Descriptions of individual tile types")
    #parser.add_argument("--describe_locations", action="store_true", default=False, help="Include location descriptions in the captions")
    parser.add_argument("--describe_absence", action="store_true", default=False, help="Indicate when there are no occurrences of an item or structure")
    parser.add_argument("--width", type=int, default=common_settings.MARIO_WIDTH, help="Width of the generated levels")
    parser.add_argument("--height", type=int, default=common_settings.MARIO_HEIGHT, help="Height of the generated levels")

    # Randomized output width (mainly for caption-only sets like RandomTest, where there is
    # no source scene to match). One width is drawn per batch so the batch stays uniform.
    parser.add_argument("--random_width", action="store_true", help="Draw a random width per batch within the training width range instead of using a fixed width")
    parser.add_argument("--min_width", type=int, default=None, help="Min width for --random_width (default: smallest scene width in the resolved range source)")
    parser.add_argument("--max_width", type=int, default=None, help="Max width for --random_width (default: largest scene width in the resolved range source)")
    parser.add_argument("--width_range_json", type=str, default=None, help="Scene-bearing dataset used to derive the --random_width range (typically the training LevelsAndCaptions json)")

    # For scene-bearing datasets (recreating known scenes): generate each caption at its source
    # scene's width. This is applied automatically when the dataset has more than one scene width;
    # the flag forces it on for a single-width dataset too. Batches are bucketed to one width.
    parser.add_argument("--match_scene_width", action="store_true", help="Force generating each caption at its source scene's width even for single-width datasets (auto-enabled for multi-width datasets). Requires scenes; mutually exclusive with --random_width")

    # Output args
    parser.add_argument("--output_dir", type=str, default="text_to_level_results", help="Output directory if not comparing checkpoints (subdir of model directory)")
    parser.add_argument("--save_image_samples", action="store_true", help="Save generated levels in png files")

    parser.add_argument("--compare_checkpoints", action="store_true", default=False, help="Run comparison across all model checkpoints")

    return parser.parse_args()

class PromptListDataset(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items
        self.mode = "text"
        self.negative_captions = False
        self.data = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]["prompt"]


def resolve_game(args):
    """
    Map the CLI args to (game, num_tiles, tileset, height, width, path_to_json).
    """
    config = common_settings.get_game_config(args.game)
    
    num_tiles = config["tile_count"] 
    tileset = config["tileset"]
    height = config["height"]
    width = config["width"]
    
    return num_tiles, tileset, height, width

def resolve_eval_width_range(args):
    """Resolve (min_width, max_width) for --random_width, or None when it is disabled.

    The width range is sourced, in priority order, from:
      1. Explicit --min_width / --max_width (either one can also just override a
         single derived endpoint).
      2. --width_range_json (a scene-bearing dataset).
      3. <model_path>/training_widths.json, written by train_diffusion so the
         BucketBatchSampler's width range follows the model.
      4. The eval --json itself, if it happens to contain scenes.
    """
    if not args.random_width:
        return None

    lo, hi = args.min_width, args.max_width
    if lo is not None and hi is not None:
        return lo, hi

    derived = None
    if args.width_range_json:
        derived = dataset_width_range(args.width_range_json)
    if derived is None:
        widths_file = os.path.join(args.model_path, "training_widths.json")
        if os.path.exists(widths_file):
            with open(widths_file) as f:
                info = json.load(f)
            derived = (info["min"], info["max"])
    if derived is None and os.path.exists(args.json):
        derived = dataset_width_range(args.json)
    if derived is None:
        raise ValueError(
            "--random_width could not determine a width range. Provide --min_width and "
            "--max_width, or --width_range_json pointing to a scene-bearing dataset."
        )

    lo = lo if lo is not None else derived[0]
    hi = hi if hi is not None else derived[1]
    return lo, hi

def main():
    args = parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"     # Save within the model path directory
    game = args.game
    num_tiles, tileset, height, width = resolve_game(args)

    # --evaluate_dataset scores the captions already present in --json against their own
    # "scene" entries; it never loads or generates from a model, so it's handled entirely
    # separately from (and before) the model-loading / output-dir setup below.
    if args.evaluate_dataset:
        if not args.use_clip_score:
            print("Error: --evaluate_dataset requires CLIP scoring; remove --no_clip_score.")
            exit(1)
        clip_model, clip_processor = load_clip_model(args.clip_model_name, device)
        scored_data, overall_avg_score, scored_entries = score_dataset_captions(args, device, clip_model, clip_processor, game)
        print(f"Scored CLIP alignment for {scored_entries} dataset entries.")
        if overall_avg_score is not None:
            print(f"Overall average CLIP score: {overall_avg_score:.4f}")
        if args.save_as_json:
            os.makedirs(args.output_dir, exist_ok=True)
            out_path = os.path.join(args.output_dir, "dataset_clip_scores.json")
            with open(out_path, "w") as f:
                json.dump(scored_data, f, indent=4)
            print(f"Saved {len(scored_data)} scored entries to {out_path}")
        return

    if not args.model_path:
        print("Error: --model_path is required unless --evaluate_dataset is set.")
        exit(1)

    if not args.compare_checkpoints:
        args.output_dir = os.path.join(args.model_path, args.output_dir)
        # Check if output directory already exists
        if os.path.exists(args.output_dir):
            print(f"Error: Output directory '{args.output_dir}' already exists. Please remove it or specify a different output directory.")
            exit(1)
        # Create output directory
        os.makedirs(args.output_dir)

    _, id_to_char, char_to_id, tile_descriptors = extract_tileset(tileset)
        
    # Set seeds for reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # In --compare_checkpoints mode each checkpoint's pipeline is loaded inside
    # track_caption_adherence, so we must not load one from the top-level model dir here:
    # a model whose weights live only in checkpoint subdirs (no top-level "unet") would
    # otherwise crash get_pipeline before the comparison even starts.
    pipe = None
    if not args.compare_checkpoints:
        pipe = get_pipeline(args.model_path).to(device)
        assert(pipe.tokenizer is not None)

    # Load the CLIP model once and reuse it across every generation pathway below.
    clip_model, clip_processor = (None, None)
    if args.use_clip_score:
        clip_model, clip_processor = load_clip_model(args.clip_model_name, device)

    if args.match_scene_width and args.random_width:
        print("Error: --match_scene_width and --random_width are mutually exclusive.")
        exit(1)

    # Mario Maker levels get their own captioner and comparison (the SMB code
    # would call every MM2 pipe broken -- the tileset has no <>[] chars).
    mm2 = "mm2" in os.path.basename(tileset).lower()

    # At least some captions will be from an LLM, and caption adherence can't be computed for those.
    if args.all_captions and args.compare_checkpoints:
        print("Error: --all_captions cannot be combined with --compare_checkpoints.")
        exit(1)

    # TODO: this MM2-specific path could be generalized by carrying metadata in LevelDataset.
    if mm2 and not args.compare_checkpoints:
        # Generate straight from the dataset entries (not a LevelDataset) so each
        # output can be tagged with the source scene its caption came from.
        with open(args.json, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        items = expand_mm2_caption_items(raw_data, args.all_captions, args.caption_source_keys)
        if not items:
            print(f"Error: no captions found in {args.json}")
            exit(1)
        print(f"Generating {len(items)} scenes from {len(raw_data)} dataset entries...")
        avg_score, avg_clip_score, avg_scene_clip_score, results, clip_image_embeddings, clip_text_embeddings = mm2_caption_adherence(
            args, device, pipe, items, tileset,
            compute_clip=args.use_clip_score, clip_model=clip_model, clip_processor=clip_processor
        )
        if avg_score is not None:
            print(f"Average caption adherence score: {avg_score:.4f}")
        if avg_clip_score is not None:
            print(f"Average CLIP score: {avg_clip_score:.4f}")
        if avg_scene_clip_score is not None:
            print(f"Average scene CLIP score: {avg_scene_clip_score:.4f}")
        if args.save_as_json:
            output_files = selected_output_files(results, args.caption_source_keys, args.all_captions)
            for filename, selected, _ in output_files:
                out_path = os.path.join(args.output_dir, filename)
                with open(out_path, "w") as f:
                    json.dump(selected, f, indent=4)
                print(f"Saved {len(selected)} captioned scenes to {out_path}")

            if results:
                summary = summarize_scene_caption_variation(
                    results,
                    clip_image_embeddings=clip_image_embeddings if clip_image_embeddings is not None else None,
                    clip_text_embeddings=clip_text_embeddings if clip_text_embeddings is not None else None,
                    clip_model=clip_model,
                    clip_processor=clip_processor,
                    device=device,
                )
                summary_path = os.path.join(args.output_dir, "all_levels_scene_variation.json")
                with open(summary_path, "w") as f:
                    json.dump(summary, f, indent=4)
                print(f"Saved caption-variation summary to {summary_path}")
        return

    # Load once. LevelDataset.data holds the raw entries (scenes included) regardless of mode,
    # so we can inspect the set of scene widths here to decide how to generate.
    if args.caption_source_keys:
        with open(args.json, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        prompt_items = expand_caption_items(raw_data, args.caption_source_keys)
        if not prompt_items:
            print(f"Error: no captions found under the requested caption_source_keys in {args.json}")
            exit(1)
        scene_widths = {
            len(item["scene"][0])
            for item in prompt_items
            if item.get("scene") is not None
        }
        if args.match_scene_width and any(item["scene"] is None for item in prompt_items):
            raise ValueError("--match_scene_width requires a scene for every selected caption")
        if len(scene_widths) > 1 and not args.random_width:
            if any(item["scene"] is None for item in prompt_items):
                raise ValueError("Mixed-width caption evaluation requires a scene for every selected caption")
            args.match_scene_width = True
        if args.match_scene_width:
            prompt_items.sort(key=lambda item: len(item["scene"][0]))
        prompt_dataset = PromptListDataset(prompt_items)
        if args.match_scene_width:
            batches = []
            start = 0
            while start < len(prompt_items):
                width_at_start = len(prompt_items[start]["scene"][0])
                end = start + 1
                while (end < len(prompt_items) and end - start < args.batch_size
                       and len(prompt_items[end]["scene"][0]) == width_at_start):
                    end += 1
                batches.append(list(range(start, end)))
                start = end
            dataloader = DataLoader(prompt_dataset, batch_sampler=batches, num_workers=4)
        else:
            dataloader = DataLoader(prompt_dataset, batch_size=args.batch_size, shuffle=False,
                                    num_workers=4, drop_last=False)
        prompt_metadata = [item["metadata"] for item in prompt_items]
    else:
        dataset = LevelDataset(
            json_path=args.json,
            tokenizer=None,
            shuffle=False,
            mode="text",
            augment=False,
            # num_tiles comes from resolve_game so it always matches the selected game's tileset.
            num_tiles=num_tiles,
        )
        prompt_metadata = None
        scene_widths = {len(item["scene"][0]) for item in dataset.data if isinstance(item, dict) and item.get("scene") is not None}

        if args.match_scene_width and not scene_widths:
            print(f"Error: --match_scene_width requires a scene-bearing dataset, but '{args.json}' has caption-only entries.")
            exit(1)

        # Datasets with more than one scene shape default to recreating each caption at its source
        # scene's width. Homogeneous datasets (one width) and caption-only sets are left on the old
        # fixed-width path. --match_scene_width forces it on; --random_width opts out.
        if len(scene_widths) > 1 and not args.random_width and not args.match_scene_width:
            print(f"Detected {len(scene_widths)} scene widths {sorted(scene_widths)} in {os.path.basename(args.json)}; matching generation width to each source scene.")
            args.match_scene_width = True

        # --match_scene_width needs the scenes, so switch to diff_text mode and bucket batches by
        # width (each batch must be a single width). Otherwise captions-only "text" mode is enough.
        if args.match_scene_width:
            dataset.mode = "diff_text"
            dataloader = DataLoader(
                dataset,
                batch_sampler=BucketBatchSampler(dataset, args.batch_size, drop_last=False, shuffle=False),
                num_workers=4
            )
        else:
            dataloader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=4,
                drop_last=False
            )

    # Generated levels get described by the captioner as it stands now, so MMLV scores only mean
    # something if the prompts came from a captioner that describes scenes the same way.
    if game == "MMLV" and not args.no_caption_score:
        report = mmlv_check_dataset(raw_data if args.caption_source_keys else dataset.data, tileset)
        print("\n".join(mmlv_describe_report(report)))

    if args.compare_checkpoints:
        scores_by_epoch = track_caption_adherence(args, device, dataloader, id_to_char, char_to_id, tile_descriptors, clip_model=clip_model, clip_processor=clip_processor)

    else:
        # Just run on one model and get samples as well
        width_range = resolve_eval_width_range(args)
        per_width_scores = {}
        result = calculate_caption_score_and_samples(device, pipe, dataloader, args.inference_steps, args.guidance_scale, args.seed, id_to_char, char_to_id, tile_descriptors, args.describe_absence, output=False, height=height, width=width, random_width=args.random_width, width_range=width_range, match_scene_width=args.match_scene_width, per_width_scores=per_width_scores, compute_score=not args.no_caption_score, game=game, prompt_metadata=prompt_metadata, compute_clip=args.use_clip_score, clip_model=clip_model, clip_processor=clip_processor)
        avg_score = result["avg_score"]
        all_samples = result["all_samples"]
        all_prompts = result["all_prompts"]
        compare_all_scores = result["compare_all_scores"]
        clip_all_scores = result["clip_all_scores"]
        scene_clip_all_scores = result["scene_clip_all_scores"]
        hamming_all_scores = result["hamming_all_scores"]
        js_all_scores = result["js_all_scores"]
        clip_image_embeddings = result.get("clip_image_embeddings")
        clip_text_embeddings = result.get("clip_text_embeddings")

        if avg_score is not None:
            print(f"Average caption adherence score: {avg_score:.4f}")
        if clip_all_scores:
            avg_clip_score = sum(clip_all_scores) / len(clip_all_scores)
            print(f"Average CLIP score: {avg_clip_score:.4f}")
        if scene_clip_all_scores:
            scene_clip_values = [score for score in scene_clip_all_scores if score is not None]
            if scene_clip_values:
                avg_scene_clip_score = sum(scene_clip_values) / len(scene_clip_values)
                print(f"Average scene CLIP score: {avg_scene_clip_score:.4f}")
        print(f"Generated {len(all_samples)} level samples")
        # Show how many samples were generated at each width and how well each width scored.
        # A width missing here means no caption was generated at that size.
        if per_width_scores:
            print("Samples and caption adherence by scene width:")
            for w in sorted(per_width_scores):
                scores = per_width_scores[w]
                print(f"\twidth {w}: {len(scores)} samples, avg score {sum(scores) / len(scores):.4f}")
        
        if args.save_image_samples:
            if isinstance(all_samples, list):
                # Mixed widths can't be stacked into one tensor; render each sample on its own.
                for i, sample in enumerate(all_samples):
                    visualize_samples(sample.unsqueeze(0), args.output_dir, start_index=i, prompts=[all_prompts[i]], game=game)
            else:
                visualize_samples(all_samples, args.output_dir, prompts=all_prompts, game=game)

        if args.save_as_json:
            scenes = samples_to_scenes(all_samples)
            # compare_all_scores is only populated per-sample when caption-adherence scoring
            # ran (i.e. not args.no_caption_score); otherwise leave "score" out of each entry.
            have_compare_scores = bool(compare_all_scores) and len(compare_all_scores) == len(scenes)
            have_clip_scores = bool(clip_all_scores) and len(clip_all_scores) == len(scenes)
            have_scene_clip_scores = bool(scene_clip_all_scores) and len(scene_clip_all_scores) == len(scenes)
            have_hamming_scores = bool(hamming_all_scores) and len(hamming_all_scores) == len(scenes)
            have_js_scores = bool(js_all_scores) and len(js_all_scores) == len(scenes)
            paired = []
            if game == "MMLV":
                mmlv_assign_fn, _ = mmlv_caption_tools(tileset, describe_absence=args.describe_absence)
            for idx, (prompt, scene, metadata) in enumerate(zip(all_prompts, scenes, prompt_metadata or [None] * len(scenes))):
                entry = {"prompt": prompt, "scene": scene}
                if game == "LR":
                    capt_scene = [[tile % common_settings.LR_TILE_COUNT for tile in row] for row in scene]
                    caption = lr_assign_caption(capt_scene, id_to_char, char_to_id, tile_descriptors, False, args.describe_absence)
                elif game == "MMLV":
                    caption = mmlv_assign_fn(scene)
                elif game in ("MM-Simple", "MM-Full"):
                    caption = mm_assign_caption(scene, id_to_char, char_to_id, tile_descriptors, False, args.describe_absence)
                else:  # Mario
                    caption = assign_caption(scene, id_to_char, char_to_id, tile_descriptors, False, args.describe_absence)
                entry[RULE_BASED_CAPTION_KEY] = caption
                if have_compare_scores and compare_all_scores[idx] is not None:
                    entry["score"] = compare_all_scores[idx]
                if have_clip_scores:
                    entry["clip_score"] = clip_all_scores[idx]
                if have_scene_clip_scores:
                    entry["scene_clip_score"] = scene_clip_all_scores[idx]
                if have_hamming_scores:
                    entry["hamming_distance"] = hamming_all_scores[idx]
                if have_js_scores:
                    entry["jensen-shannon"] = js_all_scores[idx]
                if metadata:
                    entry.update(metadata)
                paired.append(entry)
            output_files = selected_output_files(paired, args.caption_source_keys, args.all_captions)
            for filename, selected, _ in output_files:
                with open(os.path.join(args.output_dir, filename), "w") as f:
                    json.dump(selected, f, indent=4)

            if paired:
                summary = summarize_scene_caption_variation(
                    paired,
                    clip_image_embeddings=clip_image_embeddings if clip_image_embeddings is not None else None,
                    clip_text_embeddings=clip_text_embeddings if clip_text_embeddings is not None else None,
                    clip_model=clip_model,
                    clip_processor=clip_processor,
                    device=device,
                )
                summary_path = os.path.join(args.output_dir, "all_levels_scene_variation.json")
                with open(summary_path, "w") as f:
                    json.dump(summary, f, indent=4)
                print(f"Saved caption-variation summary to {summary_path}")


def select_output_entries(entries, sample_one, caption_key=None):
    """Choose one caption per source, optionally restricted to one caption source."""
    if not sample_one:
        selected = [(idx, entry) for idx, entry in enumerate(entries)
                    if caption_key is None or entry.get("caption_key") == caption_key]
        return [entry for _, entry in selected], {idx: pos for pos, (idx, _) in enumerate(selected)}
    groups = {}
    for idx, entry in enumerate(entries):
        if caption_key is not None and entry.get("caption_key") != caption_key:
            continue
        source = entry["source_index"]
        groups.setdefault(source, []).append(idx)
    chosen = []
    for candidates in groups.values():
        chosen.append(random.choice(candidates))
    return [entries[idx] for idx in chosen], {idx: pos for pos, idx in enumerate(chosen)}


def selected_output_files(entries, caption_source_keys, all_captions=False):
    """Build one output per requested source, sampling captions within that source."""
    if not caption_source_keys:
        selected, indices = select_output_entries(entries, False)
        return [("all_levels.json", selected, indices)]

    filenames = [caption_source_filename(key) for key in caption_source_keys]
    reserved_names = {"full", "scene_variation"}
    if len(set(filenames)) != len(filenames) or set(filenames) & reserved_names:
        raise ValueError("Caption source keys must map to distinct output filenames")
    return [
        (f"all_levels_{filename}.json",
         *select_output_entries(entries, not all_captions, caption_key=key))
        for key, filename in zip(caption_source_keys, filenames)
    ]


def expand_caption_items(data, caption_source_keys=None):
    """Create one generation item per caption pulled from the requested source keys."""
    items = []
    for idx, entry in enumerate(data):
        if not isinstance(entry, dict):
            continue

        source_name = entry.get("name") or entry.get("id") or f"entry_{idx}"
        source_group_id = f"{idx}:{source_name}"
        if caption_source_keys:
            for key in caption_source_keys:
                value = entry.get(key)
                source_key = key
                if key == RULE_BASED_CAPTION_KEY and not value:
                    value = rule_based_caption(entry)
                    source_key = rule_based_caption_key(entry)
                if isinstance(value, list):
                    captions = enumerate(value)
                elif isinstance(value, str) and value:
                    captions = [(0, value)]
                else:
                    continue

                for cidx, caption in captions:
                    if not isinstance(caption, str) or not caption:
                        continue
                    items.append({
                        "prompt": caption,
                        "scene": entry.get("scene"),
                        "metadata": {
                            "caption_key": source_key,
                            "caption_source_key": source_key,
                            "caption_index": cidx,
                            "source_index": idx,
                            "source_id": source_name,
                            "source_name": source_name,
                            "source_group_id": source_group_id,
                        },
                    })
        elif rule_based_caption(entry):
            caption = rule_based_caption(entry)
            caption_key = rule_based_caption_key(entry)
            items.append({
                "prompt": caption,
                "scene": entry.get("scene"),
                "metadata": {
                    "caption_key": caption_key,
                    "caption_source_key": caption_key,
                    "caption_index": 0,
                    "source_index": idx,
                    "source_id": source_name,
                    "source_name": source_name,
                    "source_group_id": source_group_id,
                },
            })
    return items


def expand_mm2_caption_items(data, all_captions, caption_source_keys=None):
    """One generation item per caption, each tagged with its source entry.
    Explicit caption source keys expand to all their caption variants. Entries can be
    caption-only (no scene)."""
    if caption_source_keys:
        return [
            {"prompt": item["prompt"], "scene": item["scene"], **item["metadata"]}
            for item in expand_caption_items(data, caption_source_keys)
        ]
    items = []
    for idx, entry in enumerate(data):
        if not isinstance(entry, dict):
            continue
        caption = rule_based_caption(entry)
        caption_key = rule_based_caption_key(entry)
        captions = [(caption, caption_key)] if caption else []
        for cap, key in captions:
            items.append({
                "prompt": cap,
                "scene": entry.get("scene"),
                "source_index": idx,
                "source_name": entry.get("name"),
                "caption_index": 0,
                "caption_key": key,
                "caption_source_key": key,
            })
    return items


def mm2_caption_adherence(args, device, pipe, items, tileset, compute_clip=False, clip_model=None, clip_processor=None):
    """Generate one scene per item and score it with the MM2 captioner. Batches
    are bucketed by scene size (an item's source scene shape, else
    args.height x args.width) since a batch must share one shape. Returns
    (average score, average clip score, average scene-CLIP score, results); each result carries
    the prompt, scene, its deterministic caption, the score, the clip score (if computed),
    the scene-based CLIP score (when available), and the source metadata. Caption-adherence
    scoring is skipped when args.no_caption_score is set or an item came from an LLM source;
    avg_score is then None if no rule-based items were scored, and generated entries still
    include the generated scene's rule-based caption."""
    compute_score = not args.no_caption_score
    assign_caption_fn, compare_captions_fn = mm2_caption_tools(tileset)

    # --height/--width default to Mario's size, so use the game's for captions with no scene
    _, _, game_height, game_width = resolve_game(args)
    by_shape = {}
    for item in items:
        if item.get("scene") is not None:
            shape = (len(item["scene"]), len(item["scene"][0]))
        else:
            shape = (game_height, game_width)
        by_shape.setdefault(shape, []).append(item)

    results = []
    score_sum = 0.0
    score_count = 0
    clip_score_sum = 0.0
    clip_count = 0
    scene_clip_score_sum = 0.0
    scene_clip_count = 0
    clip_image_embeddings = [] if compute_clip else None
    clip_text_embeddings = [] if compute_clip else None
    per_shape_scores = {}
    scene_embedding_cache = {}
    for shape in sorted(by_shape):
        height, width = shape
        bucket = by_shape[shape]
        for start in tqdm(range(0, len(bucket), args.batch_size),
                          desc=f"Generating {height}x{width}", unit="batch"):
            batch = bucket[start:start + args.batch_size]
            captions = [item["prompt"] for item in batch]
            generator = torch.Generator(device).manual_seed(int(args.seed))
            with torch.no_grad():
                samples = pipe(
                    caption=captions,
                    num_inference_steps=args.inference_steps,
                    height=height,
                    width=width,
                    guidance_scale=args.guidance_scale,
                    output_type="tensor",
                    batch_size=len(captions),
                    generator=generator,
                ).images

            if args.save_image_samples:
                visualize_samples(samples, args.output_dir, start_index=len(results),
                                  prompts=captions, game="MM2")

            scenes = samples_to_scenes(samples)
            for idx_in_batch, (item, scene) in enumerate(zip(batch, scenes)):
                entry = {
                    "prompt": item["prompt"],
                    "scene": scene,
                    "source_index": item["source_index"],
                    "source_name": item["source_name"],
                    "caption_index": item["caption_index"],
                    "caption_key": item.get("caption_key"),
                    "caption_source_key": item.get("caption_source_key"),
                }
                # Hamming distance and Jensen-Shannon divergence against the source dataset's
                # own scene (when it has one), independent of compute_score/compute_clip so
                # they're always available.
                source_scene_for_hamming = item.get("scene")
                if source_scene_for_hamming is not None:
                    hamming_distance = compute_hamming_distance(source_scene_for_hamming, scene)
                    if hamming_distance is not None:
                        entry["hamming_distance"] = hamming_distance
                    js_divergence = compute_jensen_shannon(source_scene_for_hamming, scene)
                    if js_divergence is not None:
                        entry["jensen-shannon"] = js_divergence
                actual_caption = assign_caption_fn(scene)
                entry[RULE_BASED_CAPTION_KEY] = actual_caption
                if compute_score and has_rule_based_prompt(item):
                    score = compare_captions_fn(item["prompt"], actual_caption)
                    score_sum += score
                    score_count += 1
                    per_shape_scores.setdefault(shape, []).append(score)
                    entry["score"] = score
                if compute_clip:
                    sample_image = render_scene_image(samples[idx_in_batch], "MM2")
                    sample_image_embed = compute_clip_image_embedding(sample_image, clip_model, clip_processor, device)
                    clip_image_embeddings.append(sample_image_embed.detach().cpu())
                    text_embed = compute_clip_text_embedding(item["prompt"], clip_model, clip_processor, device)
                    clip_text_embeddings.append(text_embed.detach().cpu())
                    clip_score = (sample_image_embed * text_embed).sum(dim=-1).item()
                    entry["clip_score"] = clip_score
                    clip_score_sum += clip_score
                    clip_count += 1

                    scene_clip_score = None
                    source_scene = item.get("scene")
                    if source_scene is not None:
                        scene_key = tuple(tuple(int(tile) for tile in row) for row in source_scene)
                        if scene_key not in scene_embedding_cache:
                            scene_reference_image = render_scene_image_from_scene(source_scene, "MM2")
                            scene_embedding_cache[scene_key] = compute_clip_image_embedding(scene_reference_image, clip_model, clip_processor, device)
                        scene_clip_score = (sample_image_embed * scene_embedding_cache[scene_key]).sum(dim=-1).item()
                        scene_clip_score_sum += scene_clip_score
                        scene_clip_count += 1
                    entry["scene_clip_score"] = scene_clip_score
                results.append(entry)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if len(per_shape_scores) > 1:
        print("Samples and caption adherence by scene size:")
        for shape in sorted(per_shape_scores):
            scores = per_shape_scores[shape]
            print(f"\t{shape[0]}x{shape[1]}: {len(scores)} samples, avg score {sum(scores) / len(scores):.4f}")

    avg_score = (score_sum / score_count) if compute_score and score_count else None
    avg_clip_score = (clip_score_sum / clip_count) if compute_clip and clip_count else None
    avg_scene_clip_score = (scene_clip_score_sum / scene_clip_count) if compute_clip and scene_clip_count else None
    return avg_score, avg_clip_score, avg_scene_clip_score, results, clip_image_embeddings, clip_text_embeddings


def track_caption_adherence(args, device, dataloader, id_to_char, char_to_id, tile_descriptors, using_unet_pipe=True, clip_model=None, clip_processor=None):

    _, tileset, height, width = resolve_game(args)
    
    # MM2 checkpoints need the MM2 tools, not the SMB defaults (as in main()).
    assign_caption_fn = compare_captions_fn = None
    if not args.no_caption_score and "mm2" in os.path.basename(tileset).lower():
        assign_caption_fn, compare_captions_fn = mm2_caption_tools(tileset)

    width_range = resolve_eval_width_range(args)

    checkpoint_dirs = [
        (int(d.split("-")[-1]), os.path.join(args.model_path, d))
        for d in os.listdir(args.model_path)
        if os.path.isdir(os.path.join(args.model_path, d)) and d.startswith("checkpoint-")
        and d[len("checkpoint-"):].isdigit()  # skip best, last, and EMA checkpoints
    ]
    checkpoint_dirs = sorted(checkpoint_dirs, key=lambda x: x[0])
    if os.path.isdir(os.path.join(args.model_path, "unet")):
        checkpoint_dirs.append((checkpoint_dirs[-1][0] + 1, args.model_path))

    # Prepare output paths
    scores_jsonl_path = os.path.join(args.model_path, f"{os.path.basename(args.json).split('.')[0]}_scores_by_epoch.jsonl")
    plot_png_path = os.path.join(args.model_path, f"{os.path.basename(args.json).split('.')[0]}_caption_scores_plot.png")
    # Companion plot: one caption-adherence line per scene width, so weaknesses at a particular
    # size are visible. Only meaningful when the eval set spans multiple widths.
    width_plot_png_path = os.path.join(args.model_path, f"{os.path.basename(args.json).split('.')[0]}_caption_scores_by_width_plot.png")
    # CLIP-score companion plot (only produced when --use_clip_score is set). Derived from the
    # same scores_jsonl_path file as the caption-adherence plot above, just a different key.
    clip_plot_png_path = os.path.join(args.model_path, f"{os.path.basename(args.json).split('.')[0]}_text_clip_scores_plot.png")
    scene_clip_plot_png_path = os.path.join(args.model_path, f"{os.path.basename(args.json).split('.')[0]}_scene_clip_scores_plot.png")

    # Handle file existence based on resume flag
    completed_epochs = set()
    if os.path.exists(scores_jsonl_path):
        if args.resume:
            # Create backup files with timestamp
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            if os.path.exists(scores_jsonl_path):
                backup_jsonl = scores_jsonl_path.replace('.jsonl', f'_backup_{timestamp}.jsonl')
                os.rename(scores_jsonl_path, backup_jsonl)
                # Copy content back to original file
                with open(backup_jsonl, 'r') as src, open(scores_jsonl_path, 'w') as dst:
                    for line in src:
                        entry = json.loads(line)
                        completed_epochs.add(entry['epoch'])
                        dst.write(line)
            if os.path.exists(plot_png_path):
                backup_png = plot_png_path.replace('.png', f'_backup_{timestamp}.png')
                os.rename(plot_png_path, backup_png)
        else:
            print(f"Error: Output files already exist. Use --resume to continue from previous run.")
            exit(1)

    # Initialize Plotter
    plotter = None
    if not args.no_caption_score:
        plotter = Plotter(
            log_file=scores_jsonl_path,
            update_interval=0.1,
            left_key="score",
            right_key=None,
            left_label="Caption Score",
            right_label=None,
            output_png=plot_png_path
        )

    # Companion Plotter for CLIP score, reading the same jsonl file but a different key.
    # Only created when --use_clip_score is set, since the jsonl rows otherwise have no
    # "clip_score" field to plot.
    clip_plotter = None
    scene_clip_plotter = None
    if args.use_clip_score:
        clip_plotter = Plotter(
            log_file=scores_jsonl_path,
            update_interval=0.1,
            left_key="text_clip_score",
            right_key=None,
            left_label="CLIP Score",
            right_label=None,
            output_png=clip_plot_png_path
        )
        scene_clip_plotter = Plotter(
            log_file=scores_jsonl_path,
            update_interval=0.1,
            left_key="scene_clip_score",
            right_key=None,
            left_label="Scene CLIP Score",
            right_label=None,
            output_png=scene_clip_plot_png_path
        )

    # Start plotting in a background thread
    import threading
    plot_thread = None
    if plotter is not None:
        plot_thread = threading.Thread(target=plotter.start_plotting)
        plot_thread.daemon = True
        plotter.running = True
        plot_thread.start()

    clip_plot_thread = None
    if clip_plotter is not None:
        clip_plot_thread = threading.Thread(target=clip_plotter.start_plotting)
        clip_plot_thread.daemon = True
        clip_plotter.running = True
        clip_plot_thread.start()

    scene_clip_plot_thread = None
    if scene_clip_plotter is not None:
        scene_clip_plot_thread = threading.Thread(target=scene_clip_plotter.start_plotting)
        scene_clip_plot_thread.daemon = True
        scene_clip_plotter.running = True
        scene_clip_plot_thread.start()

    scores_by_epoch = []
    with open(scores_jsonl_path, "a") as f:
        for epoch, checkpoint_dir in tqdm(checkpoint_dirs, desc="Evaluating Checkpoints"):
            if epoch in completed_epochs:
                print(f"Skipping already evaluated checkpoint: {checkpoint_dir}")
                continue
                
            print(f"Evaluating checkpoint: {checkpoint_dir}")
            
            pipe = get_pipeline(checkpoint_dir).to(device)

            per_width_scores = {}
            #clip_all_scores = [] if args.use_clip_score else None
            #scene_clip_all_scores = [] if args.use_clip_score else None
            # Pass the MM2 caption tools (None for other games) so MM2 scores with the MM2 captioner;
            # scene shape alone can't tell MM2 from Mario.
            result = calculate_caption_score_and_samples(
                device, pipe, dataloader, args.inference_steps, args.guidance_scale, args.seed, id_to_char, char_to_id, tile_descriptors, 
                args.describe_absence, output=False, width=width, height=height, random_width=args.random_width, 
                width_range=width_range, match_scene_width=args.match_scene_width, per_width_scores=per_width_scores, game=args.game,
                assign_caption_fn=assign_caption_fn, compare_captions_fn=compare_captions_fn,
                compute_score=not args.no_caption_score,
                compute_clip=args.use_clip_score, clip_model=clip_model, clip_processor=clip_processor
            )

            avg_score = result["avg_score"]
            avg_clip_score = result.get("avg_clip_score", None)
            avg_scene_clip_score = result.get("avg_scene_clip_score", None)

            # Collapse the per-width score lists into mean scores for this checkpoint.
            width_scores = {w: sum(s) / len(s) for w, s in per_width_scores.items() if s}

            #avg_clip_score = (sum(clip_all_scores) / len(clip_all_scores)) if clip_all_scores else None
            #scene_clip_values = [score for score in scene_clip_all_scores if score is not None] if scene_clip_all_scores is not None else []
            #avg_scene_clip_score = (sum(scene_clip_values) / len(scene_clip_values)) if scene_clip_values else None

            if avg_score is not None:
                print(f"Checkpoint {checkpoint_dir} - Average caption adherence score: {avg_score:.4f}")
            if avg_clip_score is not None:
                print(f"Checkpoint {checkpoint_dir} - Average CLIP score: {avg_clip_score:.4f}")
            if avg_scene_clip_score is not None:
                print(f"Checkpoint {checkpoint_dir} - Average scene CLIP score: {avg_scene_clip_score:.4f}")
            if len(width_scores) > 1:
                print("  By scene width: " + ", ".join(f"{w}:{width_scores[w]:.4f}" for w in sorted(width_scores)))
            result = {"epoch": epoch, "score": avg_score, "checkpoint_dir": checkpoint_dir, "width_scores": width_scores, "text_clip_score" : avg_clip_score, "scene_clip_score": avg_scene_clip_score}

            f.write(json.dumps(result) + "\n")
            f.flush()  # Ensure it's written immediately

            scores_by_epoch.append((epoch, avg_score, checkpoint_dir))

            # Update the plots after each checkpoint
            if plotter is not None:
                plotter.update_plot()
            plot_scores_by_width(scores_jsonl_path, width_plot_png_path)
            if clip_plotter is not None:
                clip_plotter.update_plot()
            if scene_clip_plotter is not None:
                scene_clip_plotter.update_plot()

    if plotter is not None:
        plotter.stop_plotting()
        plot_thread.join(timeout=1)
    if clip_plotter is not None:
        clip_plotter.stop_plotting()
        clip_plot_thread.join(timeout=1)
    if scene_clip_plotter is not None:
        scene_clip_plotter.stop_plotting()
        scene_clip_plot_thread.join(timeout=1)

    # Final redraw (covers the resume case where every checkpoint was already evaluated).
    plot_scores_by_width(scores_jsonl_path, width_plot_png_path)

    return scores_by_epoch

def calculate_caption_score_and_samples(device, pipe, dataloader, inference_steps, guidance_scale, random_seed, id_to_char, char_to_id, tile_descriptors, describe_absence, height, width, output=True, random_width=False, width_range=None, match_scene_width=False, per_width_scores=None, compute_score=True, game=None, assign_caption_fn=None, compare_captions_fn=None, prompt_metadata=None, compute_clip=False, clip_model=None, clip_processor=None):
    # compute_clip=True additionally renders each generated sample to an image (via the same
    # tile-based visualizer used for saving PNGs) and scores it against the prompt used to
    # generate it with CLIPScore-style cosine similarity. This is independent of compute_score:
    # it works for both structured and free-form (LLM) captions, since it doesn't rely on
    # deriving a structured caption from the generated scene. Per-sample scores are appended,
    # in generation order, to clip_all_scores list.
    # compute_score=False skips deriving a structured caption from each generated scene and scoring
    # it against the prompt. Use it for natural-language (LLM) captions, where that comparison is
    # meaningless. Samples and prompts are still collected; avg_score is returned as None.

    # Optional per-width score collection. When the caller passes a dict, each sample's caption
    # score is appended under the width it was generated at (per_width_scores[width] -> list of
    # scores). This lets callers break the overall adherence score down by scene size without
    # changing this function's return signature (which several training scripts depend on).

    # assign_caption_fn/compare_captions_fn override the game detection below, for
    # Mario Maker (which the height checks can't tell from Mario: both MARIO_HEIGHT).
    # Set here for MMLV so train_diffusion.py and every checkpoint comparison get them too.
    if compute_score and game == "MMLV" and assign_caption_fn is None:
        assign_caption_fn, compare_captions_fn = mmlv_caption_tools(common_settings.MMLV_TILESET, describe_absence=describe_absence)

    #Used for potential level scene pruning later
    original_mode = dataloader.dataset.mode

    # --match_scene_width reads the per-batch width from the source scene (the batch is bucketed
    # to one width). Only meaningful when scenes are present (diff_text mode).
    match_scene_width = match_scene_width and (original_mode == "diff_text" or isinstance(dataloader.dataset, PromptListDataset))

    # When random_width is on, draw one width per batch (keeping each batch uniform) from
    # width_range, snapped to a size the UNet can denoise. A dedicated seeded RNG keeps the
    # per-batch width sequence identical across checkpoints so comparisons stay fair.
    if random_width and not isinstance(pipe, FDMPipeline):
        if width_range is None:
            raise ValueError("random_width=True requires width_range=(min_width, max_width)")
        width_factor = unet_width_factor(pipe.unet)
        width_rng = random.Random(random_seed)
    else:
        random_width = False

    score_sum = 0.0
    score_count = 0
    total_count = 0
    all_samples = []
    all_prompts = []
    compare_all_scores = []
    clip_all_scores = []
    scene_clip_all_scores = []
    hamming_all_scores = []
    js_all_scores = []
    clip_image_embeddings = [] if compute_clip else None
    clip_text_embeddings = [] if compute_clip else None
    prompt_index = 0
    scene_embedding_cache = {}
    for batch_idx, batch in enumerate(dataloader):

        # The raw collated `batch` from the DataLoader doesn't reliably reflect the number of
        # samples: in "diff_text" mode it's a 2-tuple (scenes, captions), not a per-sample list.
        if original_mode == "diff_text":
            actual_batch_size = len(batch[1]) if len(batch) > 1 else len(batch[0])
        else:
            actual_batch_size = len(batch)

        batch_metadata = None
        batch_source_scenes = None
        if prompt_metadata is not None:
            batch_metadata = prompt_metadata[prompt_index:prompt_index + actual_batch_size]
        # Needed for scene CLIP scoring (compute_clip) and/or hamming distance against the
        # source scene, so fetch it whenever the dataset can supply it rather than gating it
        # on compute_clip alone.
        if original_mode == "diff_text":
            embeddings = getattr(dataloader.dataset, "block_embeddings", None)
            if embeddings is not None:
                embeddings = embeddings.to(batch[0].device)
            source_scenes = convert_to_level_format(batch[0], embeddings).tolist()
            batch_source_scenes = [{"scene": scene} for scene in source_scenes]
        else:
            batch_source_scenes = (
                dataloader.dataset.data[prompt_index:prompt_index + actual_batch_size]
                if hasattr(dataloader.dataset, "data") else None
            )
        prompt_index += actual_batch_size

        # Capture the source scene width before the scene is pruned out of the batch below.
        # The batch is bucketed to one width, so the first scene's width covers the whole batch.
        source_width = None
        if match_scene_width:
            source_width = (batch[0].shape[-1] if original_mode == "diff_text"
                            else len(batch_source_scenes[0]["scene"][0]))

        #Prune the one hot encoded level scene out of the batch if diff_text is being used
        if original_mode == "diff_text":
            batch = batch[1:]
            if len(batch)==1:
                batch=batch[0]

        # One width per batch so every sample in the batch shares a shape (required for batching).
        if match_scene_width:
            batch_width = source_width
        elif random_width:
            batch_width = sample_random_width(width_range[0], width_range[1], width_factor, width_rng)
        else:
            batch_width = width

        with torch.no_grad():  # Disable gradient computation to save memory
            if dataloader.dataset.negative_captions:
                # For negative captions, batch is (positive_captions, negative_captions)
                positive_captions, negative_captions = batch  # Unpack the batch directly
                param_values = {
                    "caption": list(positive_captions),
                    "negative_prompt": list(negative_captions),
                    "num_inference_steps": inference_steps,
                    "height": height,
                    "width": batch_width,
                    "guidance_scale": guidance_scale,
                    "output_type": "tensor",
                    "batch_size": len(positive_captions)
                }
            elif isinstance(pipe, FDMPipeline):
                param_values = {
                    "caption": list(batch),
                    "batch_size": len(batch),
                }
            else:
                param_values = {
                    "caption": list(batch),
                    "num_inference_steps": inference_steps,
                    "height": height,
                    "width": batch_width,
                    "guidance_scale": guidance_scale,
                    "output_type": "tensor",
                    "batch_size": len(batch)
                }

            generator = torch.Generator(device).manual_seed(int(random_seed))
            # Generate a batch of samples at once
            samples = pipe(generator=generator, **param_values).images  # (batch_size, ...)
            #print("samples.shape", samples.shape)
            for i in range(len(samples)):
                if dataloader.dataset.negative_captions:
                    caption = positive_captions[i]
                else:
                    caption = batch[i]
                    
                all_prompts.append(caption)

                # Convert this sample to a tile-id scene grid once; reused below both for the
                # hamming distance against the source scene and (when compute_score) for
                # deriving the sample's own caption.
                embeddings = getattr(dataloader.dataset, "block_embeddings", None)
                if embeddings is not None:
                    embeddings = embeddings.to(samples.device)
                sample_scene_grid = convert_to_level_format(samples[i].unsqueeze(0), embeddings)[0].tolist()

                # CLIP scoring is independent of compute_score (works for LLM captions too),
                # so it runs here before the compute_score early-continue below.
                if compute_clip:
                    sample_image = render_scene_image(samples[i], game)
                    sample_image_embed = compute_clip_image_embedding(sample_image, clip_model, clip_processor, device)
                    clip_image_embeddings.append(sample_image_embed.detach().cpu())
                    text_embed = compute_clip_text_embedding(caption, clip_model, clip_processor, device)
                    clip_text_embeddings.append(text_embed.detach().cpu())
                    clip_score = (sample_image_embed * text_embed).sum(dim=-1).item()
                    clip_all_scores.append(clip_score)

                    scene_clip_score = None
                    if batch_source_scenes is not None:
                        source_scene = batch_source_scenes[i].get("scene") if isinstance(batch_source_scenes[i], dict) else None
                        if source_scene is not None:
                            scene_key = tuple(tuple(int(tile) for tile in row) for row in source_scene)
                            if scene_key not in scene_embedding_cache:
                                scene_reference_image = render_scene_image_from_scene(source_scene, game)
                                scene_embedding_cache[scene_key] = compute_clip_image_embedding(scene_reference_image, clip_model, clip_processor, device)
                            scene_clip_score = (sample_image_embed * scene_embedding_cache[scene_key]).sum(dim=-1).item()

                    scene_clip_all_scores.append(scene_clip_score)

                # Hamming distance and Jensen-Shannon divergence against the source dataset's
                # own scene (when the source entry has one), independent of
                # compute_score/compute_clip so they're always available whenever the source
                # dataset provides scenes.
                hamming_distance = None
                js_divergence = None
                if batch_source_scenes is not None:
                    source_scene_for_hamming = batch_source_scenes[i].get("scene") if isinstance(batch_source_scenes[i], dict) else None
                    if source_scene_for_hamming is not None:
                        hamming_distance = compute_hamming_distance(source_scene_for_hamming, sample_scene_grid)
                        js_divergence = compute_jensen_shannon(source_scene_for_hamming, sample_scene_grid)
                hamming_all_scores.append(hamming_distance)
                js_all_scores.append(js_divergence)

                # The rule-based matcher is meaningful only for rule-based prompts.
                score_this_sample = compute_score and (
                    batch_metadata is None or has_rule_based_prompt(batch_metadata[i] or {})
                )
                if not score_this_sample:
                    if compute_score:
                        compare_all_scores.append(None)
                    all_samples.append(samples[i])
                    total_count += 1
                    continue

                scene = sample_scene_grid

                # MM2 and MMLV use assign_caption_fn (set above), so they never reach these by-game cases.
                if assign_caption_fn is not None:
                    actual_caption = assign_caption_fn(scene)
                elif game == "LR":
                    scene = [[tile % common_settings.LR_TILE_COUNT for tile in s] for s in scene]
                    actual_caption = lr_assign_caption(scene, id_to_char, char_to_id, tile_descriptors, False, describe_absence)
                elif game in ("MM-Simple", "MM-Full"):
                    actual_caption = mm_assign_caption(scene, id_to_char, char_to_id, tile_descriptors, False, describe_absence)
                elif game == "Mario":
                    actual_caption = assign_caption(scene, id_to_char, char_to_id, tile_descriptors, False, describe_absence)
                else:
                    raise ValueError(f"Unknown game type: {game}")


                if output: print(f"\t{caption}")
                # Same idea: MM2 and MMLV use compare_captions_fn above, so only the other games reach here.
                if compare_captions_fn is not None:
                    compare_score = compare_captions_fn(caption, actual_caption)
                elif game == "LR":
                    compare_score = lr_compare_captions(caption, actual_caption)
                elif game in ("MM-Simple", "MM-Full"):
                    compare_score = mm_compare_captions(caption, actual_caption)
                elif game == "Mario":
                    compare_score = compare_captions(caption, actual_caption)
                else:
                    raise ValueError(f"Unknown game type: {game}")

                if output: print(f"\tcompare_score: {compare_score}")
                compare_all_scores.append(compare_score)
                score_count += 1

                # Record this sample's score against the width it was generated at, so callers
                # can plot/inspect adherence separately for each scene size.
                if per_width_scores is not None:
                    per_width_scores.setdefault(batch_width, []).append(compare_score)

                score_sum += compare_score
                total_count += 1

                all_samples.append(samples[i])  # (channels, height, width); stacked/kept-as-list below
                del sample_scene_grid, scene, actual_caption  # Remove unused variables

        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # Clear GPU VRAM cache

        if output: print(f"Batch {batch_idx+1}/{len(dataloader)}:")

    avg_score = (score_sum / score_count) if compute_score and score_count else None

    # CLIP averages are independent of compute_score/game.
    valid_clip_scores = clip_all_scores if clip_all_scores is not None else []
    avg_clip_score = (
        sum(valid_clip_scores) / len(valid_clip_scores)
        if len(valid_clip_scores) > 0 else None
    )

    valid_scene_clip_scores = (
        [s for s in scene_clip_all_scores if s is not None]
        if scene_clip_all_scores is not None else []
    )
    avg_scene_clip_score = (
        sum(valid_scene_clip_scores) / len(valid_scene_clip_scores)
        if len(valid_scene_clip_scores) > 0 else None
    )

    # Stack all per-sample (C,H,W) tensors into one (N,C,H,W) batch. With random_width the
    # widths differ across batches and can't be stacked, so keep a list of (C,H,W) tensors;
    # downstream samples_to_scenes / per-sample visualization handle either form.
    if len({tuple(s.shape) for s in all_samples}) == 1:
        all_samples = torch.stack(all_samples, dim=0)[:total_count]
    else:
        all_samples = all_samples[:total_count]

    dataloader.dataset.mode = original_mode

    result = dict()
    result["avg_score"] = avg_score
    result["avg_clip_score"] = avg_clip_score
    result["avg_scene_clip_score"] = avg_scene_clip_score
    result["all_samples"] = all_samples
    result["all_prompts"] = all_prompts
    result["compare_all_scores"] = compare_all_scores
    result["clip_all_scores"] = clip_all_scores if clip_all_scores is not None else None
    result["scene_clip_all_scores"] = scene_clip_all_scores if scene_clip_all_scores is not None else None
    result["hamming_all_scores"] = hamming_all_scores if hamming_all_scores is not None else None
    result["js_all_scores"] = js_all_scores if js_all_scores is not None else None
    result["clip_image_embeddings"] = clip_image_embeddings if compute_clip else None
    result["clip_text_embeddings"] = clip_text_embeddings if compute_clip else None

    return result

if __name__ == "__main__":
    main()