"""
Sample captions from a captions json (e.g. a *_RandomTest-*.json), generate a level for each one
with text_to_level_diffusion's generator, and save the prompt/level pairs as a json that
ascii_data_browser.py can open. Each entry holds:
    prompt  - the caption the level was generated from (shown with "Show Prompt" in the browser)
    rule_based_caption - the caption assigned to the generated scene
    scene   - the generated scene
    caption_key - the --captions_json field the prompt came from (e.g. 'caption', 'gemma4:12b_captions')
    seed, source_index, caption_index - seed and source-list indexes

Example:
python generate_prompt_level_pairs.py --model_path Game_MMLV/10_20-conditional-mlm --captions_json Game_MMLV/DATA/10_20_RandomTest-regular.json --caption_keys rule_based_caption --num_pairs 50 --save_images
python ascii_data_browser.py Game_MMLV/10_20-conditional-mlm/10_20_RandomTest-regular_pairs/10_20_RandomTest-regular_pairs.json MMLV
"""
import argparse
import contextlib
import io
import json
from util.caption_sources import (
    RULE_BASED_CAPTION_KEY, rule_based_caption, rule_based_caption_key,
)
import os
import random
import sys
from types import SimpleNamespace

import torch
from tqdm import tqdm

import util.common_settings as common_settings
from text_to_level_diffusion import InteractiveLevelGeneration


def parse_args():
    parser = argparse.ArgumentParser(description="Generate prompt/level pairs from explicitly selected caption fields")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the trained text-conditional diffusion model")
    parser.add_argument("--captions_json", type=str, required=True, help="JSON list of source entries")
    parser.add_argument("--caption_keys", nargs="+", required=True,
                        help="Caption field(s) to sample from, e.g. rule_based_caption or gemma4:12b_captions")
    parser.add_argument("--num_pairs", type=int, default=50, help="Number of captions to sample (capped at the number of captions available)")
    parser.add_argument("--game", type=str, default=None, choices=common_settings.GAME_CLI_CHOICES, help="Game the model was trained on. Defaults to the 'game' in the model's interactive_defaults.json")
    parser.add_argument("--seed", type=int, default=42, help="Seed for picking captions; pair i is generated with seed + i")
    parser.add_argument("--num_inference_steps", type=int, default=common_settings.NUM_INFERENCE_STEPS, help="Number of denoising steps")
    parser.add_argument("--guidance_scale", type=float, default=common_settings.GUIDANCE_SCALE, help="Guidance scale for classifier-free guidance")
    parser.add_argument("--describe_absence", action="store_true", default=False, help="Indicate when there are no occurrences of an item or structure in the assigned captions")
    parser.add_argument("--automatic_negative_captions", action="store_true", default=False, help="Automatically create negative captions for the prompts")
    parser.add_argument("--automatic_absence_captions", action="store_true", default=False, help="Automatically append absence captions to the prompts")
    parser.add_argument("--output_dir", type=str, default=None, help="Folder for the pairs json and any saved images (default: <model_path>/<captions_json name>_pairs)")
    parser.add_argument("--save_images", action="store_true", default=False, help="Also save a png of each generated level in --output_dir alongside the json")
    parser.add_argument("--show_generation", action="store_true", help="Print text_to_level_diffusion's per-pair output (params, assigned caption, denoising bar) instead of the default tqdm progress bar")
    return parser.parse_args()


def resolve_game(args):
    if args.game:
        return args.game
    defaults_path = os.path.join(args.model_path, "interactive_defaults.json")
    if os.path.isfile(defaults_path):
        with open(defaults_path) as f:
            game = json.load(f).get("game")
        if game:
            return game
    raise ValueError(f"No --game given and no game found in {defaults_path}")


def collect_captions(entries, caption_keys):
    """Return (caption, field name, entry index, caption index) for selected sources."""
    captions = []
    for entry_index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        for field in caption_keys:
            source_key = field
            if field == RULE_BASED_CAPTION_KEY:
                value = rule_based_caption(entry)
                source_key = rule_based_caption_key(entry) or RULE_BASED_CAPTION_KEY
            else:
                value = entry.get(field)
            source_captions = value if isinstance(value, list) else [value]
            for caption_index, caption in enumerate(source_captions):
                if isinstance(caption, str) and caption:
                    captions.append((caption, source_key, entry_index, caption_index))
    return captions


def main():
    args = parse_args()
    game = resolve_game(args)
    config = common_settings.get_game_config(game)

    with open(args.captions_json) as f:
        captions = collect_captions(json.load(f), args.caption_keys)
    if not captions:
        raise ValueError(f"No captions found under {args.caption_keys} in {args.captions_json}")
    if args.num_pairs > len(captions):
        print(f"Only {len(captions)} captions in {args.captions_json}; generating {len(captions)} pairs")
    picked = random.Random(args.seed).sample(range(len(captions)), min(args.num_pairs, len(captions)))

    # Arguments InteractiveLevelGeneration reads off text_to_level_diffusion's parsed args
    gen_args = SimpleNamespace(
        model_path=args.model_path,
        game=game,
        tileset=config["tileset"],
        describe_absence=args.describe_absence,
        automatic_negative_captions=args.automatic_negative_captions,
        automatic_absence_captions=args.automatic_absence_captions,
        visualize=False,
    )
    generator_app = InteractiveLevelGeneration(gen_args, interactive=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    pairs_name = os.path.splitext(os.path.basename(args.captions_json))[0] + "_pairs"
    output_dir = args.output_dir or os.path.join(args.model_path, pairs_name)
    output_json = os.path.join(output_dir, pairs_name + ".json")
    os.makedirs(output_dir, exist_ok=True)

    pairs = []
    for i, caption_index in enumerate(tqdm(picked, desc="Generating pairs", unit="pair", disable=args.show_generation)):
        seed = args.seed + i
        prompt, caption_key, entry_index, source_caption_index = captions[caption_index]
        param_values = {
            "caption": prompt,
            "num_inference_steps": args.num_inference_steps,
            "guidance_scale": args.guidance_scale,
            "show_progress_bar": args.show_generation,
        }
        generator_app.get_extra_params(param_values)
        #generate_image prints its params and the assigned caption for every pair, which would
        #bury the progress bar, so capture it unless --show_generation (and surface it on failure).
        generation_log = io.StringIO()
        with contextlib.redirect_stdout(sys.stdout if args.show_generation else generation_log):
            image = generator_app.generate_image(param_values, torch.Generator(device).manual_seed(seed))
        if image is None:
            tqdm.write(generation_log.getvalue().rstrip())
            tqdm.write(f"Generation failed for caption {caption_index}; skipping")
            continue

        pairs.append({
            "prompt": prompt,
            "caption_key": caption_key,
            RULE_BASED_CAPTION_KEY: generator_app.last_actual_caption,
            "scene": generator_app.last_scene,
            "seed": seed,
            "source_index": entry_index,
            "caption_index": source_caption_index,
        })
        if args.save_images:
            image.save(os.path.join(output_dir, f"{len(pairs) - 1:03d}.png"))
        if args.show_generation:
            print(f"[{i + 1}/{len(picked)}] generated pair for caption {caption_index}")

    with open(output_json, "w") as f:
        json.dump(pairs, f, indent=2)
    print(f"Saved {len(pairs)} pairs to {output_json}")


if __name__ == "__main__":
    main()
