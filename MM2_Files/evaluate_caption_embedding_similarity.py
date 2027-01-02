"""Compare the captions an LLM gives one scene, using the text encoders the
diffusion models train with.

Usage:
    python MM2_Files/evaluate_caption_embedding_similarity.py --input captions.json --caption_key gemma3:12b_captions --baseline

Cosine is the measure here because we ask the LLM for captions that vary in length,
and cosine ignores length. It only asks whether two captions point the same way, so a
short caption and a long one saying the same thing still score high.

Nothing here reads tiles, so it should work on Mega Man captions too, but that is
untested. 
"""

import argparse
import itertools
import json
import math
import os
import random
import statistics
import sys
from pathlib import Path

# Only for running this file directly. Imports already find the root.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn.functional as F

from models.sentence_transformers_helper import encode, load_pretrained_encoder

# One per encoder family the helper can load. MiniLM is the default for its size.
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
CLIP = "sentence-transformers/clip-vit-b-32"
T5 = "t5-base"

FLOOR_PAIRS = 20000


def read_caption_sets(path, caption_key, limit=None, expected_captions=5):
    """Caption lists and their original indices, plus the number skipped."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("entries", [])

    sets, indices, skipped = [], [], 0
    for index, entry in enumerate(data):
        captions = entry.get(caption_key)
        if (not isinstance(captions, list) or len(captions) != expected_captions
                or any(not isinstance(c, str) or not c.strip() for c in captions)):
            skipped += 1
            continue
        sets.append([c.strip() for c in captions])
        indices.append(index)
        if limit and len(sets) >= limit:
            break
    return sets, indices, skipped


def split_phrases(caption):
    """The same period split split_pretrained_sentences training uses."""
    return [s.strip() for s in caption.split(".") if s.strip()] or [caption]


def phrase_orderings(caption, count):
    """Keep the original and sample distinct phrase orders when available."""
    body = caption[:-1] if caption.endswith(".") else caption
    phrases = [phrase for phrase in body.split(". ") if phrase]

    orderings = [caption]
    seen = {tuple(phrases)}
    max_distinct = math.factorial(len(phrases)) if len(phrases) <= 8 else None
    while len(orderings) < count:
        shuffled = phrases[:]
        random.shuffle(shuffled)
        key = tuple(shuffled)
        exhausted = max_distinct is not None and len(seen) >= max_distinct
        if key in seen and not exhausted:
            continue
        seen.add(key)
        orderings.append(". ".join(shuffled) + "." if shuffled else caption)
    return orderings


def embed(texts, tokenizer, model, batch_size, device, split=True):
    """Each distinct string mapped to its unit vector, embedded once. With split,
    that vector is the mean of the caption's phrase vectors."""
    # The ceiling pass hands the same caption back repeatedly, so embed each once
    pieces = {text: split_phrases(text) if split else [text] for text in set(texts)}
    unique = sorted({p for ps in pieces.values() for p in ps})
    piece_vectors = {}
    for i in range(0, len(unique), batch_size):
        chunk = unique[i:i + batch_size]
        for text, vector in zip(chunk, encode(chunk, tokenizer, model, device)):
            piece_vectors[text] = vector
    return {text: F.normalize(torch.stack([piece_vectors[p] for p in ps]).mean(0), dim=0)
            for text, ps in pieces.items()}


def pair_sims(captions, vectors):
    """Cosine of every distinct pair."""
    # encode() returns unit vectors, so a dot product is the cosine
    return [float(torch.dot(vectors[a], vectors[b]))
            for a, b in itertools.combinations(captions, 2)]


def summarize(caption_sets, vectors, per_scene=False, scene_indices=None):
    """How alike one scene's captions are, and whether that holds across scenes."""
    means, stds, scenes = [], [], []
    for index, captions in enumerate(caption_sets):
        sims = pair_sims(captions, vectors)
        means.append(statistics.fmean(sims))
        # pstdev, since these pairs are the whole set for the scene and not a
        # sample drawn from a larger one
        stds.append(statistics.pstdev(sims) if len(sims) > 1 else 0.0)
        if per_scene:
            # Same pair order as pair_sims, numbered from 1 to match the captions
            labels = [f"{a}-{b}" for a, b in
                      itertools.combinations(range(1, len(captions) + 1), 2)]
            scenes.append({
                "scene_index": scene_indices[index] if scene_indices is not None else index,
                "captions": {str(n): c for n, c in enumerate(captions, 1)},
                "pair_similarities": dict(zip(labels, sims)),
                "average": means[-1],
                "standard_deviation": stds[-1],
            })
    if not means:
        return None
    result = {
        "scene_count": len(means),
        "caption_count": sum(len(c) for c in caption_sets),
        "pair_count": sum(len(c) * (len(c) - 1) // 2 for c in caption_sets),
        "average_pairwise_cosine_similarity": statistics.fmean(means),
        "average_scene_standard_deviation": statistics.fmean(stds),
        "standard_deviation_of_scene_averages": statistics.pstdev(means) if len(means) > 1 else 0.0,
    }
    if per_scene:
        result["scenes"] = scenes
    return result


def floor_score(caption_sets, vectors):
    """What captions from different scenes score. A floor to read the rest against."""
    flat = [(i, c) for i, captions in enumerate(caption_sets) for c in captions]
    # Sampled rather than every cross-scene pair, which grows with the square of
    # the dataset. Fixed seed so a rerun gives the same floor
    rng = random.Random(0)
    sims = []
    for _ in range(FLOOR_PAIRS):
        (i, a), (j, b) = rng.sample(flat, 2)
        if i != j:            # same scene is the thing we are measuring against
            sims.append(float(torch.dot(vectors[a], vectors[b])))
    if not sims:
        return None
    return {"pair_count": len(sims),
            "average_pairwise_cosine_similarity": statistics.fmean(sims),
            "standard_deviation": statistics.pstdev(sims)}


def ceiling_score(caption_sets, tokenizer, model, batch_size, device, split=True):
    """What one caption reworded scores, as a ceiling. One-phrase captions are
    skipped, since there is nothing to reorder."""
    # First caption of each scene only, since reordering the rest measures the
    # same thing again
    usable = [c[0] for c in caption_sets if len(c[0].split(". ")) > 1]
    if not usable:
        return None
    # Same caption count as the real scenes, so the pair counts match
    per_scene = round(statistics.fmean(len(c) for c in caption_sets))
    shuffled = [phrase_orderings(caption, per_scene) for caption in usable]
    vectors = embed([c for group in shuffled for c in group],
                    tokenizer, model, batch_size, device, split)
    return summarize(shuffled, vectors)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Cosine similarity between an LLM's captions for the same scene.")
    parser.add_argument("--input", required=True,
                        help="JSON dataset from llm_ascii_to_caption.py or MarioMaker_llm_captions.py.")
    parser.add_argument("--caption_key", required=True,
                        help="Entry key holding the caption list, e.g. "
                             "'gemma3:12b_captions'.")
    parser.add_argument("--encoder", action="append", default=None,
                        help=f"Encoder to embed with, repeated for several. Known good: "
                             f"{MINILM}, {CLIP}, {T5}. Default: {MINILM}.")
    parser.add_argument("--output", default=None,
                        help="Where to write the summary. Prints it otherwise.")
    parser.add_argument("--limit", type=int, default=None, help="Only use this many scenes.")
    parser.add_argument("--expected_captions", type=int, default=5,
                        help="Number of captions required per scene. Default: 5.")
    parser.add_argument("--batch_size", type=int, default=256,
                        help="Captions per forward pass. Default: 256.")
    parser.add_argument("--baseline", action="store_true",
                        help="Also score unrelated captions and reorderings of one "
                             "caption, as reference scores.")
    parser.add_argument("--per_scene", action="store_true",
                        help="Also write every scene's captions, pair similarities, "
                             "average and standard deviation. Unsafe on a large, full dataset.")
    parser.add_argument("--whole_captions", dest="split_sentences", action="store_false",
                        help="Embed each caption as one string. By default each "
                             "period-separated phrase is embedded on its own, as "
                             "--split_pretrained_sentences training does, and averaged "
                             "into one vector per caption.")
    parser.add_argument("--device", default=None, help="Torch device. Default: cuda if present.")
    args = parser.parse_args(argv)
    if args.expected_captions < 2:
        parser.error("--expected_captions must be at least 2")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    caption_sets, indices, skipped = read_caption_sets(
        args.input, args.caption_key, args.limit, args.expected_captions)
    if not caption_sets:
        sys.exit(f"ERROR: no scenes with {args.expected_captions} usable captions in {args.input} "
                 f"(looked for {args.caption_key})")

    summary = {"input": str(args.input), "caption_key": args.caption_key,
               "device": device, "split_sentences": args.split_sentences,
               "expected_captions": args.expected_captions,
               "scene_count": len(caption_sets),
               "skipped_count": skipped, "encoders": {}}

    # One encoder at a time, so only one of them is in memory
    for name in (args.encoder or [MINILM]):
        print(f"Embedding with {name} on {device}...")
        model, tokenizer, _ = load_pretrained_encoder(name, device)
        model.eval()
        vectors = embed([c for captions in caption_sets for c in captions],
                        tokenizer, model, args.batch_size, device, args.split_sentences)
        score = summarize(caption_sets, vectors, args.per_scene, indices)
        if args.baseline:
            score["floor_unrelated_scenes"] = floor_score(caption_sets, vectors)
            score["ceiling_reordered_phrases"] = ceiling_score(
                caption_sets, tokenizer, model, args.batch_size, device,
                args.split_sentences)
        summary["encoders"][name] = score
        if score:
            print(f"Average pairwise cosine similarity: "
                  f"{score['average_pairwise_cosine_similarity']:.4f}")

    if args.output:
        Path(args.output).write_text(json.dumps(summary, indent=4), encoding="utf-8")
        print(f"Wrote caption similarity scores to {args.output}")
    else:
        print(json.dumps(summary, indent=4))
    return summary


if __name__ == "__main__":
    main()
