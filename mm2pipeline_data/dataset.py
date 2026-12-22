"""Build a tile-id dataset from ASCII level files, and split a dataset into
train/validate/test.

Two subcommands when run as a module:
    python -m mm2pipeline_data.dataset build  --input ... --output_folder ... --tileset ...
    python -m mm2pipeline_data.dataset split  --input ...

``build`` parses each .txt file into per-level row lists (split on "(source_num)"
headers), crops each level to a WINDOW_H x WINDOW_W window (best window, or every
window with --sliding_window) and emits a grid of tile ids. Per-level metadata
(the metadata.json sidecar written by ``mm2pipeline_data.ascii to-ascii``) is folded
into each sample, the goal is stripped unless --no-strip_goal, windows the filters
reject are diverted to a companion "dropped" dataset, and --with_images crops the
matching slice of each level's rendered PNG. One of those filters is an A* run that
drops windows the player could not get across, which is on by default. ``split`` shuffles a dataset and
writes -train / -validate / -test files next to it.
"""

import argparse
import json
import math
import os
import sys
import re
import random
from pathlib import Path

from captions.util import sorted_tile_chars

from . import paths
from .ascii import _connected_components

# The sky blue toost renders, for painting over objects wiped from the tiles.
MM2_SKY = (0x5C, 0x94, 0xFC)

WINDOW_H = 20
WINDOW_W = 20
EXTRA_TILE = "_"


# ===========================================================================
# build
# ===========================================================================

def load_tileset(path):
    if not os.path.isfile(path):
        sys.exit(f"ERROR: Tileset file not found at {path}")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    chars = sorted_tile_chars(data)
    # Determine the extra/padding tile for unknown source characters.
    # If "_" is already a real tile in this tileset (e.g., extended_tiles.json
    # defines it as semisolid platform), use a null-byte sentinel instead so
    # unknown chars don't silently become semisolid tiles.
    if EXTRA_TILE not in chars:
        extra_tile = EXTRA_TILE
    else:
        extra_tile = "\x00"
    chars.append(extra_tile)
    return {ch: idx for idx, ch in enumerate(chars)}, extra_tile


def _pad_rows(rows, width, empty_char):
    # Pad short levels at the top (and pad every row out to `width`) so the
    # level stays bottom-aligned in the window -- the ground belongs on the
    # bottom rows, not floating in the middle.
    pad_rows = max(0, WINDOW_H - len(rows))
    padded = [empty_char * width] * pad_rows + list(rows)
    return [r.ljust(width, empty_char) for r in padded]


def extract_best_window(rows, tile_to_id, extra_tile=EXTRA_TILE, empty_char="-"):
    """Return (best_scene, best_x): the single WINDOW_H x WINDOW_W window with
    the most non-empty tiles (the busiest slice of the level) and the column
    offset (in tiles, from the left edge) where that window starts. Returns
    (None, None) when the level is too small to hold a window.

    best_x is the game-grid column of the window's left edge, which is what the
    image cropper needs to line the picture up with the tile sample."""
    extra_id = tile_to_id.get(extra_tile, 0)
    empty_id = tile_to_id.get(empty_char, 0)

    height = len(rows)
    width = max((len(r) for r in rows), default=0)

    if width < WINDOW_W or height == 0:
        return None, None

    padded = _pad_rows(rows, width, empty_char)

    best_score = -1
    best_scene = None
    best_x = None

    for x in range(width - WINDOW_W + 1):
        scene = []
        score = 0
        for y in range(WINDOW_H):
            row_slice = padded[y][x : x + WINDOW_W]
            id_row = []
            for ch in row_slice:
                tid = tile_to_id.get(ch, extra_id)
                id_row.append(tid)
                if tid not in (empty_id, extra_id):
                    score += 1
            scene.append(id_row)

        if score > best_score:
            best_score = score
            best_scene = scene
            best_x = x

    return best_scene, best_x


def window_slices_object(x, boxes, window_w=None):
    """True if a window starting at column x cuts a box instead of holding it whole."""
    # Read the global here instead of defaulting to it -- --window_w rewrites it
    # long after this module is imported.
    right = x + (WINDOW_W if window_w is None else window_w)
    for box in boxes:
        box_left = box["x"]
        box_right = box_left + box["w"]
        if box_left < right and box_right > x:          # they overlap at all...
            if box_left < x or box_right > right:       # ...but not completely
                return True
    return False


def redundant_columns(columns, protected):
    """Columns sitting inside a run of three or more identical ones, skipping any a
    protected box occupies. Dropping one of those shortens a flat stretch or a patch
    of sky; needing a run of three is what keeps a 2-wide pipe from losing a half."""
    out = []
    for i in range(1, len(columns) - 1):
        if i not in protected and columns[i - 1] == columns[i] == columns[i + 1]:
            out.append(i)
    return out


def carve_window(padded, left, right, boxes, target_w):
    """Trim a widened span back to target_w by dropping redundant columns, so an
    object that would have been cut fits in a normal-width scene instead. Returns the
    columns to keep, or None when there isn't enough redundancy to get there."""
    columns = [tuple(row[c] for row in padded) for c in range(left, right)]
    protected = {c - left for box in boxes
                 for c in range(box["x"], box["x"] + box["w"])
                 if left <= c < right}
    need = len(columns) - target_w
    if need <= 0:
        return list(range(left, right))

    removable = redundant_columns(columns, protected)
    if len(removable) < need:
        return None
    # Spread the drops over the run so one flat stretch doesn't absorb all of them
    step = len(removable) / need
    drop = set()
    for i in range(need):
        drop.add(removable[int(i * step)])
    for i in removable:                 # int() can land twice on a short list
        if len(drop) == need:
            break
        drop.add(i)
    return [left + i for i in range(len(columns)) if i not in drop]


def widen_window(x, boxes, level_width, window_w=None):
    """Grow a window sideways until every protected box it touches sits inside it
    whole. Returns (left, right), clamped to the level, so a box the level itself
    cut off can still leave the window short."""
    left = x
    right = x + (WINDOW_W if window_w is None else window_w)
    growing = True
    while growing:
        growing = False
        for box in boxes:
            box_left = box["x"]
            box_right = box_left + box["w"]
            if box_left < right and box_right > left:   # they overlap at all...
                if box_left < left:                     # ...so take the whole box in
                    left, growing = box_left, True
                if box_right > right:
                    right, growing = box_right, True
    return max(0, left), min(level_width, right)


def erase_cropped_remnants(rows, boxes, top_cut, empty_char):
    """Blanks whatever's left of a protected box once the level is cropped to
    WINDOW_H rows, since there's no other window to fall back on here."""
    height = len(rows)
    grid = None
    blanked = []
    for box in boxes:
        if "y" not in box.get("axis", "xy"):
            continue
        top = box["y"]
        bottom = top + box["h"] - 1
        if not top < top_cut <= bottom:
            continue
        blanked.append({"x": box["x"], "w": box["w"],
                        "r0": 0, "r1": bottom - top_cut})
        if grid is None:
            grid = [list(r) for r in rows]
        for row in range(top_cut, bottom + 1):
            r = row - top_cut
            if not 0 <= r < height:
                continue
            for c in range(box["x"], box["x"] + box["w"]):
                if 0 <= c < len(grid[r]):
                    grid[r][c] = empty_char
    if grid is None:
        return rows, []
    return ["".join(r) for r in grid], blanked


def extract_all_windows(rows, tile_to_id, extra_tile=EXTRA_TILE, stride=1, empty_char="-",
                        protected_boxes=(), slice_policy="skip"):
    """Slide a WINDOW_H x WINDOW_W window across the level and return every window
    as a list of (x, scene, cols) triples, where x is the game-grid column of
    the window's left edge (needed to crop the matching slice of the level image)
    and cols is every level column the window kept, left to right.
    Air-only windows are dropped so empty gaps don't end up in the dataset.
    A position that would cut one of protected_boxes is either skipped, since sliding
    gives us more windows than we need, or widened until the whole object is inside,
    depending on slice_policy. Widening makes a scene wider than WINDOW_W, so it is
    not the default. Returns (windows, skipped, carved)."""
    extra_id = tile_to_id.get(extra_tile, 0)
    empty_id = tile_to_id.get(empty_char, 0)

    width = max((len(r) for r in rows), default=0)

    if width < WINDOW_W or not rows:
        return [], 0, 0

    padded = _pad_rows(rows, width, empty_char)

    # Cover the right edge when stride doesn't divide evenly, but only add a
    # fresh edge window when the tail is big enough to carry new content;
    # otherwise snap the last window to the edge so we don't stack a duplicate.
    last_x = width - WINDOW_W
    xs = list(range(0, last_x + 1, stride))
    if xs[-1] != last_x:
        min_tail = max(1, min(stride, WINDOW_W) // 2)
        if last_x - xs[-1] >= min_tail:
            xs.append(last_x)
        else:
            xs[-1] = last_x

    # An object wider than the window can never fit, so protecting it is pointless.
    boxes = [b for b in protected_boxes
             if b["w"] <= WINDOW_W and "x" in b.get("axis", "xy")]
    # Carving can still shorten a horizontal pipe, so it protects every box
    keep_whole = [b for b in protected_boxes if b["w"] <= WINDOW_W]
    skipped = 0
    carved = 0
    spans = []                  # the columns each window keeps, left to right
    for x in xs:
        if slice_policy == "skip":
            if window_slices_object(x, boxes):
                skipped += 1
                continue
            spans.append(list(range(x, x + WINDOW_W)))
            continue
        left, right = widen_window(x, boxes, width)
        if slice_policy == "expand":
            spans.append(list(range(left, right)))
            continue
        cols = carve_window(padded, left, right, keep_whole, WINDOW_W)
        if cols is None:        # not enough slack to carve it back down
            skipped += 1
            continue
        if right - left > WINDOW_W:
            carved += 1
        spans.append(cols)

    scenes = []
    for cols in spans:
        scene = []
        has_content = False
        for row in padded[:WINDOW_H]:
            id_row = []
            for c in cols:
                tid = tile_to_id.get(row[c], extra_id)
                id_row.append(tid)
                if tid != empty_id:
                    has_content = True
            scene.append(id_row)
        if has_content:
            # cols, not just the left edge: carving can leave them non-contiguous
            scenes.append((cols[0], scene, cols))

    return scenes, skipped, carved


def count_non_air_tiles(scene, empty_id, extra_id):
    """Number of "real" tiles in a window -- everything that isn't the empty
    (sky) tile or the unknown/padding tile. Used to throw out samples that are
    mostly air and carry too little structure to be worth training on."""
    return sum(
        1
        for row in scene
        for tid in row
        if tid not in (empty_id, extra_id)
    )


# Copied from create_megaman_json_data.py so both games filter the same way.
def border_flood_fill_count(scene, blocking_ids, void_ids=frozenset()):
    """ 
    Count how many tiles are reachable by a fill seeded from
    every open tile the player could enter the scene from.

    Used to filter out scenes that are completely blocked in
    """
    height = len(scene)
    width = len(scene[0]) if height else 0
    if not width:
        return 0

    visited = [[False] * width for _ in range(height)]
    stack = []

    def seed(x, y):
        if not visited[y][x] and scene[y][x] not in blocking_ids:
            visited[y][x] = True
            stack.append((x, y))

    # Literal grid border: ceiling, floor, and the left/right columns.
    for x in range(width):
        seed(x, 0)
        seed(x, height - 1)
    for y in range(height):
        seed(0, y)
        seed(width - 1, y)

    # Openings onto the off-screen void: any open tile next to null padding is also an
    # entrance (e.g. an open ceiling sitting under padding rows, or padding along a side).
    if void_ids:
        for y in range(height):
            for x in range(width):
                if scene[y][x] in void_ids:
                    for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                        if 0 <= nx < width and 0 <= ny < height:
                            seed(nx, ny)

    count = 0
    while stack:
        x, y = stack.pop()
        count += 1
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < width and 0 <= ny < height and not visited[ny][nx]                     and scene[ny][nx] not in blocking_ids:
                visited[ny][nx] = True
                stack.append((nx, ny))
    return count


# Most fundamental reason first, like create_megaman_json_data.py.
FILTER_REASONS = ("not_traversable", "insufficient_playable_area", "mostly_solid",
                  "low_content")


def detect_wall_ids(tileset_path, tile_to_id):
    # What the fill can't get through. Platforms are out: you can stand on a
    # semisolid or jump up through it. Read from tags so another tileset works.
    with open(tileset_path, encoding="utf-8") as f:
        tiles = json.load(f)["tiles"]
    return {tile_to_id[ch] for ch, tags in tiles.items()
            if ch in tile_to_id and "solid" in tags
            and "platform" not in tags and "passable" not in tags}


def detect_bulk_ids(tileset_path, tile_to_id):
    # What --max_solid_pct counts: terrain you can't see past. Platforms are in
    # here even though you can pass them -- a window that is nearly all
    # semisolid slab is as empty of interest as one that is nearly all ground.
    with open(tileset_path, encoding="utf-8") as f:
        tiles = json.load(f)["tiles"]
    return {tile_to_id[ch] for ch, tags in tiles.items()
            if ch in tile_to_id and ("solid" in tags or "platform" in tags)}


def scene_filter_reasons(scene, active, wall_ids, bulk_ids, void_ids, empty_id,
                         extra_id, min_tiles, min_playable, max_solid):
    """Every reason to cut this window, in FILTER_REASONS order. An empty list
    means keep it. `active` is the subset of FILTER_REASONS to check."""
    reasons = []
    cells = len(scene) * len(scene[0]) if scene else 0

    if "insufficient_playable_area" in active and min_playable > 0:
        # Padding blocks the fill, but is also a way in from off the level
        if border_flood_fill_count(scene, wall_ids | void_ids, void_ids) < min_playable:
            reasons.append("insufficient_playable_area")
    if "mostly_solid" in active and max_solid is not None and cells:
        # Share of the whole window, so half sky and half rock doesn't count
        bulk = sum(1 for row in scene for tid in row if tid in bulk_ids)
        if bulk >= (max_solid / 100.0) * cells:
            reasons.append("mostly_solid")
    if "low_content" in active and count_non_air_tiles(scene, empty_id, extra_id) < min_tiles:
        reasons.append("low_content")
    return reasons


# ---------------------------------------------------------------------------
# A* traversability (--no_traversable_filter)
# ---------------------------------------------------------------------------

def _astar_module():
    # astar/ isn't a package. Imported here, not at module scope: the rest of this
    # file is stdlib only.
    astar_dir = str(paths.repo_path("astar"))
    if astar_dir not in sys.path:
        sys.path.insert(0, astar_dir)
    import astar_traversability_check
    return astar_traversability_check


def load_tile_descriptors(path):
    """Char -> its tag set, which the A* code reads to decide what a tile does."""
    with open(path, encoding="utf-8") as f:
        return {ch: set(tags) for ch, tags in json.load(f)["tiles"].items()}


def chars_by_id(tile_to_id):
    """tile_to_id inverted; A* indexes by id."""
    chars = [None] * len(tile_to_id)
    for ch, tid in tile_to_id.items():
        chars[tid] = ch
    return chars


def window_traversable(record):
    """True when the level's path crosses the window, or the window was beaten alone."""
    return bool(record["on_level_path"] or record["scene_traversable"])


def scene_only_traversability(reached):
    """The same record for a window with no level path to check against."""
    return {"level_traversable": None, "on_level_path": False,
            "scene_traversable": reached, "level_path": []}


def annotate_level_path(rows, windows, tile_to_id, extra_id, empty_char, id_to_char,
                        tile_descriptors, budget):
    """Search the level once. One record per window: whether the level was beaten,
    whether the path crosses it, and the path cells as [x, y] in window coordinates.
    scene_astar fills scene_traversable in later."""
    # Padded and cropped like the windows (_pad_rows), so columns line up
    width = max((len(r) for r in rows), default=0)
    padded = _pad_rows(rows, width, empty_char)[:WINDOW_H]
    level = [[tile_to_id.get(ch, extra_id) for ch in row] for row in padded]
    beaten, path = _astar_module().mm2_level_path(level, id_to_char, tile_descriptors,
                                                 budget)
    records = []
    for _x, _scene, cols in windows:
        at = {c: i for i, c in enumerate(cols)}
        cells = [[at[x], y] for x, y in path if x in at]
        records.append({"level_traversable": beaten,
                        "on_level_path": bool(cells),
                        "scene_traversable": None,
                        "level_path": cells})
    return records


def scene_astar(scenes, id_to_char, tile_descriptors, budget):
    """Whether each scene is beatable alone, for the windows a level path missed."""
    evaluate = _astar_module().evaluate
    return [evaluate("MM2", scene, id_to_char, tile_descriptors, budget, False)[0]
            for scene in scenes]


def parse_source_file(file_path):
    """
    Split a file into per-level row lists keyed by their "(source_num)" header,
    discarding the {{{ / }}} separator lines. Files with no headers are returned
    as a single "source_0" level.
    """
    text = Path(file_path).read_text(encoding="utf-8")
    lines = text.splitlines()

    levels = {}
    current_source = None
    current_rows = []

    for line in lines:
        cleaned_line = line.strip()

        # Skip pure structural markers or blank separator lines
        if not cleaned_line or cleaned_line.startswith("{{{") or cleaned_line.startswith("}}}"):
            continue

        # Match a "(source_num)" header, capturing the id and anything that
        # follows it on the same line.
        match = re.match(r'^\s*\(([^)]*)\)(.*)', line)

        if match:
            # Flush the previous level before starting a new one.
            if current_source and current_rows:
                levels[current_source] = current_rows

            source_num = match.group(1)
            current_source = f"source_{source_num}"

            # Keep any map data that trails the header on the same line.
            map_part = match.group(2)
            if map_part.strip():
                current_rows = [map_part]
            else:
                current_rows = []
        else:
            # Another row of the current level.
            if current_source is not None:
                current_rows.append(line)

    # Flush the last level at EOF.
    if current_source and current_rows:
        levels[current_source] = current_rows

    # No "(source_num)" headers anywhere: treat the whole file as one level.
    if not levels and lines:
        levels["source_0"] = lines

    return levels


def check_unmapped_chars(rows, tile_to_id, extra_tile):
    """
    Count how many characters in rows aren't real keys in the tileset.
    A high ratio almost always means the wrong --tileset was passed for this input
    """
    total = 0
    unmapped = 0
    unmapped_chars = set()
    for row in rows:
        for ch in row:
            total += 1
            if ch not in tile_to_id:
                unmapped += 1
                unmapped_chars.add(ch)
    return total, unmapped, unmapped_chars


def collect_input_files(input_path):
    p = Path(input_path)
    if p.is_dir():
        files = sorted(p.glob("*.txt"))
        if not files:
            sys.exit(f"ERROR: No .txt files found in folder {input_path}")
        return files
    if p.is_file():
        return [p]
    sys.exit(f"ERROR: Input path not found: {input_path}")


def load_level_metadata(metadata_arg, input_path):
    """Load the metadata map (ascii stem -> fields) from --metadata, or a
    metadata.json next to the input. Returns {} if there's none."""
    if metadata_arg:
        path = Path(metadata_arg)
        if not path.is_file():
            sys.exit(f"ERROR: Metadata file not found at {metadata_arg}")
    else:
        p = Path(input_path)
        folder = p if p.is_dir() else p.parent
        path = folder / "metadata.json"
        if not path.is_file():
            return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        sys.exit(f"ERROR: Could not read metadata file {path}: {e}")
    print(f"Loaded metadata for {len(data)} level(s) from {path}")
    return data


def detect_empty_char(tileset_path):
    # Prefer a literal space if the tileset defines one, otherwise fall back
    # to '-' (the VGLC empty-tile glyph).
    with open(tileset_path, encoding="utf-8") as f:
        tiles = json.load(f)["tiles"]
    return " " if " " in tiles else "-"


def detect_goal_chars(tileset_path):
    # Characters the tileset tags as the level goal/flagpole. Falls back to the
    # native MM2 glyph 'G' when the tileset carries no goal tag (e.g. the
    # smb/extended tilesets), so goal stripping still works on raw MM2 input.
    with open(tileset_path, encoding="utf-8") as f:
        tiles = json.load(f)["tiles"]
    goal = {ch for ch, tags in tiles.items() if "goal" in tags or "flagpole" in tags}
    return goal or {"G"}


def load_repo_module(filename, module_name):
    """Import a repo-root helper script by path. The ASCII converter, the
    deterministic captioner and the tokenizer live at the repo root rather than in
    this package, so the build reaches them here instead of as package imports."""
    import importlib.util
    path = str(paths.repo_path(filename))
    if not os.path.isfile(path):
        sys.exit(f"ERROR: Required module missing from {path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Level-image sampling (--with_images)
#
# The export renders each level to a PNG in a sibling "images/" folder with the
# same stem as the ascii .txt. Toost renders at 16 px/tile, bottom-left aligned,
# so a tile window cuts straight out of the PNG.
# ---------------------------------------------------------------------------

def _load_pil():
    try:
        from PIL import Image
    except ImportError:
        sys.exit(
            "ERROR: --with_images requires Pillow. Install it with:\n"
            "    pip install Pillow"
        )
    return Image


class ImageLocator:
    """Find the rendered PNG for a level, given the ascii input file and the
    level's stem. Checks the conventional 'images/' folders first, then falls
    back to a one-time recursive scan of the machine (cached) when allowed."""

    def __init__(self, explicit_dir=None, deep_search=True, search_root=None):
        self.explicit_dir = Path(explicit_dir) if explicit_dir else None
        self.deep_search = deep_search
        self.search_root = Path(search_root) if search_root else None
        self._index = None  # lowercase filename -> Path, built lazily on first miss

    def _candidate_dirs(self, input_file):
        p = Path(input_file).resolve()
        dirs = []
        if self.explicit_dir:
            dirs.append(self.explicit_dir)
        # The export layout puts images one folder out from ascii/, but also
        # try a few nearby spots so loose folder structures still resolve.
        dirs.append(p.parent.parent / "images")  # .../<export>/images  (canonical)
        dirs.append(p.parent / "images")
        dirs.append(p.parent.parent.parent / "images")
        dirs.append(p.parent)                     # alongside the ascii file
        return dirs

    def _build_index(self, input_file):
        if self._index is not None:
            return self._index
        root = self.search_root
        if root is None:
            root = Path(Path(input_file).resolve().anchor or Path.home())
        print(f"  [image-search] No image in the usual spots; indexing PNGs under "
              f"{root} (one-time, may be slow)...")
        index = {}
        for dirpath, _dirnames, filenames in os.walk(root):
            for fn in filenames:
                if fn.lower().endswith(".png"):
                    # First match wins; don't clobber an earlier (shallower) hit.
                    index.setdefault(fn.lower(), Path(dirpath) / fn)
        self._index = index
        print(f"  [image-search] Indexed {len(index)} PNG file(s).")
        return index

    def find(self, input_file, stem):
        fname = f"{stem}.png"
        for d in self._candidate_dirs(input_file):
            cand = d / fname
            if cand.is_file():
                return cand
        if self.deep_search:
            return self._build_index(input_file).get(fname.lower())
        return None


def crop_image_window(Image, img, x_tile, ppt, fill=(0, 0, 0), blanked=()):
    """Cut a WINDOW_W x WINDOW_H tile region (at `ppt` pixels/tile) out of the
    level image, bottom-aligned to match the tile sample, starting at column
    `x_tile`. Regions past the image edge are padded with `fill` so the crop is
    always exactly the window size. Anything in `blanked` is painted back to sky."""
    img = img.convert("RGB")
    img_w, img_h = img.size
    box_w, box_h = WINDOW_W * ppt, WINDOW_H * ppt

    left = x_tile * ppt
    top = img_h - box_h  # bottom-aligned: the ground sits on the bottom rows

    canvas = Image.new("RGB", (box_w, box_h), fill)
    sl, st = max(0, left), max(0, top)
    sr, sb = min(img_w, left + box_w), min(img_h, top + box_h)
    if sr > sl and sb > st:
        region = img.crop((sl, st, sr, sb))
        canvas.paste(region, (sl - left, st - top))
    for rect in blanked:
        x0 = (rect["x"] - x_tile) * ppt
        x1 = x0 + rect["w"] * ppt
        if x1 <= 0 or x0 >= box_w:
            continue
        canvas.paste(MM2_SKY, (max(0, x0), rect["r0"] * ppt,
                               min(box_w, x1), (rect["r1"] + 1) * ppt))
    return canvas


def _safe_filename(name):
    return re.sub(r'[^A-Za-z0-9._-]', '_', name)


def build_sample_entry(sample_name, x, scene, with_images, Image, level_img, ppt,
                       image_out_dir, file_stem, meta=None, blanked=()):
    """Make a dataset entry for one window, cropping its image slice when
    --with_images is on. Returns (entry, saved_image); `meta` goes between the
    name and the scene."""
    entry = {"name": sample_name}
    if meta:
        entry.update(meta)
    entry["scene"] = scene
    if not with_images:
        return entry, False
    if level_img is not None and x is not None:
        crop = crop_image_window(Image, level_img, x, ppt, blanked=blanked)
        # Prefix the crop with the level name so images never collide.
        if sample_name.startswith(f"{file_stem}_") or sample_name.startswith(f"{file_stem}/"):
            img_stem = sample_name
        else:
            img_stem = f"{file_stem}_{sample_name}"
        crop_path = image_out_dir / f"{_safe_filename(img_stem)}.png"
        crop.save(crop_path)
        # Store the exact (absolute) path so the dataset opens from any cwd.
        entry["image"] = str(crop_path.resolve())
        return entry, True
    entry["image"] = None
    return entry, False


def main_build(argv=None):
    # The window dimensions are read as module globals throughout; declare them
    # global up front so --window_h/--window_w can push the requested sizes back.
    global WINDOW_H, WINDOW_W

    parser = argparse.ArgumentParser(description="Build dataset from custom tagged text files.")
    parser.add_argument("--input", required=True, help="Path to a .txt file or a folder of .txt files.")
    parser.add_argument("--output_folder", required=True, help="Output JSON filename.")
    parser.add_argument("--tileset", default=str(paths.MM2_TILESET_PATH),
                        help="Path to tileset JSON. Default: the bundled MM2 tileset "
                             "(Game_MM2/mm2_tileset_we.json).")
    convert_group = parser.add_mutually_exclusive_group()
    convert_group.add_argument("--convert_to_vglc", action="store_true",
                               help="Convert layout to VGLC structure (ascii_to_vglc.py).")
    parser.add_argument("--window_h", type=int, default=WINDOW_H,
                        help=f"Window height in tiles. Default: {WINDOW_H}.")
    parser.add_argument("--window_w", type=int, default=WINDOW_W,
                        help=f"Window width in tiles. Default: {WINDOW_W}.")
    parser.add_argument("--sliding_window", action="store_true",
                        help="Collect every window position as a separate sample instead of keeping only the best window.")
    parser.add_argument("--stride", type=int, default=None,
                        help="Step size (in tiles) between windows when --sliding_window is active. Default: the window width (no overlap).")
    parser.add_argument("--strip_goal", action=argparse.BooleanOptionalAction, default=True,
                        help="Replace the goal/flagpole tiles with air. On by "
                             "default: the goal belongs to the level, not to a 20 "
                             "wide slice of it, and ascii-to-json puts one back. "
                             "Pass --no-strip_goal to leave them in.")
    parser.add_argument("--max_samples", type=int, default=None, metavar="N",
                        help="Stop once the dataset holds N samples, however many "
                             "levels that takes. The last level is cut off partway "
                             "if it would go over. Default: no cap.")
    parser.add_argument("--min_tiles_pct", type=float, default=7.0,
                        help="Drop samples where non-air tiles (sky and unknown "
                             "tiles don't count) make up less than this percent of "
                             "the window. Default: 7 (i.e. 7%%).")
    parser.add_argument("--filters", nargs="+", default=list(FILTER_REASONS),
                        choices=list(FILTER_REASONS) + ["none"],
                        help="Which filters to run. Default: all of them. Pass "
                             "'none' to keep every window.")
    parser.add_argument("--max_solid_pct", type=float, default=90.0,
                        help="Filter windows that are this percent solid wall or "
                             "more. Default: 90.")
    parser.add_argument("--min_playable_tiles", type=int, default=10,
                        help="Filter windows where a fill from the border reaches "
                             "fewer open tiles than this, which catches sealed-in "
                             "scenes. 0 disables the check. Default: 10.")
    # The A* filter is one of --filters; this is the short way to drop it
    parser.add_argument("--no_traversable_filter", dest="traversable_only",
                        action="store_false", default=True,
                        help="Don't filter out windows A* can't get through. The "
                             "filter is on by default.")
    parser.add_argument("--budget", type=int, default=100000,
                        help="A* state-expansion budget for a single window. "
                             "Default: 100000.")
    parser.add_argument("--level_budget", type=int, default=300000,
                        help="A* budget for the one search across the whole level. "
                             "Windows its solution path crosses are kept without a "
                             "search of their own. Default: 300000.")
    parser.add_argument("--filtered_output", default=None,
                        help="Where to write a second dataset holding the samples "
                             "the filters rejected. Default: '<output>-filtered.json'. "
                             "Pass --no_filtered to skip writing it.")
    parser.add_argument("--no_filtered", action="store_true",
                        help="Don't write the filtered dataset.")
    parser.add_argument("--allow_sliced_objects", action="store_true",
                        help="Keep window positions that cut an object in half. Off "
                             "by default, since those samples teach the model that "
                             "half a Saw is valid level content.")
    parser.add_argument("--slice_policy", choices=["skip", "expand", "carve"], default=None,
                        help="What to do with a window that would cut an object. 'carve' "
                             "(the default) widens the window until the object is whole, "
                             "then drops redundant columns (ones inside a run of three "
                             "identical columns) to get back to --window_w, dropping the "
                             "window only when there aren't enough to spare. 'skip' drops "
                             "the position outright and relies on the other windows "
                             "covering the level. 'expand' widens without trimming back, "
                             "which leaves that scene wider than --window_w.")
    parser.add_argument("--with_images", action="store_true",
                        help="For every tile sample, also crop the matching "
                             f"{WINDOW_W}x{WINDOW_H}-tile region out of the level's "
                             "rendered PNG and save it next to the dataset. The PNG "
                             "is the one produced by the .bcd export (same stem as "
                             "the ascii file, in a sibling 'images/' folder). This is necessary for use with VLMs.")
    parser.add_argument("--image_dir", default=None,
                        help="Explicit folder to look in for level PNGs (checked "
                             "before the conventional 'images/' locations).")
    parser.add_argument("--image_output_dir", default=None,
                        help="Where to write the cropped sample PNGs when "
                             "--with_images is set. Default: '<output>_images/'.")
    parser.add_argument("--no_image_search", action="store_true",
                        help="Disable the slow machine-wide PNG search fallback; "
                             "only look in the conventional 'images/' folders.")
    parser.add_argument("--image_search_root", default=None,
                        help="Root directory for the machine-wide PNG search "
                             "fallback. Default: the input drive.")
    parser.add_argument("--metadata", default=None,
                        help="Path to the per-level metadata JSON produced by "
                             "'mm2pipeline_data.ascii to-ascii' (keyed by ascii file "
                             "stem, with level_name/difficulty/gamestyle/theme/"
                             "tags). Each sample from a level is tagged with its "
                             "metadata. If omitted, a 'metadata.json' sitting in "
                             "the input folder (or next to a single input file) is "
                             "picked up automatically.")
    parser.add_argument("--captions", action="store_true",
                        help="Write a rule-based caption to the 'caption' field: the "
                             "floor, the shapes built on it, and per-tile counts.")
    parser.add_argument("--caption_metadata", action="store_true",
                        help="Prepend the level's style, theme, difficulty and tags. "
                             "None of it shows up in the tiles.")
    parser.add_argument("--build_tokenizer", action="store_true",
                        help="After captioning, build the caption tokenizer vocabulary "
                             "from the dataset and save it as a .pkl. Requires --captions.")
    parser.add_argument("--tokenizer_output", default=None,
                        help="Where to write the tokenizer .pkl when --build_tokenizer "
                             "is set. Default: '<output>_tokenizer.pkl'.")
    args = parser.parse_args(argv)

    # Push the requested sizes into the module globals before any extraction.
    WINDOW_H = args.window_h
    WINDOW_W = args.window_w
    # Default stride is the window width (no overlap), tracking --window_w.
    stride = args.stride if args.stride is not None else WINDOW_W
    # Convert the percentage threshold into a tile count against the actual window size.
    min_tiles = math.ceil((args.min_tiles_pct / 100.0) * WINDOW_H * WINDOW_W)

    # The image crop is one contiguous strip of the level, which a widened or carved
    # window isn't, so pictures quietly pin the policy back to 'skip'.
    if args.slice_policy is None:
        args.slice_policy = "skip" if args.with_images else "carve"
    elif args.with_images and args.slice_policy != "skip":
        parser.error("--with_images needs --slice_policy skip: the image crop is one "
                     "contiguous strip of the level, which a widened or carved window "
                     "no longer is.")

    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max_samples must be at least 1.")

    if args.with_images and args.convert_to_vglc:
        parser.error("--with_images cannot be combined with --convert_to_vglc: "
                     "the rendered PNGs match the native MM2 grid, not the "
                     "converted tile layout.")

    if args.captions and args.convert_to_vglc:
        parser.error("--captions cannot be combined with --convert_to_vglc: captions "
                     "are read against the native MM2 tile ids, not the VGLC layout.")
    if args.build_tokenizer and not args.captions:
        parser.error("--build_tokenizer needs --captions: the tokenizer vocabulary is "
                     "built from the captions this step writes.")

    tileset_path = args.tileset
    tile_to_id, extra_tile = load_tileset(tileset_path)

    default_empty_char = detect_empty_char(tileset_path)
    goal_chars = detect_goal_chars(tileset_path) if args.strip_goal else set()

    converter_mod = None
    if args.convert_to_vglc:
        converter_mod = load_repo_module("ascii_to_vglc.py", "ascii_to_vglc")

    keep_dropped = not args.no_filtered
    wall_ids = detect_wall_ids(tileset_path, tile_to_id)
    bulk_ids = detect_bulk_ids(tileset_path, tile_to_id)
    active_filters = set() if "none" in args.filters else set(args.filters)
    if not args.traversable_only:
        active_filters.discard("not_traversable")
    astar_active = "not_traversable" in active_filters
    # A* reads chars and tags, not ids: both sides of the tileset
    id_to_char = chars_by_id(tile_to_id) if astar_active else None
    tile_descriptors = load_tile_descriptors(tileset_path) if astar_active else None

    # --with_images setup: locate the rendered PNGs and a place to write crops.
    Image = None
    locator = None
    image_out_dir = None
    dropped_image_out_dir = None
    images_saved = 0
    dropped_images_saved = 0
    images_missing = 0
    if args.with_images:
        Image = _load_pil()
        locator = ImageLocator(
            explicit_dir=args.image_dir,
            deep_search=not args.no_image_search,
            search_root=args.image_search_root,
        )
        if args.image_output_dir:
            image_out_dir = Path(args.image_output_dir)
        else:
            out = Path(args.output_folder)
            image_out_dir = out.parent / f"{out.stem}_images"
        image_out_dir.mkdir(parents=True, exist_ok=True)
        # Crops for the dropped dataset go in a parallel sibling folder so they
        # never get mixed in with the real samples.
        if keep_dropped:
            dropped_image_out_dir = image_out_dir.parent / f"{image_out_dir.name}_filtered"
            dropped_image_out_dir.mkdir(parents=True, exist_ok=True)

    input_files = collect_input_files(args.input)
    level_metadata = load_level_metadata(args.metadata, args.input)
    dataset = []
    dataset_dropped = []     # samples the filters rejected, kept for inspection
    reason_counts = {r: 0 for r in FILTER_REASONS}
    processed = 0
    skipped = 0
    dropped_min_samples = 0  # samples the filters set aside
    windows_sliced = 0       # positions skipped to keep objects whole
    windows_carved = 0       # positions widened then trimmed back by dropping spare columns
    objects_cropped = 0      # half-objects wiped by the level's vertical crop
    levels_without_boxes = 0  # levels whose metadata has no boxes yet
    levels_beaten = 0        # levels A* crossed, or reached a warp in
    windows_on_path = 0      # windows the level path crossed, so they skipped a search

    def cap_reached():
        return args.max_samples is not None and len(dataset) >= args.max_samples

    for input_file in input_files:
        if cap_reached():
            break
        raw_levels = parse_source_file(input_file)
        file_stem = input_file.stem
        file_meta = level_metadata.get(file_stem)

        # Older sidecars have no boxes, so those levels keep the old behaviour.
        if args.allow_sliced_objects:
            protected_boxes = []
        else:
            protected_boxes = (file_meta or {}).get("indivisible_objects")
            if protected_boxes is None:
                protected_boxes = []
                if not levels_without_boxes:
                    # The tally at the end is easy to scroll past, and a stale
                    # sidecar means the guard isn't running at all.
                    print(f"[WARNING] {input_file.name} has no 'indivisible_objects' "
                          "in its metadata -- nothing stops a window cutting an "
                          "object in half. Re-run 'json-to-ascii' to refresh it.")
                levels_without_boxes += 1

        print(f"Parsing content from {input_file}...")

        for name, rows in raw_levels.items():
            if cap_reached():
                break
            # Prefix with the source filename so names stay unique across files
            full_name = f"{file_stem}/{name}" if len(input_files) > 1 else name
            try:
                level_img = None    # the level's rendered PNG, if we found one
                ppt = None          # pixels per tile in that PNG
                blanked = []        # half-objects the height crop wiped
                if converter_mod is not None:
                    rows = converter_mod.convert_level(rows)
                    empty_char = " "
                else:
                    rows = [r.rstrip('\r\n') for r in rows]
                    # The original (pre-crop) row count maps 1:1 to the image's
                    # tile rows, so it sets the pixels-per-tile scale.
                    orig_row_count = len(rows)
                    while rows and not rows[0].strip():
                        rows.pop(0)
                    if len(rows) > WINDOW_H:
                        # Bottom rows: any other band cuts the floor off
                        rows = rows[-WINDOW_H:]
                    empty_char = default_empty_char
                    # That crop cuts across the level, so it can halve an object
                    # just like a window edge does.
                    top_cut = orig_row_count - len(rows)
                    if protected_boxes and top_cut:
                        rows, blanked = erase_cropped_remnants(
                            rows, protected_boxes, top_cut, empty_char)
                        objects_cropped += len(blanked)

                    if args.with_images:
                        # PNG shares the ascii stem; fall back to the source name.
                        img_path = locator.find(input_file, file_stem)
                        if not img_path and name != file_stem:
                            img_path = locator.find(input_file, name)
                        if img_path and orig_row_count > 0:
                            level_img = Image.open(img_path)
                            ppt = max(1, round(level_img.size[1] / orig_row_count))
                        else:
                            images_missing += 1
                            print(f"  [no-image] {full_name}: no level image found "
                                  f"on this machine; sample(s) kept without an image crop.")

                # Wipe the goal to air (after conversion, so glyphs match `rows`).
                if goal_chars:
                    table = str.maketrans({g: empty_char for g in goal_chars})
                    rows = [r.translate(table) for r in rows]

                total_chars, unmapped_chars_count, unmapped_chars = check_unmapped_chars(rows, tile_to_id, extra_tile)
                if total_chars and unmapped_chars_count / total_chars > 0.2:
                    print(
                        f"  [WARNING] {full_name}: {unmapped_chars_count}/{total_chars} chars "
                        f"({unmapped_chars_count / total_chars:.0%}) not found in "
                        f"'{os.path.basename(tileset_path)}' and will collapse to the unknown tile. "
                        f"Unmapped chars: {' '.join(repr(c) for c in sorted(unmapped_chars))}. "
                        f"You are probably using the wrong --tileset for this input."
                    )

                # Ids that count as "air" for the min-tile filter: sky (empty)
                # and the unknown/padding tile.
                empty_id = tile_to_id.get(empty_char, 0)
                extra_id = tile_to_id.get(extra_tile, 0)

                # (sample_name, x, scene); x is the left-edge column for cropping.
                samples = []
                dropped_samples = []
                if args.sliding_window:
                    windows, sliced, carved = extract_all_windows(
                        rows, tile_to_id, extra_tile=extra_tile, stride=stride,
                        empty_char=empty_char, protected_boxes=protected_boxes,
                        slice_policy=args.slice_policy)
                    windows_sliced += sliced
                    windows_carved += carved
                    if not windows:
                        print(f"  [SKIP] {full_name} (empty)")
                        skipped += 1
                        if level_img is not None:
                            level_img.close()
                        continue
                    # One search for the level, then one per window it missed
                    if astar_active:
                        trav = annotate_level_path(
                            rows, windows, tile_to_id, extra_id, empty_char,
                            id_to_char, tile_descriptors, args.level_budget)
                        levels_beaten += int(trav[0]["level_traversable"])
                        off_path = [i for i, r in enumerate(trav)
                                    if not r["on_level_path"]]
                        for i, ok in zip(off_path, scene_astar(
                                [windows[i][1] for i in off_path], id_to_char,
                                tile_descriptors, args.budget)):
                            trav[i]["scene_traversable"] = ok
                        windows_on_path += len(windows) - len(off_path)
                    else:
                        trav = [None] * len(windows)
                    # Split the windows: no filter reasons -> keep, otherwise set
                    # aside with the reasons for the filtered dataset.
                    kept = []
                    dropped_windows = []
                    for (x, scene, _cols), path_info in zip(windows, trav):
                        reasons = scene_filter_reasons(
                            scene, active_filters, wall_ids, bulk_ids, {extra_id}, empty_id, extra_id,
                            min_tiles, args.min_playable_tiles, args.max_solid_pct)
                        # not_traversable is the most fundamental reason: it leads
                        if path_info is not None and not window_traversable(path_info):
                            reasons.insert(0, "not_traversable")
                        if reasons:
                            dropped_windows.append((x, scene, reasons, path_info))
                            # A window can trip several, so these sum higher
                            for r in reasons:
                                reason_counts[r] += 1
                        else:
                            kept.append((x, scene, path_info))
                    dropped_min_samples += len(dropped_windows)
                    # Numbered on their own, so these don't match the dataset's
                    dropped_samples = [(f"{full_name}_{i}", x, scene, r, p) for i, (x, scene, r, p) in enumerate(dropped_windows)]
                    samples = [(f"{full_name}_{i}", x, scene, p) for i, (x, scene, p) in enumerate(kept)]
                    suffix = f", {len(dropped_windows)} filtered" if dropped_windows else ""
                    print(f"  [OK] {full_name} ({len(samples)} windows{suffix})")
                else:
                    scene, best_x = extract_best_window(rows, tile_to_id, extra_tile=extra_tile, empty_char=empty_char)
                    if scene is None:
                        print(f"  [SKIP] {full_name} (empty)")
                        skipped += 1
                        if level_img is not None:
                            level_img.close()
                        continue
                    reasons = scene_filter_reasons(
                        scene, active_filters, wall_ids, bulk_ids, {extra_id}, empty_id, extra_id,
                        min_tiles, args.min_playable_tiles, args.max_solid_pct)
                    # One window only, so no level path to check it against
                    path_info = None
                    if astar_active:
                        path_info = scene_only_traversability(scene_astar(
                            [scene], id_to_char, tile_descriptors, args.budget)[0])
                        if not window_traversable(path_info):
                            reasons.insert(0, "not_traversable")
                    if reasons:
                        print(f"  [OK] {full_name} (filtered: {', '.join(reasons)})")
                        dropped_min_samples += 1
                        for r in reasons:
                            reason_counts[r] += 1
                        dropped_samples = [(full_name, best_x, scene, reasons, path_info)]
                    else:
                        samples = [(full_name, best_x, scene, path_info)]
                        print(f"  [OK] {full_name}")

                if args.max_samples is not None:
                    samples = samples[:args.max_samples - len(dataset)]

                for sample_name, x, scene, path_info in samples:
                    entry, saved = build_sample_entry(
                        sample_name, x, scene, args.with_images, Image,
                        level_img, ppt, image_out_dir, file_stem, meta=file_meta,
                        blanked=blanked)
                    if saved:
                        images_saved += 1
                    if path_info is not None:
                        # level_path rides along so a viewer need not search again
                        entry["traversability"] = path_info
                        entry["traversable"] = window_traversable(path_info)
                    dataset.append(entry)

                if keep_dropped:
                    for sample_name, x, scene, reasons, path_info in dropped_samples:
                        entry, saved = build_sample_entry(
                            sample_name, x, scene, args.with_images, Image,
                            level_img, ppt, dropped_image_out_dir, file_stem,
                            meta=file_meta, blanked=blanked)
                        if saved:
                            dropped_images_saved += 1
                        entry["filter_reasons"] = reasons
                        if path_info is not None:
                            entry["traversability"] = path_info
                            entry["traversable"] = window_traversable(path_info)
                        dataset_dropped.append(entry)

                processed += len(samples)
                if level_img is not None:
                    level_img.close()

            except Exception as e:
                print(f"  [ERROR] Failed processing {full_name}: {e}")
                skipped += 1

    # Save output dataset
    output_file = Path(args.output_folder)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)

    # Deterministic captions are cheap, so fold them straight into the dataset we
    # just wrote instead of leaving it for a second pass: the standalone captioner
    # rewrites output_file in place, adding a "caption" to every sample. The dropped
    # dataset is left alone -- it exists only for inspection.
    if args.captions:
        captioner = load_repo_module(os.path.join("Game_MM2", "MarioMaker_create_ascii_captions.py"),
                                     "MarioMaker_create_ascii_captions")
        captioner.generate_captions(str(output_file), tileset_path, str(output_file),
                                    include_metadata=args.caption_metadata)

    # Save the companion "dropped" dataset of below-min_tiles_pct samples.
    dropped_file = None
    if keep_dropped and dataset_dropped:
        if args.filtered_output:
            dropped_file = Path(args.filtered_output)
        else:
            dropped_file = output_file.parent / f"{output_file.stem}-filtered{output_file.suffix}"
        dropped_file.parent.mkdir(parents=True, exist_ok=True)
        with open(dropped_file, "w", encoding="utf-8") as f:
            json.dump(dataset_dropped, f, indent=2)

    print(f"\nCompleted! Packaged {processed} items into {output_file} ({skipped} skipped).")
    if args.max_samples is not None:
        if cap_reached():
            print(f"Stopped at the --max_samples cap of {args.max_samples}.")
        else:
            print(f"Ran out of levels before the --max_samples cap of {args.max_samples}.")
    if dropped_min_samples:
        tally = ", ".join(f"{r}={reason_counts[r]}" for r in FILTER_REASONS)
        print(f"Filtered {dropped_min_samples} sample(s) ({tally}).")
    if windows_carved:
        print(f"Carved {windows_carved} window(s) back to {WINDOW_W} wide by dropping "
              f"redundant columns, keeping content that would otherwise have been dropped.")
    if windows_sliced:
        print(f"Dropped {windows_sliced} sample(s): the window cut an object and "
              f"{'there were too few spare columns to carve it back' if args.slice_policy == 'carve' else 'the position was skipped'}.")
    # Best-window mode searches no levels, nothing to report
    if astar_active and args.sliding_window:
        print(f"A* got across or to a warp in {levels_beaten} level(s); "
              f"{windows_on_path} window(s) sat on a level's solution path and were "
              f"kept without their own search.")
    if objects_cropped:
        print(f"Erased {objects_cropped} object(s) the level's height crop cut in half.")
    if levels_without_boxes:
        print(f"{levels_without_boxes} level(s) had no object boxes and went unchecked; "
              f"re-run 'json-to-ascii' to refresh the metadata.")
    if dropped_file:
        print(f"Filtered dataset: {len(dataset_dropped)} sample(s) written to {dropped_file}.")
    if args.with_images:
        print(f"Image crops: {images_saved} saved to {image_out_dir} "
              f"({images_missing} level(s) had no image on this machine).")
        if keep_dropped:
            print(f"Filtered image crops: {dropped_images_saved} saved to {dropped_image_out_dir}.")

    # Build the caption tokenizer from what we just captioned, so a captioned
    # dataset and its vocabulary come out of a single build.
    if args.build_tokenizer:
        tokenizer_path = (Path(args.tokenizer_output) if args.tokenizer_output
                          else output_file.with_name(f"{output_file.stem}_tokenizer.pkl"))
        tokenizer = load_repo_module("tokenizer.py", "tokenizer").Tokenizer()
        tokenizer.build_vocab(str(output_file))
        tokenizer.save(str(tokenizer_path))
        print(f"Saved caption tokenizer -> {tokenizer_path}")

# num_tiles = 138 for mm2_tileset_full
# num_tiles = 68 for mm2_tileset_we


# ===========================================================================
# split
# ===========================================================================

def main_split(argv=None):
    parser = argparse.ArgumentParser(description="Split a Mario Maker dataset into train/val/test sets.")
    parser.add_argument("--input", type=str, required=True, help="Path to dataset JSON file")
    parser.add_argument("--train_pct", type=float, default=0.8)
    parser.add_argument("--val_pct", type=float, default=0.1)
    parser.add_argument("--test_pct", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    if abs(args.train_pct + args.val_pct + args.test_pct - 1.0) > 1e-6:
        raise ValueError("Train/val/test percentages must sum to 1.0")

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    random.seed(args.seed)
    random.shuffle(data)

    n = len(data)
    # Round (not truncate) so val/test aren't zeroed on small datasets, and give
    # each non-zero split at least one sample, borrowing from the largest.
    n_val = max(1, round(args.val_pct * n)) if args.val_pct > 0 and n > 0 else 0
    n_test = max(1, round(args.test_pct * n)) if args.test_pct > 0 and n > 0 else 0
    n_train = n - n_val - n_test
    while n_train < 1 and (n_val > 0 or n_test > 0) and n > 0:
        if n_val >= n_test and n_val > 0:
            n_val -= 1
        elif n_test > 0:
            n_test -= 1
        n_train = n - n_val - n_test

    train_data = data[:n_train]
    val_data = data[n_train:n_train + n_val]
    test_data = data[n_train + n_val:]

    base, ext = os.path.splitext(args.input)
    splits = {
        f"{base}-train{ext}": train_data,
        f"{base}-validate{ext}": val_data,
        f"{base}-test{ext}": test_data,
    }

    for path, split in splits.items():
        with open(path, "w", encoding="utf-8") as f:
            json.dump(split, f, indent=2)
        print(f"Saved {len(split)} samples -> {path}")


# ===========================================================================
# check
# ===========================================================================

def _edges_touched(r0, c0, r1, c1, h, w):
    """Which scene edges a blob is flush against, like 'left+top'."""
    names = []
    if c0 == 0:
        names.append("left")
    if c1 == w - 1:
        names.append("right")
    if r0 == 0:
        names.append("top")
    if r1 == h - 1:
        names.append("bottom")
    return "+".join(names)


def _fits_on_scene(stamp, fw, fh, explained, h, w):
    """True if the whole footprint fits on the scene over `stamp`. Same idea as
    util.mm2_metrics._count_fixed, but off-scene cells don't count as explained."""
    lo_c = max(0, max(c for _, c in stamp) - fw + 1)
    hi_c = min(min(c for _, c in stamp), w - fw)
    lo_r = max(0, max(r for r, _ in stamp) - fh + 1)
    hi_r = min(min(r for r, _ in stamp), h - fh)
    for wr in range(lo_r, hi_r + 1):
        for wc in range(lo_c, hi_c + 1):
            if all((r, c) in explained
                   for r in range(wr, wr + fh)
                   for c in range(wc, wc + fw)):
                return True
    return False


def find_sliced_objects(scene, id_to_char):
    """Fixed-footprint objects an edge cut short, as (name, box, edge). A blob only
    counts if its footprint won't fit anywhere on the scene, so something buried in
    terrain is left alone."""
    if str(paths.REPO_ROOT) not in sys.path:
        sys.path.append(str(paths.REPO_ROOT))
    from util.mm2_metrics import FEATURE_POLICIES, UNCHECKED_FEATURES

    h = len(scene)
    w = len(scene[0]) if h else 0
    cells_by_char = {}
    occupied = set()
    for r, row in enumerate(scene):
        for c, tid in enumerate(row):
            ch = id_to_char.get(tid)
            if ch is None or ch == " ":
                continue
            occupied.add((r, c))
            if ch in FEATURE_POLICIES:
                cells_by_char.setdefault(ch, set()).add((r, c))

    hits = []
    for ch, cells in cells_by_char.items():
        name, policy = FEATURE_POLICIES[ch]
        if policy[0] != "fixed" or name in UNCHECKED_FEATURES:
            continue
        fw, fh = policy[1], policy[2]
        # build_ascii_grid paints objects in sequence, so anything can be covering
        # part of this one -- terrain, a Clown Car over its rider, another cell of
        # its own glyph. Only sky rules a placement out.
        for comp in _connected_components(cells):
            rs = [r for r, _ in comp]
            cs = [c for _, c in comp]
            r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
            comp_set = set(comp)
            # Split the blob into footprint-sized stamps like coalesce() does and
            # check each one against a whole object.
            for sr in range(r0, r1 + 1, fh):
                for sc in range(c0, c1 + 1, fw):
                    stamp = [(r, c) for r in range(sr, min(sr + fh, r1 + 1))
                             for c in range(sc, min(sc + fw, c1 + 1))
                             if (r, c) in comp_set]
                    if not stamp or _fits_on_scene(stamp, fw, fh, occupied, h, w):
                        continue
                    box = (min(r for r, _ in stamp), min(c for _, c in stamp),
                           max(r for r, _ in stamp), max(c for _, c in stamp))
                    edge = _edges_touched(*box, h, w)
                    if edge:  # no edge -> a broken blob, not something a cut made
                        hits.append((name, box, edge))
    return hits


def main_check(argv=None):
    parser = argparse.ArgumentParser(
        description="Check a built dataset for multi-tile objects a window cut in half.")
    parser.add_argument("--input", required=True,
                        help="Dataset JSON produced by 'dataset build'.")
    parser.add_argument("--tileset", default=str(paths.MM2_TILESET_PATH),
                        help="Tileset the dataset was built with.")
    parser.add_argument("--list", type=int, default=20,
                        help="How many offending samples to name. Default: 20.")
    args = parser.parse_args(argv)

    tile_to_id, _ = load_tileset(args.tileset)
    id_to_char = {i: ch for ch, i in tile_to_id.items()}

    with open(args.input, encoding="utf-8") as f:
        samples = json.load(f)

    per_feature = {}
    offenders = []
    for sample in samples:
        scene = sample.get("scene")
        if not scene:
            continue
        hits = find_sliced_objects(scene, id_to_char)
        if not hits:
            continue
        offenders.append((sample.get("name", "?"), hits))
        for name, _, edge in hits:
            per_feature.setdefault(name, {}).setdefault(edge, 0)
            per_feature[name][edge] += 1

    print(f"Scanned {len(samples)} sample(s) from {args.input}")
    if not offenders:
        print("No sliced objects found.")
        return
    print(f"{len(offenders)} sample(s) hold an object the window cut "
          f"({100.0 * len(offenders) / max(1, len(samples)):.2f}% of the dataset):")
    for name in sorted(per_feature, key=lambda n: -sum(per_feature[n].values())):
        by_edge = ", ".join(f"{edge} {n}" for edge, n in sorted(per_feature[name].items()))
        print(f"  {name}: {sum(per_feature[name].values())} ({by_edge})")
    print()
    for sample_name, hits in offenders[:args.list]:
        detail = "; ".join(f"{name} rows {b[0]}-{b[2]} cols {b[1]}-{b[3]} cut at {edge}"
                           for name, b, edge in hits)
        print(f"  {sample_name}: {detail}")
    if len(offenders) > args.list:
        print(f"  ... and {len(offenders) - args.list} more.")


# ===========================================================================
# Subcommand dispatch
# ===========================================================================

def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if not argv or argv[0] not in ("build", "split", "check"):
        print("Usage: python -m mm2pipeline_data.dataset {build|split|check} [options]")
        sys.exit(2)
    sub, rest = argv[0], argv[1:]
    if sub == "build":
        main_build(rest)
    elif sub == "check":
        main_check(rest)
    else:
        main_split(rest)


if __name__ == "__main__":
    main()
