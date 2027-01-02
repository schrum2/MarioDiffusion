import json
import os
import sys
import argparse

# Only for running this file directly to debug it; imports already find the root.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from captions.util import sorted_tile_chars, find_surface_lines
from util.caption_sources import RULE_BASED_CAPTION_KEY

# Tags used to describe tile properties rather than identity; everything in a
# tile's tag list other than these is treated as part of its name.
PROPERTY_TAGS = {
    "passable", "solid", "empty", "air", "breakable", "collectable", "enemy",
    "damaging", "hazard", "moving", "flying", "projectile", "explosive",
    "shooter", "power-up", "style ride", "platform",
    "interactive", "climbable", "togglable", "slippery", "falling", "warp",
    "door", "vehicle",
}

# Tiles that represent empty space and should never appear in a caption.
EMPTY_TAGS = {"empty", "air"}

# These two slots hold a different object per game style, a cape feather in one
# and a super leaf in the next, so only the generic name is true everywhere.
STYLE_SLOT_NAMES = {"E": "Style Power-Up", "z": "Style Ride"}

# Tileset names that are already plural. Dry Bones reads the same either way.
SINGULAR_NAMES = {"Spikes": "Spike"}

# Level metadata fields to fold into the caption, paired with the word that
# turns the raw value into a phrase. level_name is left out on purpose - it names
# the source level, not its contents.
CAPTION_METADATA_FIELDS = [
    ("gamestyle", "style"),
    ("theme", "theme"),
    ("difficulty", "difficulty"),
]

# A same-tile contiguous region at least this big gets called a blob.
BLOB_THRESHOLD = 10

# A terrain region smaller than this is left to the tile counts.
TERRAIN_MIN_REGION = 4

# Match Mega Man's minimum horizontal platform length.
PLATFORM_MIN_WIDTH = 2

# A region on the bottom row at least this wide is the ground, not a structure.
GROUND_WIDTH_FRACTION = 0.3

# Surface heights within this much of each other read as level ground.
SURFACE_FLAT_TOLERANCE = 2

# A region packed at least this solid is a block rather than a room.
SOLID_FILL_FRACTION = 0.7

# A staircase needs at least this much run and rise.
STAIRCASE_MIN_SPAN = 3

# It also has to stop at this many different heights, or an L shape counts as one
STAIRCASE_MIN_LEVELS = 3

# Ground that only changes height once or twice is stepped rather than uneven.
# Most of what we used to call uneven turned out to be this
STEPPED_MAX_CHANGES = 2

# Ground covering this much of the scene gets called out as bulk terrain.
GROUND_BULK_FRACTION = 0.6
GROUND_HEAVY_FRACTION = 0.35

# Gaps under terrain in this many columns read as a cave.
UNDERCUT_MIN_COLUMNS = 3


# Valley bottoms out in a dip or pit no wider than this, anything wider we treat as a jump with stairs on either side.
VALLEY_MAX_BOTTOM = 4

# We need each side to climb at least this many rows over at least this many columns.
VALLEY_MIN_RISE = 3
VALLEY_MIN_SLOPE = 3

# Taller steps we count as a wall and longer flat stretches as a ledge instead of a slope.
VALLEY_MAX_STEP = 3
VALLEY_MAX_FLAT = 4

# Neither side rising above this we call a small valley.
VALLEY_SMALL_RISE = 4

# One side this many times as tall and this many rows taller we call out as the taller side.
VALLEY_LOPSIDED_RATIO = 2
VALLEY_LOPSIDED_ROWS = 4

# Below this much solid along a row there is no ceiling worth describing.
CEILING_MIN_COVERAGE = 0.5

# A window can cut in just under the ceiling, so check a few rows down for it.
CEILING_SCAN_ROWS = 3

# A line or column of loose tiles needs this many before it reads as one.
ARRANGEMENT_MIN_RUN = 3

# Loose tiles with no shape need this many before they count as a clump.
CLUMP_MIN = 5

# This many separate little groups of one tile type read as scattered.
SCATTER_GROUPS = 4

# Tags that keep a tile out of the block set: it moves, hurts, or is picked up.
BLOCK_EXCLUDE_TAGS = {"damaging", "hazard", "enemy", "moving", "warp", "pipe",
                      "shooter", "collectable", "power-up"}

# Shape names for structures built out of blocks instead of ground.
BLOCK_SHAPE_NOUNS = {
    "ground": "floor",
    "platform": "platform",
    "ledge": "ledge",
    "tower": "tower",
    "column": "column",
    "ground block": "wall",
    "ascending staircase": "ascending staircase",
    "descending staircase": "descending staircase",
    "hollow structure": "structure",
    "mound": "cluster",
}

# What a group of loose tiles is called once its arrangement is known.
ARRANGEMENT_NOUNS = {"row": "line", "column": "column", "block": "cluster",
                     "clump": "clump"}

# Loose tiles that ever can show up big in our data.
BIG_FORM_NAMES = {"Goomba", "Koopa", "Piranha Plant", "Hammer Bro", "Cheep Cheep",
                  "Buzzy Beetle", "Chain Chomp", "Cannon", "Spiny", "Lava Bubble",
                  "Wiggler", "Bowser Jr.", "Monty Mole", "Boo", "Blooper", "Bob-omb",
                  "Dry Bones", "Magikoopa", "Rocky Wrench", "Coin"}


def metadata_phrases(item):
    """Build caption phrases from an item's level metadata. Skips missing/empty
    values, the "Unknown" difficulty placeholder, and the "None" tag slot."""
    phrases = []
    for field, suffix in CAPTION_METADATA_FIELDS:
        value = item.get(field)
        if value in (None, "") or str(value).lower() == "unknown":
            continue
        phrases.append(f"{value} {suffix}")
    for tag in item.get("tags") or []:
        if tag and str(tag).lower() != "none":
            phrases.append(str(tag))
    return phrases


def liquid_phrase(item):
    """The level's liquid. Castle means lava, everything else water."""
    start = item.get("liquid_start_height") or 0
    end = item.get("liquid_end_height") or 0
    if not start and not end:
        return None
    name = "lava" if item.get("theme") == "Castle" else "water"
    if end > start:
        return f"Rising {name} across the lower rows"
    if end < start:
        return f"Falling {name} across the lower rows"
    return f"{name.capitalize()} across the lower rows"


def build_id_to_char(tileset_path):
    with open(tileset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    tile_chars = sorted_tile_chars(data, extra_tile="_")
    return {idx: char for idx, char in enumerate(tile_chars)}


def get_char_names(tileset_path):
    """Map each tile char to the name toost decodes it as, so a caption calls
    something the same thing the level data does."""
    from mm2pipeline_data.tiles import CHAR_TO_NAME

    with open(tileset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    char_names = {}
    for char, tags in data["tiles"].items():
        if not tags or any(t in EMPTY_TAGS for t in tags):
            continue
        name = STYLE_SLOT_NAMES.get(char) or CHAR_TO_NAME.get(char)
        if name is None:
            # A glyph toost has no name for. The last non-property tag names it,
            # so a boss (Bowser is [..., "boss", "bowser"]) isn't named "boss".
            name_tags = [t for t in tags if t not in PROPERTY_TAGS]
            name = (name_tags[-1] if name_tags else tags[-1]).title()
        char_names[char] = name
    return char_names


def get_tile_categories(tileset_path):
    """Sort tile chars into (enemies, items, ground) by their tags. Enemies are
    tagged "enemy", items are collectables, ground is the terrain we call floor."""
    with open(tileset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    enemy_chars, item_chars, ground_chars = set(), set(), set()
    for char, tags in data["tiles"].items():
        tagset = set(tags)
        if "enemy" in tagset:
            enemy_chars.add(char)
        if "collectable" in tagset:
            item_chars.add(char)
        if "ground" in tagset:
            ground_chars.add(char)
    return enemy_chars, item_chars, ground_chars


def get_block_chars(tileset_path):
    """Tile chars that build structures the way ground does, minus the ground
    itself. Pipes and bridges stay out; a footprint already counts those once."""
    from util.mm2_metrics import FEATURE_POLICIES

    with open(tileset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    chars = set()
    for char, tags in data["tiles"].items():
        tagset = set(tags)
        if char in FEATURE_POLICIES or "ground" in tagset:
            continue
        if tagset & BLOCK_EXCLUDE_TAGS:
            continue
        if "solid" in tagset or tags[-1].endswith("block"):
            chars.add(char)
    return chars


def get_loose_chars(tileset_path):
    """Tile chars that sit loose in a scene rather than building it: enemies,
    pickups and hazards. Anything with its own footprint is already one object."""
    from util.mm2_metrics import FEATURE_POLICIES

    with open(tileset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    block_chars = get_block_chars(tileset_path)
    chars = set()
    for char, tags in data["tiles"].items():
        if char in FEATURE_POLICIES or char in block_chars:
            continue
        if "ground" in tags or any(t in EMPTY_TAGS for t in tags):
            continue
        chars.add(char)
    return chars


def get_solid_chars(tileset_path):
    """Tile chars tagged solid, which is what a region can rest on or be buried in."""
    with open(tileset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {char for char, tags in data["tiles"].items() if "solid" in tags}


def describe_quantity(count):
    # Coarse buckets like MarioDiffusion's, with a top "a ton of" tier and the
    # thresholds bumped up for the bigger Mario Maker scenes.
    # A count of zero reads as "no", not "a few".
    if count == 0:
        return "no"
    if count == 1:
        return "one"
    if count == 2:
        return "two"
    if count < 6:
        return "a few"
    if count < 12:
        return "several"
    if count < 30:
        return "many"
    return "a ton of"


def pluralize(name):
    # Names that are already plural (Spikes, Dry Bones) should stay as they are
    if name.endswith("s") or name.endswith("."):
        return name
    if name.endswith(("x", "z", "ch", "sh")):
        return name + "es"
    if name.endswith("y") and len(name) > 1 and name[-2] not in "aeiou":
        return name[:-1] + "ies"
    return name + "s"


def end_phrase(phrase):
    # Bowser Jr. already carries a period??? This stops it from giving it a second one
    return phrase if phrase.endswith(".") else phrase + "."


def count_phrase(count, name):
    if count <= 0:
        return None
    noun = pluralize(name) if count > 1 else SINGULAR_NAMES.get(name, name)
    return f"{describe_quantity(count)} {noun}".capitalize()


def largest_blobs(scene, id_to_char):
    """
        Finds the largest contiguous same-tile region for each tile char by flood
        fill over 4-connected neighbours.
        Returns a dict mapping each char to the (row, col) positions of its region.
    """
    height = len(scene)
    width = len(scene[0]) if height else 0
    visited = set()
    biggest = {}
    for r in range(height):
        for c in range(width):
            if (r, c) in visited:
                continue
            char = id_to_char.get(scene[r][c])
            if char is None:
                continue
            stack = [(r, c)]
            blob = []
            while stack:
                y, x = stack.pop()
                if (y, x) in visited or not (0 <= y < height and 0 <= x < width):
                    continue
                if id_to_char.get(scene[y][x]) != char:
                    continue
                visited.add((y, x))
                blob.append((y, x))
                stack += [(y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)]
            if len(blob) > len(biggest.get(char, ())):
                biggest[char] = blob
    return biggest


def count_objects(scene, id_to_char):
    """
        Counts placed objects instead of occupied cells, so a 2x6 pipe counts once.
        Only the multi-tile types have a footprint to go by; the rest are one per cell.
        Returns a dict mapping tile char to the number of objects in the scene.
    """
    from util.mm2_metrics import count_structures, FEATURE_POLICIES

    counts = count_structures(scene, id_to_char)
    return {char: counts[name]["total"]
            for char, (name, _policy) in FEATURE_POLICIES.items()
            if name in counts}


def describe_ground(scene, id_to_char, ground_chars):
    if not ground_chars:
        return None
    if not any(id_to_char.get(t) in ground_chars for row in scene for t in row):
        return None

    bottom = [id_to_char.get(t) in ground_chars for t in scene[-1]]
    if all(bottom):
        return "Full ground floor"
    if not any(bottom):
        # Only the bottom row is ours; the region pass covers the rest.
        return None

    # Count the runs of missing ground along the bottom row.
    gaps = 0
    in_gap = False
    for is_ground in bottom:
        if not is_ground:
            gaps += not in_gap
            in_gap = True
        else:
            in_gap = False
    return f"Ground floor with {describe_quantity(gaps)} gap" + ("s" if gaps > 1 else "")


def describe_ceiling(scene, id_to_char, solid_chars):
    """The ceiling phrase and the row it turned up on, or (None, None)."""
    if not scene or not scene[0]:
        return None, None

    for index, row in enumerate(scene[:CEILING_SCAN_ROWS]):
        # A few stray blocks overhead are not a ceiling, and neither is the top of
        # a mass of ground with no room under it.
        top = [id_to_char.get(t) in solid_chars for t in row]
        if sum(top) < CEILING_MIN_COVERAGE * len(top):
            continue
        below = scene[index + 1] if index + 1 < len(scene) else []
        if sum(id_to_char.get(t) in solid_chars for t in below) >= CEILING_MIN_COVERAGE * len(top):
            continue
        if all(top):
            return "Full ceiling", index

        gaps = 0
        in_gap = False
        for is_solid in top:
            if not is_solid:
                gaps += not in_gap
                in_gap = True
            else:
                in_gap = False
        return f"Ceiling with {describe_quantity(gaps)} gap" + ("s" if gaps > 1 else ""), index
    return None, None


def classify_arrangement(cells):
    """Names how a group of loose tiles is laid out: "row", "column", "block",
    "scattered", or None when it is too small or sparse to mention."""
    if len(cells) < 2:
        return None
    rows = [r for r, _ in cells]
    cols = [c for _, c in cells]
    span_w = max(cols) - min(cols) + 1
    span_h = max(rows) - min(rows) + 1

    if span_h == 1 and span_w >= ARRANGEMENT_MIN_RUN:
        return "row"
    if span_w == 1 and span_h >= ARRANGEMENT_MIN_RUN:
        return "column"
    if span_w >= 2 and span_h >= 2 and len(cells) >= SOLID_FILL_FRACTION * span_w * span_h:
        return "block"
    if len(cells) >= CLUMP_MIN:
        return "clump"
    return None


def big_form_blocks(scene, id_to_char, loose_chars):
    """Find the big variant of an enemy, which paints a 2x2 square of its glyph, so it reads as one big goomba instead of four normal ones."""
    blocks = {}
    for char in sorted(loose_chars):
        for region in terrain_regions(scene, id_to_char, {char}):
            cells = set(region)
            squares = [(r, c) for r, c in cells if {(r, c + 1), (r + 1, c), (r + 1, c + 1)} <= cells]
            # Only a lone 2x2 counts, since a 2x2 with others touching it turned out to be normal ones a quarter of the time
            if len(cells) == 4 and squares:
                r, c = squares[0]
                blocks.setdefault(char, []).append([(r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)])
    return blocks


def describe_arrangements(scene, id_to_char, loose_chars, char_names, skip=None):
    """Runs over the loose tiles one type at a time, so a row of coins becomes a
    line of coins. Returns (phrase, cells) pairs and the cells each char spoke for."""
    phrases = []
    spoken = {}

    for char in sorted(loose_chars):
        name = char_names.get(char)
        if name is None:
            continue
        shapes = {}
        loose = []
        groups = 0
        for region in terrain_regions(scene, id_to_char, {char}):
            # Cells a big one already took, so the normal ones touching it still get described
            region = [cell for cell in region if cell not in skip] if skip else region
            if not region:
                continue
            kind = classify_arrangement(region)
            if kind is None:
                loose.extend(region)
                groups += 1
                continue
            count, cells = shapes.get(kind, (0, []))
            shapes[kind] = (count + 1, cells + region)
            spoken.setdefault(char, set()).update(region)
        # "Two lines of coins" rather than "two coins lines", since several tile
        # names are already plural.
        for kind, (count, cells) in shapes.items():
            head = ARRANGEMENT_NOUNS[kind]
            head = pluralize(head) if count > 1 else head
            phrase = f"{describe_quantity(count)} {head} of {pluralize(name.lower())}"
            phrases.append((phrase.capitalize(), cells))
        if groups >= SCATTER_GROUPS:
            phrases.append((f"Scattered {pluralize(name.lower())}", loose))
            spoken.setdefault(char, set()).update(loose)
    return phrases, spoken


def terrain_regions(scene, id_to_char, terrain_chars):
    """Flood fills connected regions of terrain over 4-connected neighbours, every
    char in terrain_chars counting as one material. Largest region first."""
    height = len(scene)
    width = len(scene[0]) if height else 0
    visited = set()
    regions = []
    for r in range(height):
        for c in range(width):
            if (r, c) in visited or id_to_char.get(scene[r][c]) not in terrain_chars:
                continue
            stack = [(r, c)]
            region = []
            while stack:
                y, x = stack.pop()
                if (y, x) in visited or not (0 <= y < height and 0 <= x < width):
                    continue
                if id_to_char.get(scene[y][x]) not in terrain_chars:
                    continue
                visited.add((y, x))
                region.append((y, x))
                stack += [(y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)]
            regions.append(region)
    regions.sort(key=len, reverse=True)
    return regions


def surface_profile(cells):
    """The highest cell in each column a region covers, left to right."""
    tops = {}
    for r, c in cells:
        if c not in tops or r < tops[c]:
            tops[c] = r
    return [tops[c] for c in sorted(tops)]


def smooth_surface_profile(profile):
    """Remove one-column spikes that do not form a real slope or staircase."""
    smooth = list(profile)
    for _ in range(2):
        next_profile = list(smooth)
        for i in range(1, len(smooth) - 1):
            left = smooth[i - 1]
            middle = smooth[i]
            right = smooth[i + 1]
            if left == right and abs(middle - left) <= SURFACE_FLAT_TOLERANCE:
                next_profile[i] = left
                continue
            if (left <= middle <= right) or (right <= middle <= left):
                continue
            if (abs(left - right) <= SURFACE_FLAT_TOLERANCE
                    and abs(middle - left) <= SURFACE_FLAT_TOLERANCE):
                next_profile[i] = (left + right) // 2
        smooth = next_profile
    return smooth


def surface_changes(profile):
    """How many times the surface jumps to a new height going left to right. A
    floor with one raised section changes twice, rolling terrain changes a lot."""
    changes = 0
    level = profile[0]
    for row in profile[1:]:
        if abs(row - level) > SURFACE_FLAT_TOLERANCE:
            changes += 1
            level = row
    return changes


def describe_surface(profile):
    """Names a region's top edge: "flat", "rising to the right", "sloping down to
    the right", "stepped" or "uneven". Rows count downward, so a smaller row is
    higher up."""
    profile = smooth_surface_profile(profile)
    if len(profile) < 2 or max(profile) - min(profile) <= SURFACE_FLAT_TOLERANCE:
        return "flat"
    if isolated_column_profile(profile):
        return "solid column"
    if climbs_steadily(profile):
        if all(b <= a for a, b in zip(profile, profile[1:])):
            return "rising to the right"
        if all(b >= a for a, b in zip(profile, profile[1:])):
            return "sloping down to the right"
    return "stepped" if surface_changes(profile) <= STEPPED_MAX_CHANGES else "uneven"


def solid_positions(scene, id_to_char, solid_chars):
    """Every solid position in the scene, used to see what a region is touching."""
    return {(r, c) for r, row in enumerate(scene) for c, tile_id in enumerate(row)
            if id_to_char.get(tile_id) in solid_chars}


def surface_is_clear(cells, solid):
    """True when nothing solid rests on a region's top edge, checked column by
    column so a brick course buried in a wall is not mistaken for a platform."""
    tops = {}
    for r, c in cells:
        if c not in tops or r < tops[c]:
            tops[c] = r
    return all(r > 0 and (r - 1, c) not in solid for c, r in tops.items())


def base_is_clear(cells, solid, height):
    """True when nothing solid holds a region up, which separates a platform you
    can pass under from a ledge sitting on something."""
    bottoms = {}
    for r, c in cells:
        if c not in bottoms or r > bottoms[c]:
            bottoms[c] = r
    return all(r < height - 1 and (r + 1, c) not in solid for c, r in bottoms.items())


def climbs_steadily(profile):
    """True for a top edge that only goes one way and stops at three or more
    different heights, with each rise or drop at most one tile. describe_surface
    is no help here, its flat tolerance hides a staircase that rises one tile at a time."""
    if len(set(profile)) < STAIRCASE_MIN_LEVELS:
        return False
    if any(abs(b - a) > 1 for a, b in zip(profile, profile[1:])):
        return False
    return (all(b <= a for a, b in zip(profile, profile[1:]))
            or all(b >= a for a, b in zip(profile, profile[1:])))


def isolated_column_profile(profile):
    """True when one narrow run is a column, not a gradual rise or drop."""
    if len(profile) < 3:
        return False
    baseline = max(set(profile), key=profile.count)
    narrow_runs = []
    in_run = False
    run_start = 0
    for i, row in enumerate(profile):
        on_baseline = abs(row - baseline) <= SURFACE_FLAT_TOLERANCE
        if not on_baseline and not in_run:
            in_run = True
            run_start = i
        elif on_baseline and in_run:
            narrow_runs.append(profile[run_start:i])
            in_run = False
    if in_run:
        narrow_runs.append(profile[run_start:])
    if len(narrow_runs) != 1:
        return False
    run = narrow_runs[0]
    return len(run) <= 2 and any(abs(row - baseline) > SURFACE_FLAT_TOLERANCE
                                 for row in run)


def undercut_columns(cells, height):
    """Counts the columns with empty space directly below the region, which is
    what a cave roof or a tunnel looks like from above."""
    occupied = set(cells)
    undercut = set()
    for r, c in cells:
        if r + 1 < height and (r + 1, c) not in occupied:
            undercut.add(c)
    return len(undercut)


def floor_surface(regions, height, width):
    """The top row of each column across every region resting on the bottom row,
    None where the floor is missing. Unlike surface_profile it carries on across a pit."""
    tops = [None] * width
    for region in regions:
        if max(r for r, _ in region) != height - 1:
            continue
        for r, c in region:
            if tops[c] is None or r < tops[c]:
                tops[c] = r
    return tops


def valley_side(tops, start, step, bottom):
    """How far one side of a valley climbs, walking out from its bottom. None
    when the side is a wall, a ledge, or too low to count."""
    climb = []
    c = start
    while 0 <= c < len(tops) and tops[c] is not None:
        climb.append(tops[c])
        c += step
    if not climb:
        return None
    # We only count the stretch up to the highest point as the slope
    climb = climb[:climb.index(min(climb)) + 1]
    steps = [a - b for a, b in zip([bottom] + climb, climb)]
    if any(s < 0 or s > VALLEY_MAX_STEP for s in steps):
        return None
    flat = longest = 1
    for a, b in zip(climb, climb[1:]):
        flat = flat + 1 if a == b else 1
        longest = max(longest, flat)
    rise = bottom - climb[-1]
    if rise < VALLEY_MIN_RISE or len(climb) < VALLEY_MIN_SLOPE or longest > VALLEY_MAX_FLAT:
        return None
    return rise


def valley_phrase(start, end, width, left, right, gap):
    # We measure from the middle of each column so the left and right thirds come out the same width
    centre = (start + end + 1) / 2
    if centre < width / 3:
        where = "on the left"
    elif centre >= width - width / 3:
        where = "on the right"
    else:
        where = "in the middle"
    phrase = f"{'Small valley' if max(left, right) <= VALLEY_SMALL_RISE else 'Valley'} {where}"
    if gap:
        phrase += " with a small gap to the bottom"
    tall, short = max(left, right), min(left, right)
    if tall >= VALLEY_LOPSIDED_RATIO * short and tall - short >= VALLEY_LOPSIDED_ROWS:
        phrase += ", taller on the left" if left > right else ", taller on the right"
    return phrase


def find_valley(regions, height, width, solid=None):
    """
        Looks along the floor for ground sloping down from both sides into a narrow
        dip, or into a pit with nothing at the bottom to land on.
        Returns the phrase and the floor cells it covers, or (None, []).
    """
    tops = floor_surface(regions, height, width)
    c = 0
    while c < width:
        start = c
        if tops[c] is None:
            while c < width and tops[c] is None:
                c += 1
            end = c - 1
            gap = True
        else:
            while c + 1 < width and tops[c + 1] == tops[start]:
                c += 1
            end = c
            c += 1
            gap = False
        if start == 0 or end == width - 1 or end - start + 1 > VALLEY_MAX_BOTTOM:
            continue
        before, after = tops[start - 1], tops[end + 1]
        if gap:
            # Something standing in the pit catches the player so we don't count it as a drop
            if solid and any((height - 1, x) in solid for x in range(start, end + 1)):
                continue
            bottom = max(before, after)
        elif before is None or after is None or not (before < tops[start] > after):
            continue
        else:
            bottom = tops[start]
        left = valley_side(tops, start - 1, -1, bottom)
        right = valley_side(tops, end + 1, 1, bottom)
        if left and right:
            cells = [cell for region in regions for cell in region
                     if max(r for r, _ in region) == height - 1]
            return valley_phrase(start, end, width, left, right, gap), cells
    return None, []


def classify_terrain_region(cells, height, width, solid=None):
    """
        Sorts a terrain region into a shape by its footprint and by what it touches,
        so a tall thin one standing on the floor is a tower rather than a column.
        Returns the shape name, or None when the region is too small or buried.
    """
    rows = [r for r, _ in cells]
    cols = [c for _, c in cells]
    span_w = max(cols) - min(cols) + 1
    span_h = max(rows) - min(rows) + 1
    on_floor = max(rows) == height - 1
    clear_above = solid is None or surface_is_clear(cells, solid)
    clear_below = solid is None or base_is_clear(cells, solid, height)

    if on_floor and span_w >= width * GROUND_WIDTH_FRACTION:
        return "ground"
    # A platform is a single row with open space on both sides.
    if span_h == 1 and span_w >= PLATFORM_MIN_WIDTH:
        # Buried in something bigger, so the tile count already speaks for it.
        if not clear_above:
            return None
        return "platform" if clear_below else "ledge"
    if len(cells) < TERRAIN_MIN_REGION:
        return None
    if span_w <= 2 and span_h >= 3:
        # Standing on something is what makes it a tower rather than a hanging column.
        return "tower" if on_floor or not clear_below else "column"
    # This goes before the solid test, since a staircase is usually filled in
    # underneath and would otherwise just look like a block
    if span_w >= STAIRCASE_MIN_SPAN and span_h >= STAIRCASE_MIN_SPAN and clear_above:
        if climbs_steadily(surface_profile(cells)):
            profile = surface_profile(cells)
            is_rising = all(b <= a for a, b in zip(profile, profile[1:]))
            return "ascending staircase" if is_rising else "descending staircase"
    if len(cells) >= SOLID_FILL_FRACTION * span_w * span_h:
        return "ground block"
    # Big and mostly empty inside: walls around rooms or a maze, not a clump.
    if span_w >= 6 and span_h >= 4:
        return "hollow structure"
    return "mound"


def describe_terrain(scene, id_to_char, terrain_chars, solid=None):
    """Describes the terrain above the bottom row, which the floor summary cannot
    reach. Returns (phrase, cells) pairs in the order they should be read."""
    height = len(scene)
    width = len(scene[0]) if height else 0
    phrases = []
    shapes = {}
    ground = {}

    def add_ground(phrase, region):
        # Pit can split the floor into regions that earn the same phrase so we only say it once
        ground.setdefault(phrase, []).extend(region)

    regions = terrain_regions(scene, id_to_char, terrain_chars)
    # Valley names the floor's shape so we consider it a stand in for the region specific surface phrases.
    valley, valley_cells = find_valley(regions, height, width, solid)
    if valley:
        add_ground(valley, valley_cells)

    for region in regions:
        kind = classify_terrain_region(region, height, width, solid)
        if kind is None:
            continue
        if kind == "ground":
            surface = describe_surface(surface_profile(region))
            # Flat ground is already covered by the floor summary.
            if not valley and surface == "solid column":
                add_ground("One solid column", region)
            elif not valley and surface in ("uneven", "stepped"):
                add_ground(f"{surface.capitalize()} ground", region)
            elif not valley and surface != "flat":
                add_ground(f"Ground {surface}", region)
            if len(region) >= GROUND_BULK_FRACTION * height * width:
                add_ground("The ground fills most of the scene", region)
            elif len(region) >= GROUND_HEAVY_FRACTION * height * width:
                add_ground("The ground fills much of the scene", region)
            if undercut_columns(region, height) >= UNDERCUT_MIN_COLUMNS:
                add_ground("Open space beneath the ground", region)
        else:
            count, cells = shapes.get(kind, (0, []))
            shapes[kind] = (count + 1, cells + region)

    phrases.extend(ground.items())
    for kind, (count, cells) in shapes.items():
        phrases.append((count_phrase(count, kind), cells))
    return phrases


def describe_block_structures(scene, id_to_char, block_chars, char_names, solid=None):
    """Runs the shape pass over the other block types, so a stack of bricks reads as
    a brick wall. Materials go in together and the shape is named after whichever one
    it is mostly made of, since bricks with a hard block in the middle are still one
    platform. Same returns as describe_arrangements."""
    height = len(scene)
    width = len(scene[0]) if height else 0
    phrases = []
    spoken = {}
    shapes = {}

    for region in terrain_regions(scene, id_to_char, block_chars):
        kind = classify_terrain_region(region, height, width, solid)
        if kind is None:
            continue
        tally = {}
        for r, c in region:
            char = id_to_char.get(scene[r][c])
            tally[char] = tally.get(char, 0) + 1
            spoken.setdefault(char, set()).add((r, c))
        name = char_names.get(max(tally, key=tally.get))
        if name is None:
            continue
        noun = f"{name.lower()} {BLOCK_SHAPE_NOUNS[kind]}"
        count, cells = shapes.get(noun, (0, []))
        shapes[noun] = (count + 1, cells + region)
    for noun in sorted(shapes):
        count, cells = shapes[noun]
        phrases.append((count_phrase(count, noun), cells))
    return phrases, spoken


def assign_caption(scene, id_to_char, char_names, ground_chars=None,
                   meta_phrases=None, debug=False, return_details=False,
                   block_chars=None, solid_chars=None, loose_chars=None):
    """
        Assigns a caption to a level scene based on its contents: the metadata, the
        floor and ceiling, the shape of the terrain and whatever is built on it, how
        the loose tiles are arranged, and a count of each tile type.
        Returns (caption, details) when return_details is True, where details maps
        each phrase to the (row, col) positions that produced it.
    """
    ground_chars = ground_chars or set()
    details = {} if return_details else None
    phrases = []

    def add_to_caption(phrase, contributing_blocks):
        if phrase:
            phrase = phrase.lower()
            phrases.append(phrase)
            if return_details and details is not None:
                # The caption box splits on periods, so the keys keep theirs.
                details[end_phrase(phrase)] = contributing_blocks

    for phrase in meta_phrases or []:
        add_to_caption(phrase, [])      # metadata describes no tiles

    cells = {}
    for r, row in enumerate(scene):
        for c, tile_id in enumerate(row):
            char = id_to_char.get(tile_id)
            if char not in ground_chars and char in char_names:
                cells.setdefault(char, []).append((r, c))

    ground_regions = terrain_regions(scene, id_to_char, ground_chars)
    ground_cells = [cell for region in ground_regions
                    if any(r == len(scene) - 1 for r, _ in region)
                    for cell in region]
    described_ground = set(ground_cells)
    add_to_caption(describe_ground(scene, id_to_char, ground_chars), ground_cells)
    if solid_chars:
        # The ceiling isn't always the top row, so highlight the row it was found on
        ceiling, ceiling_row = describe_ceiling(scene, id_to_char, solid_chars)
        ceiling_cells = [(ceiling_row, c) for c in range(len(scene[0]))] if ceiling else []
        add_to_caption(ceiling, ceiling_cells)
        described_ground.update(ceiling_cells)

    solid = solid_positions(scene, id_to_char, solid_chars) if solid_chars else None

    if solid is not None:
        terrain = solid_positions(scene, id_to_char, ground_chars | (block_chars or set()))
        plateau_lines = find_surface_lines(len(scene), len(scene[0]), solid, terrain, supported=True)
        if plateau_lines:
            plateau_cells = [(r, c) for r, start, end in plateau_lines for c in range(start, end + 1)]
            add_to_caption(count_phrase(len(plateau_lines), "plateau"),
                           plateau_cells)
            described_ground.update(plateau_cells)

    described_platforms = set()
    for phrase, region in describe_terrain(scene, id_to_char, ground_chars, solid):
        add_to_caption(phrase, region)
        described_ground.update(region)
        if phrase.lower().split()[-1] in ("platform", "platforms"):
            described_platforms.update(region)

    spoken = {}
    if block_chars:
        block_phrases, spoken = describe_block_structures(
            scene, id_to_char, block_chars, char_names, solid)
        for phrase, region in block_phrases:
            add_to_caption(phrase, region)
            if phrase.lower().split()[-1] in ("platform", "platforms"):
                described_platforms.update(region)

    if solid is not None:
        platform_lines = find_surface_lines(len(scene), len(scene[0]), solid, terrain)
        remaining = [(r, start, end) for r, start, end in platform_lines
                     if any((r, c) not in described_platforms for c in range(start, end + 1))]
        if remaining:
            platform_cells = [(r, c) for r, start, end in remaining for c in range(start, end + 1)]
            add_to_caption(count_phrase(len(remaining), "platform"),
                           platform_cells)
            described_ground.update(platform_cells)

    loose_ground = [cell for region in ground_regions
                    if classify_terrain_region(region, len(scene), len(scene[0]), solid) is None
                    for cell in region if cell not in described_ground]
    add_to_caption(count_phrase(len(loose_ground), "loose ground tile"), loose_ground)

    big_chars = {char for char in loose_chars or () if char_names.get(char) in BIG_FORM_NAMES}
    big = big_form_blocks(scene, id_to_char, big_chars) if big_chars else {}
    for char, blocks in big.items():
        named = [cell for block in blocks for cell in block]
        add_to_caption(count_phrase(len(blocks), f"big {char_names[char].lower()}"), named)
        spoken.setdefault(char, set()).update(named)

    if loose_chars:
        skip = {cell for blocks in big.values() for block in blocks for cell in block}
        loose_phrases, loose_spoken = describe_arrangements(
            scene, id_to_char, loose_chars, char_names, skip)
        for phrase, region in loose_phrases:
            add_to_caption(phrase, region)
        for char, named in loose_spoken.items():
            spoken.setdefault(char, set()).update(named)

    object_counts = count_objects(scene, id_to_char)
    for char, char_cells in cells.items():
        name = char_names[char]
        # Tiles a shape already spoke for don't get counted a second time, so a
        # scene whose coins are all in one row just says there is a row of coins
        # instead of a row of coins + many coins or something of the like
        left = [cell for cell in char_cells if cell not in spoken.get(char, ())]
        count = object_counts.get(char, len(left))
        add_to_caption(count_phrase(count, name), left)

    caption = " ".join(end_phrase(p) for p in phrases)
    return (caption, details) if return_details else caption


def generate_captions(dataset_path, tileset_path, output_path, include_metadata=False):
    """Write a rule-based caption for every scene, preserving other attributes.
    include_metadata prepends the style, theme, difficulty and tags, none of which
    show up in the tiles.
    """
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    id_to_char = build_id_to_char(tileset_path)
    char_names = get_char_names(tileset_path)
    _, _, ground_chars = get_tile_categories(tileset_path)
    block_chars = get_block_chars(tileset_path)
    solid_chars = get_solid_chars(tileset_path)
    loose_chars = get_loose_chars(tileset_path)

    captioned = []
    for item in dataset:
        is_dict = isinstance(item, dict)
        scene = item["scene"] if is_dict else item
        meta_phrases = metadata_phrases(item) if is_dict and include_metadata else []
        # Part of the scene, so not behind --include-metadata
        liquid = liquid_phrase(item) if is_dict else None
        if liquid:
            meta_phrases = meta_phrases + [liquid]
        caption = assign_caption(scene, id_to_char, char_names, ground_chars,
                                 meta_phrases, block_chars=block_chars,
                                 solid_chars=solid_chars, loose_chars=loose_chars)
        entry = dict(item) if is_dict else {}  # copy all input attributes so metadata/other sources carry through
        entry["scene"] = scene
        entry[RULE_BASED_CAPTION_KEY] = caption
        captioned.append(entry)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(captioned, f, indent=2, ensure_ascii=False)

    print(f"Captioned {len(captioned)} scenes into the rule_based_caption field -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Captions for MM2 ASCII datasets: a ground/floor summary plus per-tile counts and blob callouts.")
    parser.add_argument("--dataset", required=True, help="Input dataset JSON.")
    parser.add_argument("--tileset", required=True, help="Tileset JSON (e.g. mm2_tileset_we.json); names are read from its tile tags.")
    parser.add_argument("--output", required=True, help="Output captioned JSON.")
    parser.add_argument(
        "--include-metadata",
        action="store_true",
        help="Prepend the level's style, theme, difficulty and tags. None of it shows up in the tiles.",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.dataset):
        print(f"Error: dataset not found: {args.dataset}")
        sys.exit(1)
    if not os.path.isfile(args.tileset):
        print(f"Error: tileset not found: {args.tileset}")
        sys.exit(1)

    generate_captions(args.dataset, args.tileset, args.output, include_metadata=args.include_metadata)
