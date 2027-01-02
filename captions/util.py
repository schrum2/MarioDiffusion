import json
import sys
import os
from collections import Counter, deque

# Allow this module to be imported or run from within ``captions`` while still
# resolving the repository-level ``util`` package.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from util import common_settings

# This file contains utility functions for analyzing and describing levels in both Lode Runner and Super Mario Bros.

# Could define these via the command line, but for now they are hardcoded
coarse_locations = True
coarse_counts = True
pluralize = True
give_staircase_lengths = False
small_levels = False # original behavior from AIIDE 2025 paper

def find_surface_lines(height, width, solid, terrain=None, supported=False):
    """Find open horizontal terrain runs, optionally requiring supported plateau surfaces."""
    terrain = solid if terrain is None else terrain
    bottom_connected = set()
    if supported:
        frontier = deque((height - 1, col) for col in range(width)
                         if (height - 1, col) in terrain)
        while frontier:
            cell = frontier.popleft()
            if cell in bottom_connected:
                continue
            bottom_connected.add(cell)
            row, col = cell
            for neighbor in ((row - 1, col), (row + 1, col),
                             (row, col - 1), (row, col + 1)):
                if neighbor in terrain and neighbor not in bottom_connected:
                    frontier.append(neighbor)

    lines = []
    for row in range(1, height - 1):
        start = None
        for col in range(width + 1):
            qualifies = (col < width and (row, col) in terrain
                         and (row - 1, col) not in solid
                         and ((row + 1, col) in solid) == supported)
            if qualifies and start is None:
                start = col
            elif not qualifies and start is not None:
                if col - start >= 2:
                    end = col - 1
                    if not supported:
                        lines.append((row, start, end))
                    else:
                        touches_solid_side = (
                            (start > 0 and (row, start - 1) in solid)
                            or (end < width - 1 and (row, end + 1) in solid)
                        )
                        if not touches_solid_side and end - start + 1 < width:
                            # A pit drops to the screen bottom, but only for structures rooted there
                            pit_row = height if any(
                                (row, x) in bottom_connected
                                for x in range(start, end + 1)) else None
                            ground_drops = []
                            for side in (start - 1, end + 1):
                                if 0 <= side < width:
                                    ground_row = next(
                                        (below for below in range(row + 1, height)
                                         if (below, side) in terrain),
                                        pit_row,
                                    )
                                    if ground_row is not None:
                                        ground_drops.append(ground_row - row)
                            if ground_drops and min(ground_drops) >= 3:
                                lines.append((row, start, end))
                start = None
    return lines

def describe_size(count):
    if count <= 4: return "small"
    else: return "big"

def describe_quantity(count):
    if small_levels: # Original Mario Diffusion
        if count == 0: return "no"
        elif count == 1: return "one"
        elif count == 2: return "two"
        elif count < 5: return "a few"
        elif count < 10: return "several"
        else: return "many"
    else: # Bigger levels
        if count == 0: return "no"
        elif count == 1: return "one"
        elif count == 2: return "two"
        elif count < 5: return "a few"
        elif count < 10: return "several"
        elif count < 15: return "many"
        else: return "a ton of"

def get_tile_descriptors(tileset):
    """Creates a mapping from tile character to its list of descriptors."""
    result = {char: set(attrs) for char, attrs in tileset["tiles"].items()}
    # Fake tiles. Should these contain anything? Note that code elsewhere expects everything to be passable or solid
    #result["!"] = {"passable"}
    #result["*"] = {"passable"}
    return result

def analyze_floor(scene, id_to_char, tile_descriptors, describe_absence):
    """Analyzes the last row of the 32x32 scene and generates a floor description."""
    WIDTH = len(scene[0])
    last_row = scene[-1]  # The FLOOR row of the scene
    solid_count = sum(
        1 for tile in last_row
        if tile in id_to_char and (
            "solid" in tile_descriptors.get(id_to_char[tile], []) or
            "diggable" in tile_descriptors.get(id_to_char[tile], [])
        )
    )
    passable_count = sum(
        1 for tile in last_row if "passable" in tile_descriptors.get(id_to_char[tile], [])
    )

    if solid_count == WIDTH:
        return "full floor"
    elif passable_count == WIDTH:
        if describe_absence:
            return "no floor"
        else:
            return ""
    elif solid_count > passable_count:
        # Count contiguous groups of passable tiles
        gaps = 0
        in_gap = False
        for tile in last_row:
            # Enemies are also a gap since they immediately fall into the gap
            if "passable" in tile_descriptors.get(id_to_char[tile], []) or "enemy" in tile_descriptors.get(id_to_char[tile], []):
                if not in_gap:
                    gaps += 1
                    in_gap = True
            elif "solid" in tile_descriptors.get(id_to_char[tile], []):
                in_gap = False
            else:
                print("error")
                print(tile)
                print(id_to_char[tile])
                print(tile_descriptors)
                print(tile_descriptors.get(id_to_char[tile], []))
                raise ValueError("Every tile should be passable, solid, or enemy")
        return f"floor with {describe_quantity(gaps) if coarse_counts else gaps} gap" + ("s" if pluralize and gaps != 1 else "")
    else:
        # Count contiguous groups of solid tiles
        chunks = 0
        in_chunk = False
        for tile in last_row:
            if "solid" in tile_descriptors.get(id_to_char[tile], []):
                if not in_chunk:
                    chunks += 1
                    in_chunk = True
            elif "passable" in tile_descriptors.get(id_to_char[tile], []) or "enemy" in tile_descriptors.get(id_to_char[tile], []):
                in_chunk = False
            else:
                print("error")
                print(tile)
                print(tile_descriptors)
                print(tile_descriptors.get(tile, []))
                raise ValueError("Every tile should be either passable or solid")
        return f"giant gap with {describe_quantity(chunks) if coarse_counts else chunks} chunk"+("s" if pluralize and chunks != 1 else "")+" of floor"

def count_in_scene(scene, tiles, exclude=set()):
    """ counts standalone tiles, unless they are in the exclude set """
    count = 0
    for r, row in enumerate(scene):
        for c, t in enumerate(row): 
            #if exclude and t in tiles: print(r,c, exclude)
            if (r,c) not in exclude and t in tiles:
                #if exclude: print((r,t), exclude, (r,t) in exclude)
                count += 1
    #if exclude: print(tiles, exclude, count)
    return count

def count_caption_phrase(scene, tiles, name, names, offset = 0, describe_absence=False, exclude=set()):
    """ offset modifies count used in caption """
    count = offset + count_in_scene(scene, tiles, exclude)
    #if name == "loose block": print("count", count)
    if count > 0: 
        return f" {describe_quantity(count) if coarse_counts else count} " + (names if pluralize and count > 1 else name) + "."
    elif describe_absence:
        return f" no {names}."
    else:
        return ""

def in_column(scene, x, tile):
    for row in scene:
        if row[x] == tile:
            return True

    return False

def analyze_ceiling(scene, id_to_char, tile_descriptors, describe_absence, ceiling_row = 1):
    """
    Analyzes ceiling row (0-based index) to detect a ceiling.
    Returns a caption phrase or an empty string if no ceiling is detected.
    """
    WIDTH = len(scene[0])

    row = scene[ceiling_row]
    solid_count = sum(1 for tile in row if "solid" in tile_descriptors.get(id_to_char[tile], []))
    
    if solid_count == WIDTH:
        return " full ceiling."
    elif solid_count > WIDTH//2:
        # Count contiguous gaps of passable tiles
        gaps = 0
        in_gap = False
        for tile in row:
            # Enemies are also a gap since they immediately fall into the gap, but they are marked as "moving" and not "passable"
            if "passable" in tile_descriptors.get(id_to_char[tile], []) or "moving" in tile_descriptors.get(id_to_char[tile], []):
                if not in_gap:
                    gaps += 1
                    in_gap = True
            else:
                in_gap = False
        result = f" ceiling with {describe_quantity(gaps) if coarse_counts else gaps} gap" + ("s" if pluralize and gaps != 1 else "") + "."

        # Adding the "moving" check should make this code unnecessary
        #if result == ' ceiling with no gaps.':
        #    print("This should not happen: ceiling with no gaps")
        #    print("ceiling_row:", scene[ceiling_row])
        #    result = " full ceiling."

        return result
    elif describe_absence:
        return " no ceiling."
    else:
        return ""  # Not enough solid tiles for a ceiling

def sorted_tile_chars(tileset, extra_tile=None, key=None):
    """Return sorted tile characters, optionally appending a padding character."""
    chars = sorted(tileset["tiles"], key=key)
    if extra_tile is not None and extra_tile not in chars:
        chars.append(extra_tile)
    return chars


def extract_tileset(tileset_path):
    # Load tileset
    with open(tileset_path, "r") as f:
        tileset = json.load(f)
        #print(f"tileset: {tileset}")

        #If the tileset file carries an explicit tile_to_id mapping (written by
        #create_tile_to_id for grouped/simplified tilesets like MM-Simple-tileset.json),
        #use it directly. Those ids come from a custom grouping+append order that does NOT
        #match alphabetical/insertion order of the "tiles" keys, so re-deriving ids by
        #enumerating tile_chars would silently produce a different (wrong) mapping than the
        #one actually used to encode the scene data.
        if "tile_to_id" in tileset:
            char_to_id = {char: int(idx) for char, idx in tileset["tile_to_id"].items()}
            id_to_char = {idx: char for char, idx in char_to_id.items()}
            tile_chars = list(char_to_id.keys())
        else:
            tile_chars = sorted_tile_chars(tileset)
            id_to_char = {idx: char for idx, char in enumerate(tile_chars)}
            char_to_id = {char: idx for idx, char in enumerate(tile_chars)}

        tile_descriptors = get_tile_descriptors(tileset)
        #print(f"tile_descriptors: {tile_descriptors}")

    return tile_chars, id_to_char, char_to_id, tile_descriptors

def flood_fill(scene, visited, start_row, start_col, id_to_char, tile_descriptors, excluded, pipes=False, target_descriptor=None):
    stack = [(start_row, start_col)]
    structure = []

    while stack:
        row, col = stack.pop()
        if (row, col) in visited or (row, col) in excluded:
            continue
        tile = scene[row][col]
        descriptors = tile_descriptors.get(id_to_char[tile], [])
        # Use target_descriptor if provided, otherwise default to old solid/pipe logic
        if target_descriptor is not None:
            if target_descriptor not in descriptors:
                continue
        else:
            if "solid" not in descriptors or (not pipes and "pipe" in descriptors) or (pipes and "pipe" not in descriptors):
                continue

        visited.add((row, col))
        structure.append((row, col))

        # Check neighbors
        for d_row, d_col in [(-1,0), (1,0), (0,-1), (0,1)]:
            # Weird special case for adjacent pipes
            if (id_to_char[tile] == '>' or id_to_char[tile] == ']') and d_col == 1: # if on the right edge of a pipe
                continue # Don't go right if on the right edge of a pipe
            if (id_to_char[tile] == '<' or id_to_char[tile] == '[') and d_col == -1: # if on the left edge of a pipe
                continue # Don't go left if on the left edge of a pipe

            n_row, n_col = row + d_row, col + d_col
            if 0 <= n_row < len(scene) and 0 <= n_col < len(scene[0]):
                stack.append((n_row, n_col))

    return structure
