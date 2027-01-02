import json
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from captions.util import extract_tileset, find_surface_lines
from Game_MM2 import MarioMaker_llm_captions as legacy_llm
from llm_ascii_to_caption import (
    build_deterministic_captioner, build_system_prompt, deterministic_caption, llm_caption,
)


ROOT = Path(__file__).resolve().parents[1]
GAMES = (
    ("MM-Full", ROOT / "Game_MM" / "MM.json", "-"),
    ("MM2", ROOT / "Game_MM2" / "mm2_tileset_we.json", " "),
    ("MM-Simple", ROOT / "Game_MM" / "MM-Simple-tileset.json", "-"),
)


class PlatformPlateauCaptionTests(unittest.TestCase):
    def scene(self, ids, empty, rows):
        scene = [[ids[empty]] * 16 for _ in range(16)]
        for row, cols in rows.items():
            for col in cols:
                scene[row][col] = ids["#"]
        return scene

    def test_platform_and_plateau_scenes(self):
        cases = (
            ("floating", {7: range(4, 9)}, True, False),
            ("two blocks", {7: range(4, 6)}, True, False),
            ("thick floating", {7: range(4, 9), 8: range(4, 9)}, False, False),
            ("grounded", {r: range(4, 9) for r in range(7, 16)}, False, True),
            ("buried", {6: range(4, 9), 7: range(4, 9), 8: range(4, 9)}, False, False),
            ("attached shelf", {7: range(4, 9), 8: range(4, 6)}, True, False),
            ("raised above ground", {
                9: range(4, 9), 10: range(4, 9),
                **{r: range(16) for r in range(12, 16)},
            }, False, True),
            ("top edge", {0: range(4, 9)}, False, False),
            ("bottom edge", {15: range(4, 9)}, False, False),
            ("single block", {7: range(4, 5)}, False, False),
        )
        for game, tileset, empty in GAMES:
            _, _, ids, _ = extract_tileset(tileset)
            captioner = build_deterministic_captioner(game, tileset)
            for name, rows, platform, plateau in cases:
                with self.subTest(game=game, scene=name):
                    caption = captioner(self.scene(ids, empty, rows), None).lower()
                    self.assertEqual("platform" in caption, platform, caption)
                    self.assertEqual("plateau" in caption, plateau, caption)

    def test_plateau_requires_a_drop_and_height_or_bottom_connection(self):
        def find(rows):
            solid = {(row, col) for row, cols in rows.items() for col in cols}
            return find_surface_lines(16, 16, solid, solid, supported=True)

        ground = {row: range(16) for row in range(12, 16)}
        self.assertIn((9, 4, 8), find({
            **ground, 9: range(4, 9), 10: range(4, 9),
        }))
        surrounding_ground = {
            row: (*range(4), *range(9, 16)) for row in (14, 15)
        }
        self.assertNotIn((12, 4, 8), find({
            **surrounding_ground, 12: range(4, 9), 13: range(4, 9),
        }))
        self.assertIn((13, 4, 8), find({
            13: range(4, 9), 14: range(4, 9), 15: range(4, 9),
        }))
        self.assertEqual([], find({row: range(16) for row in range(12, 16)}))
        self.assertEqual([], find({
            5: range(12), 6: range(5, 8),
        }))
        self.assertEqual([], find({
            0: range(16), 1: range(4, 9), 2: range(4, 9),
        }))

    def test_grounding_and_prompt_reach_backend_for_both_games(self):
        for game, tileset, empty in GAMES:
            _, id_to_char, ids, descriptors = extract_tileset(tileset)
            captioner = build_deterministic_captioner(game, tileset)
            for rows, expected in (
                    ({7: range(4, 9)}, "platform"),
                    ({9: range(4, 9), 10: range(4, 9),
                      **{r: range(16) for r in range(12, 16)}}, "plateau")):
                with self.subTest(game=game, expected=expected):
                    scene = self.scene(ids, empty, rows)
                    caption = captioner(scene, None)
                    grounding = deterministic_caption(scene, id_to_char, ids, descriptors,
                                                      names={}, captioner=captioner)
                    self.assertIn(f"Deterministic caption:\n  {caption}", grounding)
                    backend = Mock(return_value=('["caption"]', None))
                    with patch("llm_ascii_to_caption.BACKEND_CALLERS", {"mock": backend}):
                        self.assertEqual(llm_caption("grid", grounding, game=game,
                                                     llm="mock", num_captions=1), ["caption"])
                    self.assertIn(grounding, backend.call_args.args[1])
                    self.assertIn("plateau", backend.call_args.args[0].lower())
                    self.assertIn(expected, grounding.lower())
            prompt = build_system_prompt(1, game).lower()
            self.assertIn("above and", prompt)
            self.assertIn("below it", prompt)
            self.assertIn("plateau", prompt)

    def test_legacy_mario_prompt_includes_rule_caption(self):
        _, _, ids, _ = extract_tileset(GAMES[1][1])
        scene = self.scene(ids, " ", {7: range(4, 9), 8: range(4, 9)})
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.json"
            output = Path(directory) / "output.json"
            source.write_text(json.dumps([{"name": "scene", "scene": scene}]))
            with redirect_stdout(io.StringIO()), \
                 patch.object(legacy_llm, "ensure_ollama_model"), \
                 patch.object(legacy_llm, "call_ollama", return_value='["caption"]') as call:
                legacy_llm.generate_captions(
                    source, GAMES[1][1], output, model="test", url="", timeout=1,
                    retries=0, num_captions=1, prompt_log_file=None)
            prompt = call.call_args.args[0].lower()
            self.assertIn("deterministic caption:", prompt)
            self.assertIn("plateau", prompt)
            self.assertIn("above and below", prompt)

    def test_legacy_simplified_megaman_uses_explicit_tile_ids(self):
        _, id_to_char, _, _ = extract_tileset(GAMES[2][1])
        self.assertEqual(legacy_llm.build_id_to_char(GAMES[2][1]), id_to_char)

    def test_solid_hazards_and_enemies_are_not_platforms_or_plateaus(self):
        for game, tileset, empty, tile in (
                (*GAMES[0], "p"), (*GAMES[0], "H"), (*GAMES[1], "^")):
            for rows in ((7,), (7, 8)):
                with self.subTest(game=game, tile=tile, rows=rows):
                    _, _, ids, _ = extract_tileset(tileset)
                    scene = self.scene(ids, empty, {})
                    for row in rows:
                        for col in range(4, 9):
                            scene[row][col] = ids[tile]
                    caption = build_deterministic_captioner(game, tileset)(scene, None).lower()
                    self.assertNotIn("platform", caption)
                    self.assertNotIn("plateau", caption)


if __name__ == "__main__":
    unittest.main()
