import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import LR_create_ascii_captions as lr
import MM_create_ascii_captions as mm
import MMLV_create_ascii_captions as mmlv
import create_ascii_captions as mario
from captions.MMLV_caption_match import check_dataset
from captions.util import extract_tileset
from Game_MM2 import MarioMaker_create_ascii_captions as mm2
from util import common_settings


ROOT = Path(__file__).resolve().parents[1]


class NonemptyGameCaptionTests(unittest.TestCase):
    def test_empty_and_unrecognised_by_normal_passes(self):
        cases = [
            (mario, common_settings.MARIO_TILESET, 16, "-", "b", "cannon"),
            (lr, "Game_LR/Loderunner.json", 32, ".", "M", "spawn"),
            (mm, common_settings.MM_SIMPLE_TILESET, 16, "-", "D", "door"),
            (mm, common_settings.MM_FULL_TILESET, 16, "-", "t", "fake block"),
            (mmlv, common_settings.MMLV_TILESET, 16, "-", "M", "moving platform"),
        ]
        for module, tileset, size, empty, tile, word in cases:
            with self.subTest(tileset=tileset):
                _, ids, chars, descriptors = extract_tileset(ROOT / tileset)
                scene = [[chars[empty]] * size for _ in range(size)]
                empty_caption = module.assign_caption(scene, ids, chars, descriptors, False, False)
                self.assertTrue(empty_caption.strip())
                if module is lr:
                    scene = [[chars[tile]] * size for _ in range(size)]
                scene[-1][5] = chars[tile]
                caption, details = module.assign_caption(scene, ids, chars, descriptors,
                                                         False, False, return_details=True)
                self.assertIn(word, caption)
                self.assertTrue(any((size - 1, 5) in cells for cells in details.values()))
                if module is mmlv:
                    entry = {"scene": scene, "deterministic_captions": [caption]}
                    self.assertEqual(check_dataset([entry], ROOT / tileset, sample=0)["status"],
                                     "compatible")

    def test_mmlv_sparse_water_and_moving_tiles(self):
        path = ROOT / common_settings.MMLV_TILESET
        _, ids, chars, descriptors = extract_tileset(path)
        scene = [[chars["-"]] * 16 for _ in range(16)]
        scene[-1][1:3] = [chars["F"]] * 2
        caption, details = mmlv.assign_caption(scene, ids, chars, descriptors, False, False,
                                               return_details=True)
        self.assertIn("two falling platform tiles.", caption)
        self.assertEqual(details["two falling platform tiles."], [(15, 1), (15, 2)])
        entry = {"scene": scene, "deterministic_captions": [caption]}
        self.assertEqual(check_dataset([entry], path, sample=0)["status"], "compatible")
        scene[-1][1:3] = [chars["-"]] * 2
        scene[2][2] = chars["~"]
        self.assertIn("some water.", mmlv.assign_caption(scene, ids, chars, descriptors,
                                                         False, False))

    def test_every_registered_tile_produces_a_nonempty_caption(self):
        cases = [
            (mario, common_settings.MARIO_TILESET, 16, "-"),
            (lr, "Game_LR/Loderunner.json", 32, "."),
            (mm, common_settings.MM_SIMPLE_TILESET, 16, "-"),
            (mm, common_settings.MM_FULL_TILESET, 16, "-"),
            (mmlv, common_settings.MMLV_TILESET, 16, "-"),
        ]
        for module, tileset, size, empty in cases:
            _, ids, chars, descriptors = extract_tileset(ROOT / tileset)
            for char, tile_id in chars.items():
                with self.subTest(tileset=tileset, tile=char):
                    scene = [[chars[empty]] * size for _ in range(size)]
                    scene[-1][5] = tile_id
                    caption = module.assign_caption(scene, ids, chars, descriptors, False, False)
                    self.assertTrue(caption.strip())
                    if module is mmlv and char not in ("-", "@"):
                        self.assertNotEqual(caption, "no floor.")

    def test_mm2_empty_ground_and_lift(self):
        path = ROOT / common_settings.MM2_TILESET
        _, ids, chars, _ = extract_tileset(path)
        names = mm2.get_char_names(path)
        _, _, ground = mm2.get_tile_categories(path)
        scene = [[chars[" "]] * 20 for _ in range(20)]
        self.assertEqual(mm2.assign_caption(scene, ids, names, ground), "no floor.")
        for char, word in (("-", "lift"), (next(iter(ground)), "ground")):
            with self.subTest(tile=char):
                scene[-1][5] = chars[char]
                caption, details = mm2.assign_caption(scene, ids, names, ground,
                                                      return_details=True)
                self.assertIn(word, caption.lower())
                self.assertTrue(any((19, 5) in cells for cells in details.values()))
                scene[-1][5] = chars[" "]

        for char, tile_id in chars.items():
            with self.subTest(tile=char):
                scene[-1][5] = tile_id
                caption = mm2.assign_caption(scene, ids, names, ground)
                self.assertTrue(caption.strip())
                if char not in (" ", "_"):
                    self.assertNotEqual(caption, "no floor.")


class BrowserCaptionRoutingTests(unittest.TestCase):
    def test_selected_game_captioner_is_used_for_aliases_and_display_names(self):
        source = (ROOT / "ascii_data_browser.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        method = next(node for cls in tree.body if isinstance(cls, ast.ClassDef)
                      for node in cls.body if isinstance(node, ast.FunctionDef)
                      and node.name == "regenerate_caption")
        namespace = {name: Mock(return_value=(name, {})) for name in (
            "lr_assign_caption", "mm_assign_caption", "mmlv_assign_caption",
            "assign_caption", "mm2_assign_caption")}
        namespace.update({
            "get_tile_categories": Mock(return_value=(set(), set(), set())),
            "get_char_names": Mock(return_value={}),
            "get_block_chars": Mock(return_value=set()),
            "get_solid_chars": Mock(return_value=set()),
            "get_loose_chars": Mock(return_value=set()),
            "metadata_phrases": Mock(return_value=[]),
        })
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                     str(ROOT / "ascii_data_browser.py"), "exec"), namespace)
        for game, expected in (("Mario", "assign_caption"), ("LR", "lr_assign_caption"),
                               ("Lode Runner", "lr_assign_caption"),
                               ("MM-Simple", "mm_assign_caption"), ("MM-Full", "mm_assign_caption"),
                               ("MMLV", "mmlv_assign_caption"),
                               ("Mega Man (Maker)", "mmlv_assign_caption"),
                               ("MM2", "mm2_assign_caption"),
                               ("Mario Maker 2", "mm2_assign_caption")):
            with self.subTest(game=game):
                sample = {"scene": [[0]], "data": {"entrance_direction": "RIGHT",
                                                   "exit_direction": "RIGHT"}}
                browser = SimpleNamespace(
                    dataset=[sample], current_sample_idx=0, game=Mock(get=Mock(return_value=game)),
                    _game_config=lambda: common_settings.get_game_config(game),
                    id_to_char={}, char_to_id={}, tile_descriptors={}, tileset_path="unused",
                    describe_absence=Mock(get=Mock(return_value=False)),
                    attr_var=Mock(), redraw=Mock())
                namespace["regenerate_caption"](browser)
                self.assertEqual(sample["caption"], expected)
                namespace[expected].assert_called()
                if expected in ("mm_assign_caption", "mmlv_assign_caption"):
                    self.assertEqual(namespace[expected].call_args.kwargs["data"], sample["data"])
                namespace[expected].reset_mock()


if __name__ == "__main__":
    unittest.main()
