import ast
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import MMLV_create_ascii_captions as mmlv
from MMLV_create_ascii_captions import save_level_data
from captions.MMLV_caption_match import check_dataset
from captions.util import extract_tileset
from util import common_settings
from util.caption_sources import RULE_BASED_CAPTION_KEY, rule_based_caption


ROOT = Path(__file__).resolve().parents[1]
TILESET = ROOT / common_settings.MMLV_TILESET


class MMLVSourceCaptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.id_to_char, cls.char_to_id, cls.descriptors = extract_tileset(TILESET)

    def scene(self, empty="-"):
        return [[self.char_to_id[empty]] * 16 for _ in range(16)]

    def caption(self, scene, **kwargs):
        return mmlv.assign_caption(scene, self.id_to_char, self.char_to_id,
                                   self.descriptors, False, False, **kwargs)

    def test_only_empty_and_null_scenes_are_captioned_as_no_floor(self):
        self.assertEqual(self.caption(self.scene()), "no floor.")
        self.assertEqual(self.caption(self.scene("@")), "no floor.")

    def test_every_nonempty_mmlv_tile_is_handled_by_normal_caption_analysis(self):
        for char, tile_id in self.char_to_id.items():
            if char in ("-", "@"):
                continue
            with self.subTest(tile=char):
                scene = self.scene()
                scene[-1][5] = tile_id
                caption, details = self.caption(scene, return_details=True)
                self.assertTrue(caption.strip())
                self.assertNotEqual(caption, "no floor.")
                self.assertTrue(any((15, 5) in coords for coords in details.values()))

    def test_moving_platforms_on_bottom_row_are_described(self):
        for char, phrase in (("F", "falling platform"), ("M", "moving platform"),
                             ("R", "rising platform")):
            with self.subTest(tile=char):
                scene = self.scene()
                scene[-1][5] = self.char_to_id[char]
                caption, details = self.caption(scene, return_details=True)
                self.assertIn(phrase, caption)
                self.assertTrue(any((15, 5) in coords for coords in details.values()))
                self.assertEqual(check_dataset(
                    [{"scene": scene, "rule_based_caption": caption}], TILESET, sample=0
                )["status"], "compatible")

    def test_captioned_dataset_replaces_empty_caption_without_losing_other_sources(self):
        entry = {"scene": self.scene(), "rule_based_caption": "",
                 "other_captions": ["preserved"]}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "captioned.json"
            save_level_data([entry], TILESET, output)
            result = json.loads(output.read_text())[0]
        self.assertEqual(result["rule_based_caption"], "no floor.")
        self.assertEqual(result["other_captions"], ["preserved"])


class BrowserCaptionRoutingTests(unittest.TestCase):
    def test_mmlv_browser_call_does_not_pass_mm_only_data_argument(self):
        source = (ROOT / "ascii_data_browser.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        method = next(node for cls in tree.body if isinstance(cls, ast.ClassDef)
                      for node in cls.body if isinstance(node, ast.FunctionDef)
                      and node.name == "regenerate_caption")
        assign = Mock(return_value=("caption", {}))
        namespace = {
            "RULE_BASED_CAPTION_KEY": RULE_BASED_CAPTION_KEY,
            "rule_based_caption": rule_based_caption,
            "lr_assign_caption": Mock(return_value=("caption", {})),
            "mm_assign_caption": Mock(return_value=("caption", {})),
            "mmlv_assign_caption": assign,
            "assign_caption": Mock(return_value=("caption", {})),
            "mm2_assign_caption": Mock(return_value=("caption", {})),
            "get_tile_categories": Mock(return_value=(set(), set(), set())),
            "get_char_names": Mock(return_value={}),
            "get_block_chars": Mock(return_value=set()),
            "get_solid_chars": Mock(return_value=set()),
            "get_loose_chars": Mock(return_value=set()),
            "metadata_phrases": Mock(return_value=[]),
        }
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                     str(ROOT / "ascii_data_browser.py"), "exec"), namespace)
        sample = {"scene": [[0]], "data": {"entrance_direction": "RIGHT",
                                           "exit_direction": "RIGHT"}}
        browser = SimpleNamespace(
            dataset=[sample], current_sample_idx=0, game=Mock(get=Mock(return_value="MMLV")),
            _game_config=lambda: common_settings.get_game_config("MMLV"),
            id_to_char={}, char_to_id={}, tile_descriptors={}, tileset_path="unused",
            describe_absence=Mock(get=Mock(return_value=False)),
            attr_var=Mock(), redraw=Mock())
        namespace["regenerate_caption"](browser)
        self.assertEqual(sample["rule_based_caption"], "caption")
        self.assertNotIn("data", assign.call_args.kwargs)


if __name__ == "__main__":
    unittest.main()
