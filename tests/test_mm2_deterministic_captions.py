import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from captions.MM2_caption_match import build_name_lookup, extract_topics, phrase_topic, TOPIC_KEYWORDS
from Game_MM2 import MarioMaker_create_ascii_captions as mm2


ROOT = Path(__file__).resolve().parents[1]
TILESET = ROOT / "Game_MM2" / "mm2_tileset_we.json"


class MM2DeterministicCaptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.id_to_char = mm2.build_id_to_char(TILESET)
        cls.ids = {char: tile_id for tile_id, char in cls.id_to_char.items()}
        cls.names = mm2.get_char_names(TILESET)
        cls.ground = mm2.get_tile_categories(TILESET)[2]
        cls.options = {
            "block_chars": mm2.get_block_chars(TILESET),
            "solid_chars": mm2.get_solid_chars(TILESET),
            "loose_chars": mm2.get_loose_chars(TILESET),
        }

    def scene(self, ground=(), items=()):
        scene = [[self.ids[" "]] * 20 for _ in range(20)]
        for row, col in ground:
            scene[row][col] = self.ids["#"]
        for row, col, char in items:
            scene[row][col] = self.ids[char]
        return scene

    def caption(self, scene, **kwargs):
        return mm2.assign_caption(scene, self.id_to_char, self.names, self.ground,
                                  **self.options, **kwargs)

    def test_floor_loose_ground_and_item_have_separate_highlights(self):
        scene = self.scene([(19, 0), (17, 11), (17, 17)], [(1, 15, "U")])
        caption, details = self.caption(scene, return_details=True)
        self.assertEqual(caption, "ground floor with one gap. two loose ground tiles. "
                                  "one 1-up mushroom.")
        self.assertEqual(set(details["ground floor with one gap."]), {(19, 0)})
        self.assertEqual(set(details["two loose ground tiles."]), {(17, 11), (17, 17)})
        self.assertEqual(details["one 1-up mushroom."], [(1, 15)])

    def test_loose_ground_without_floor(self):
        scene = self.scene([(12, 17), (17, 11)])
        caption, details = self.caption(scene, return_details=True)
        self.assertEqual(caption, "two loose ground tiles.")
        self.assertEqual(set(details[caption]), {(12, 17), (17, 11)})

    def test_loose_ground_does_not_duplicate_structures_or_connected_floor(self):
        scene = self.scene([(19, 0), (18, 0), (10, 4), (10, 5), (7, 12)])
        caption, details = self.caption(scene, return_details=True)
        self.assertIn("one platform.", caption)
        self.assertIn("one loose ground tile.", caption)
        self.assertEqual(set(details["ground floor with one gap."]), {(19, 0), (18, 0)})
        self.assertEqual(details["one loose ground tile."], [(7, 12)])

    def test_ceiling_and_plateau_tiles_are_not_counted_as_loose(self):
        scene = self.scene([(0, col) for col in range(10)] + [(10, 4), (10, 5)]
                           + [(19, col) for col in range(20)],
                           [(11, 4, "H"), (11, 5, "H")])
        caption, details = self.caption(scene, return_details=True)
        self.assertIn("ceiling", caption)
        self.assertIn("plateau", caption)
        self.assertNotIn("loose ground", caption)
        self.assertTrue(any("ceiling" in key and (0, 0) in cells
                            for key, cells in details.items()))

    def test_all_phrases_and_detail_keys_are_lowercase(self):
        scene = self.scene([(19, col) for col in range(20)], [(5, 5, "U")])
        caption, details = self.caption(scene, meta_phrases=["Super Mario World Style",
                                                              "Rising Lava"], return_details=True)
        self.assertEqual(caption, caption.lower())
        self.assertEqual(list(details), [key.lower() for key in details])
        self.assertIn("super mario world style.", details)

    def test_loose_ground_is_a_distinct_scorable_and_colorable_topic(self):
        lookup = build_name_lookup(TILESET)
        self.assertEqual(phrase_topic("two loose ground tiles.", lookup),
                         ("loose ground tile", "count"))
        self.assertEqual(set(extract_topics("ground floor with one gap. two loose ground tiles.",
                                            lookup)), {"ground", "loose ground tile"})
        self.assertLess(TOPIC_KEYWORDS.index("loose ground tile"),
                        TOPIC_KEYWORDS.index("ground"))

    def test_cli_writes_lowercase_loose_ground_caption(self):
        scene = self.scene([(12, 17), (17, 11)])
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.json"
            output = Path(directory) / "output.json"
            source.write_text(json.dumps([{"scene": scene}]))
            subprocess.run([sys.executable, str(ROOT / "Game_MM2" / "MarioMaker_create_ascii_captions.py"),
                            "--dataset", str(source), "--tileset", str(TILESET),
                            "--output", str(output)], check=True, cwd=ROOT,
                           capture_output=True, text=True)
            self.assertEqual(json.loads(output.read_text())[0]["rule_based_caption"],
                             "two loose ground tiles.")


if __name__ == "__main__":
    unittest.main()
