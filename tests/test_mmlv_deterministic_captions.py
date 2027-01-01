import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from captions.MMLV_caption_match import check_dataset
from captions.util import extract_tileset
from MMLV_create_ascii_captions import CAPTIONER_VERSION, assign_caption, save_level_data


ROOT = Path(__file__).resolve().parents[1]
TILESET = ROOT / "Game_MMLV" / "MMLV.json"


class MMLVDeterministicCaptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.id_to_char, cls.char_to_id, cls.descriptors = extract_tileset(TILESET)

    def scene(self, char="-"):
        return [[self.char_to_id[char]] * 16 for _ in range(16)]

    def caption(self, scene, locations=True, absence=False, **kwargs):
        return assign_caption(scene, self.id_to_char, self.char_to_id, self.descriptors,
                              locations, absence, **kwargs)

    def test_empty_scene_floor_analysis_and_details(self):
        for char in ("-", "@"):
            with self.subTest(char=char):
                caption, details = self.caption(self.scene(char), return_details=True)
                self.assertEqual(caption, "no floor.")
                self.assertEqual(details, {"no floor.": []})
                self.assertIn("no floor.", self.caption(self.scene(char), absence=True))

    def test_named_features_and_floor_are_not_replaced_by_fallback(self):
        for char, phrase in (("T", "teleporter"), ("D", "boss door"), ("K", "key")):
            with self.subTest(char=char):
                scene = self.scene()
                scene[5][5] = self.char_to_id[char]
                for locations in (False, True):
                    self.assertIn(phrase, self.caption(scene, locations))
                    self.assertNotEqual(self.caption(scene, locations), "no floor.")
        scene = self.scene()
        scene[-1] = [self.char_to_id["#"]] * 16
        self.assertEqual(self.caption(scene), "full floor.")

    def test_dataset_modes_and_compatibility(self):
        entries = [{"scene": self.scene(), "deterministic_captions": [""],
                    "other_captions": ["preserved"]}]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output.json"
            for mode in ("keyed", "legacy"):
                with self.subTest(mode=mode):
                    save_level_data(entries, TILESET, output, caption_mode=mode,
                                    caption_key="deterministic_captions")
                    result = json.loads(output.read_text())
                    key = "deterministic_captions" if mode == "keyed" else "caption"
                    self.assertEqual(result[0][key], ["no floor."] if mode == "keyed" else "no floor.")
                    self.assertEqual(result[0]["other_captions"], ["preserved"])
                    self.assertEqual(result[0]["caption_version"], CAPTIONER_VERSION)

    def test_keyed_default_is_single_rule_based_caption(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output.json"
            save_level_data([{"scene": self.scene()}], TILESET, output, caption_mode="keyed")
            entry = json.loads(output.read_text())[0]
        self.assertEqual(entry["rule_based_caption"], "no floor.")
        self.assertEqual(check_dataset([entry], TILESET, sample=0)["captions"], 1)

    def test_caption_checker_keeps_absence_descriptions(self):
        scene = self.scene()
        scene[5][5] = self.char_to_id["T"]
        caption = self.caption(scene, locations=False, absence=True)
        self.assertIn("no floor.", caption)
        report = check_dataset([{"scene": scene, "deterministic_captions": [caption]}],
                               TILESET, sample=0)
        self.assertEqual(report["status"], "compatible")

    def test_documented_cli_recaptions_mmlv_features(self):
        scene = self.scene()
        scene[5][5] = self.char_to_id["T"]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.json"
            output = Path(directory) / "output.json"
            source.write_text(json.dumps([{"scene": scene, "deterministic_captions": [""]},
                                          {"scene": self.scene()}]))
            subprocess.run([sys.executable, str(ROOT / "MMLV_create_ascii_captions.py"),
                            "--dataset", str(source), "--tileset", str(TILESET),
                            "--output", str(output), "--caption-mode", "keyed",
                            "--caption-key", "deterministic_captions"], check=True, cwd=ROOT,
                           capture_output=True, text=True)
            result = json.loads(output.read_text())
            self.assertIn("teleporter", result[0]["deterministic_captions"][0])
            self.assertEqual(result[1]["deterministic_captions"], ["no floor."])


if __name__ == "__main__":
    unittest.main()
