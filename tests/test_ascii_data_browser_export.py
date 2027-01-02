import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ascii_data_browser import TileViewer


class SceneExportTests(unittest.TestCase):
    def make_viewer(self, sample, *, show_prompt=False):
        return SimpleNamespace(
            dataset=[{"scene": [[0]]}, sample],
            regenerated_captions={},
            current_sample_idx=1,
            dataset_path="levels.json",
            id_to_char={0: "-", 1: "X"},
            show_prompt=show_prompt,
            attr_var=Mock(get=Mock(return_value="captions")),
            caption_text=Mock(get=Mock(return_value="Selected caption.")),
            game=Mock(get=Mock(return_value="MM2")),
        )

    def test_export_preserves_full_scene_and_current_sample_metadata(self):
        sample = {
            "scene": [[0, 1, 99]] * 16,
            "captions": ["First.", "Selected caption."],
            "data": {"theme": "snow"},
            "details": {"First.": [[0, 0]]},
        }
        viewer = self.make_viewer(sample)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.txt"
            with patch("ascii_data_browser.filedialog.asksaveasfilename", return_value=str(path)), \
                 patch("ascii_data_browser.messagebox.showinfo") as success:
                TileViewer.export_current_scene(viewer)
            text = path.read_text(encoding="utf-8")
        self.assertEqual(text.split("\n\n", 1)[0].splitlines(), ["-X?"] * 16)
        self.assertIn("Sample: 2 / 2", text)
        self.assertIn("Game: MM2", text)
        self.assertIn("Displayed text (captions):\nSelected caption.", text)
        self.assertIn('"theme": "snow"', text)
        self.assertIn('"First."', text)
        self.assertNotIn('"details"', text)
        success.assert_called_once()

    def test_export_labels_prompt_and_keeps_stored_caption(self):
        viewer = self.make_viewer(
            {"scene": [[1]], "prompt": "Prompt", "caption": "Stored caption."},
            show_prompt=True,
        )
        viewer.caption_text.get.return_value = "Prompt"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.txt"
            with patch("ascii_data_browser.filedialog.asksaveasfilename", return_value=str(path)), \
                 patch("ascii_data_browser.messagebox.showinfo"):
                TileViewer.export_current_scene(viewer)
            text = path.read_text(encoding="utf-8")
        self.assertIn("Displayed text (prompt):\nPrompt", text)
        self.assertIn('"caption": "Stored caption."', text)

    def test_regenerated_caption_is_exported_for_its_scene_even_with_prompt_shown(self):
        viewer = self.make_viewer(
            {"scene": [[1]], "prompt": "Prompt", "caption": "Stored caption."},
            show_prompt=True,
        )
        viewer.caption_text.get.return_value = "Prompt"
        viewer._game_config = Mock(return_value={
            "is_lode_runner": False, "is_megaman": False, "is_mario": True,
        })
        viewer.char_to_id = {}
        viewer.tile_descriptors = {}
        viewer.describe_absence = Mock(get=Mock(return_value=False))
        viewer.redraw = Mock()
        with patch("ascii_data_browser.assign_caption", side_effect=[
            ("First regeneration.", {}), ("Latest regeneration.", {}),
        ]):
            TileViewer.regenerate_caption(viewer)
            TileViewer.regenerate_caption(viewer)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.txt"
            with patch("ascii_data_browser.filedialog.asksaveasfilename", return_value=str(path)), \
                 patch("ascii_data_browser.messagebox.showinfo"):
                TileViewer.export_current_scene(viewer)
                text = path.read_text(encoding="utf-8")
                viewer.current_sample_idx = 0
                TileViewer.export_current_scene(viewer)
                other_text = path.read_text(encoding="utf-8")
        self.assertIn("Displayed text (prompt):\nPrompt", text)
        self.assertIn("Regenerated caption:\nLatest regeneration.", text)
        self.assertNotIn("First regeneration.", text)
        self.assertNotIn("Regenerated caption:", other_text)

    def test_cancel_and_write_error(self):
        viewer = self.make_viewer({"scene": [[0]]})
        with patch("ascii_data_browser.filedialog.asksaveasfilename", return_value=""), \
             patch("ascii_data_browser.messagebox.showinfo") as success:
            TileViewer.export_current_scene(viewer)
            success.assert_not_called()
        with patch("ascii_data_browser.filedialog.asksaveasfilename", return_value="scene.txt"), \
             patch("builtins.open", side_effect=OSError("cannot write")), \
             patch("ascii_data_browser.messagebox.showerror") as error, \
             patch("ascii_data_browser.messagebox.showinfo") as success:
            TileViewer.export_current_scene(viewer)
            error.assert_called_once()
            self.assertIn("cannot write", error.call_args.args[1])
            success.assert_not_called()

    def test_no_dataset_reports_error(self):
        viewer = SimpleNamespace(dataset=[])
        with patch("ascii_data_browser.messagebox.showerror") as error, \
             patch("ascii_data_browser.filedialog.asksaveasfilename") as dialog:
            TileViewer.export_current_scene(viewer)
            error.assert_called_once()
            dialog.assert_not_called()


if __name__ == "__main__":
    unittest.main()
