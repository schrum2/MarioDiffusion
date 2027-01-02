import json
import tempfile
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

from ascii_data_browser import TileViewer


class SceneEditingTests(unittest.TestCase):
    def make_viewer(self, dataset, source_path, *, bare=False):
        viewer = SimpleNamespace(
            dataset=dataset,
            dataset_path=str(source_path),
            bare_scene_dataset=bare,
            regenerated_captions={},
            unsaved_changes=False,
            current_sample_idx=0,
            added_sample_indexes=[0, 1, 0],
            composed_thumbnails=[None, None, None],
            id_to_char={0: "-", 1: "X"},
            char_to_id={"-": 0, "X": 1},
            tile_descriptors={},
            game=Mock(get=Mock(return_value="Mario")),
            show_real=True,
            show_real_var=Mock(),
            redraw=Mock(),
            redraw_composed_thumbnails=Mock(),
            _make_thumbnail=Mock(side_effect=lambda scene: str(scene)),
        )
        viewer._apply_scene_edit = MethodType(TileViewer._apply_scene_edit, viewer)
        viewer._open_scene_editor = MethodType(TileViewer._open_scene_editor, viewer)
        return viewer

    def test_edit_multiple_scenes_and_save_new_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.json"
            target = Path(directory) / "edited.json"
            original = [
                {"scene": [[0]], "caption": "Original.", "details": {"old": [[0, 0]]}},
                {"scene": [[1]], "name": "second"},
            ]
            source.write_text(json.dumps(original), encoding="utf-8")
            viewer = self.make_viewer(json.loads(source.read_text(encoding="utf-8")), source)
            viewer.regenerated_captions[0] = "Old regeneration."

            with patch("ascii_data_browser.tk.Toplevel"), \
                 patch("ascii_data_browser.LevelEditor") as editor, \
                 patch("ascii_data_browser.messagebox.showinfo"):
                TileViewer.edit_current_scene(viewer)
                first_callback = editor.call_args.kwargs["on_save"]
                viewer.current_sample_idx = 1
                TileViewer.edit_current_scene(viewer)
                second_callback = editor.call_args.kwargs["on_save"]
                first_callback([[1]])
                second_callback([[0]])

                self.assertEqual(viewer.dataset[0]["scene"], [[1]])
                self.assertEqual(viewer.dataset[1]["scene"], [[0]])
                self.assertNotIn("details", viewer.dataset[0])
                self.assertNotIn(0, viewer.regenerated_captions)
                self.assertEqual(viewer._make_thumbnail.call_count, 3)
                self.assertTrue(viewer.unsaved_changes)

                viewer.dataset[0]["rule_based_caption"] = "Regenerated."
                viewer.dataset[0]["details"] = {"Regenerated.": {(0, 0)}}
                with patch("ascii_data_browser.filedialog.asksaveasfilename", return_value=str(target)):
                    TileViewer.save_dataset_as(viewer)
            saved = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(json.loads(source.read_text(encoding="utf-8")), original)
            self.assertEqual([entry["scene"] for entry in saved], [[[1]], [[0]]])
            self.assertEqual(saved[0]["rule_based_caption"], "Regenerated.")
            self.assertEqual(saved[0]["details"], {"Regenerated.": [[0, 0]]})
            self.assertEqual(saved[1]["name"], "second")
            self.assertFalse(viewer.unsaved_changes)

    def test_editor_rejects_stale_dataset_and_unchanged_edit(self):
        viewer = self.make_viewer([{"scene": [[0]]}], "input.json")
        viewer.added_sample_indexes = []
        viewer.composed_thumbnails = []
        with patch("ascii_data_browser.tk.Toplevel"), \
             patch("ascii_data_browser.LevelEditor") as editor, \
             patch("ascii_data_browser.messagebox.showinfo") as info, \
             patch("ascii_data_browser.messagebox.showerror") as error:
            TileViewer.edit_current_scene(viewer)
            callback = editor.call_args.kwargs["on_save"]
            callback([[0]])
            self.assertFalse(viewer.unsaved_changes)
            info.assert_not_called()
            viewer.dataset = [{"scene": [[0]]}]
            callback([[1]])
            self.assertEqual(viewer.dataset[0]["scene"], [[0]])
            error.assert_called_once()

    def test_editor_rejects_an_outdated_scene(self):
        viewer = self.make_viewer([{"scene": [[0]]}], "input.json")
        with patch("ascii_data_browser.tk.Toplevel"), \
             patch("ascii_data_browser.LevelEditor") as editor, \
             patch("ascii_data_browser.messagebox.showerror") as error:
            TileViewer.edit_current_scene(viewer)
            callback = editor.call_args.kwargs["on_save"]
            viewer.dataset[0]["scene"] = [[2]]
            callback([[1]])
            self.assertEqual(viewer.dataset[0]["scene"], [[2]])
            error.assert_called_once()

    def test_save_rejects_source_and_preserves_bare_scene_format(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.json"
            target = Path(directory) / "edited.json"
            source.write_text("[[[0]]]", encoding="utf-8")
            viewer = self.make_viewer([{"scene": [[1]]}], source, bare=True)
            viewer.unsaved_changes = True
            viewer.regenerated_captions[0] = "Caption."
            with patch("ascii_data_browser.filedialog.asksaveasfilename", return_value=str(source)), \
                 patch("ascii_data_browser.messagebox.showerror") as error:
                TileViewer.save_dataset_as(viewer)
                error.assert_called_once()
            self.assertEqual(source.read_text(encoding="utf-8"), "[[[0]]]")
            with patch("ascii_data_browser.filedialog.asksaveasfilename", return_value=str(target)), \
                 patch("ascii_data_browser.messagebox.askyesno", return_value=False), \
                 patch("ascii_data_browser.messagebox.showinfo"):
                TileViewer.save_dataset_as(viewer)
                self.assertFalse(target.exists())
            with patch("ascii_data_browser.filedialog.asksaveasfilename", return_value=str(target)), \
                 patch("ascii_data_browser.messagebox.askyesno", return_value=True), \
                 patch("ascii_data_browser.messagebox.showinfo"):
                TileViewer.save_dataset_as(viewer)
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), [[[1]]])
            self.assertTrue(viewer.unsaved_changes)

    def test_cancelled_reload_keeps_in_memory_edits(self):
        viewer = self.make_viewer([{"scene": [[1]]}], "input.json")
        viewer.unsaved_changes = True
        viewer._confirm_discard_changes = MethodType(TileViewer._confirm_discard_changes, viewer)
        with patch("ascii_data_browser.messagebox.askyesno", return_value=False):
            self.assertFalse(TileViewer.load_files_from_paths(viewer, "other.json", "tiles.json"))
        self.assertEqual(viewer.dataset, [{"scene": [[1]]}])
        self.assertEqual(viewer.dataset_path, "input.json")

    def test_write_failure_preserves_existing_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.json"
            target = Path(directory) / "edited.json"
            source.write_text("original", encoding="utf-8")
            target.write_text("previous output", encoding="utf-8")
            viewer = self.make_viewer([{"scene": [[1]]}], source)
            viewer.unsaved_changes = True
            with patch("ascii_data_browser.filedialog.asksaveasfilename", return_value=str(target)), \
                 patch("ascii_data_browser.json.dump", side_effect=ValueError("invalid metadata")), \
                 patch("ascii_data_browser.messagebox.showerror") as error:
                TileViewer.save_dataset_as(viewer)
            error.assert_called_once()
            self.assertEqual(target.read_text(encoding="utf-8"), "previous output")
            self.assertEqual(sorted(path.name for path in Path(directory).iterdir()),
                             ["edited.json", "input.json"])
            self.assertTrue(viewer.unsaved_changes)

    def test_reloaded_caption_coordinates_highlight_tiles(self):
        viewer = self.make_viewer([], "input.json")
        viewer.font_size = 12
        viewer.tile_size = 20
        viewer.canvas = Mock()
        viewer.show_ids = Mock(get=Mock(return_value=False))
        viewer.create_triangle_coords = Mock(return_value=[[(0, 0), (1, 0), (1, 1)]])
        sample = {"scene": [[0]], "details": {"caption.": [[0, 0]]}}
        TileViewer._draw_grid_view(viewer, sample, {"caption.": "#123456"})
        viewer.canvas.create_polygon.assert_called_once()


if __name__ == "__main__":
    unittest.main()
