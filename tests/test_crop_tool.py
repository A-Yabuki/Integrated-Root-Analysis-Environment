from pathlib import Path

import numpy as np
import pytest

from annotator.ui import crop_tool
from rootstats.img import transforms


def test_supported_image_format_is_case_insensitive() -> None:
    assert crop_tool.is_supported_image_format("sample.PNG")
    assert crop_tool.is_supported_image_format("sample.tiff")
    assert not crop_tool.is_supported_image_format("sample.txt")


def test_crop_images_writes_patches_to_destination(monkeypatch, tmp_path) -> None:
    source_dir = tmp_path / "source"
    destination_dir = tmp_path / "destination"
    source_dir.mkdir()
    source_path = source_dir / "image.png"
    source_path.touch()
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    patches = np.asarray([[image[:2, :2], image[2:, 2:]]])
    written_paths: list[str] = []
    chunk_options: list[bool] = []

    monkeypatch.setattr(crop_tool.cv2ext, "imread", lambda _path, _mode: image)

    def chunk(_image, _width, _height, *, padding=True):
        chunk_options.append(padding)
        return patches

    monkeypatch.setattr(crop_tool.transforms, "chunk", chunk)
    monkeypatch.setattr(crop_tool.cv2ext, "imwrite", lambda path, _image: written_paths.append(path))

    count = crop_tool.crop_images(str(source_dir), str(destination_dir), 2, padding=False)

    assert count == 2
    assert chunk_options == [False]
    assert written_paths == [
        str(destination_dir / "image_0.png"),
        str(destination_dir / "image_1.png"),
    ]
    assert all(Path(path).parent == destination_dir for path in written_paths)


def test_chunk_without_padding_overlaps_only_trailing_edges() -> None:
    image = np.arange(10 * 11, dtype=np.uint16).reshape(10, 11)

    patches = transforms.chunk(image, 4, 4, padding=False)

    assert patches.shape == (3, 3, 4, 4)
    assert np.array_equal(patches[0, 0], image[0:4, 0:4])
    assert np.array_equal(patches[1, 1], image[4:8, 4:8])
    assert np.array_equal(patches[2, 2], image[6:10, 7:11])


def test_chunk_without_padding_does_not_duplicate_exact_edges() -> None:
    image = np.arange(8 * 12, dtype=np.uint8).reshape(8, 12)

    patches = transforms.chunk(image, 4, 4, padding=False)

    assert patches.shape == (2, 3, 4, 4)


def test_chunk_with_padding_returns_requested_size_for_partial_edges() -> None:
    image = np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3)

    patches = transforms.chunk(image, 4, 4, padding=True)

    assert patches.shape == (2, 2, 4, 4, 3)


def test_chunk_without_padding_rejects_source_smaller_than_crop() -> None:
    image = np.zeros((3, 5), dtype=np.uint8)

    with pytest.raises(ValueError, match="cannot exceed"):
        transforms.chunk(image, 4, 4, padding=False)


def test_crop_tool_passes_disabled_padding_to_batch_processor(monkeypatch, tmp_path) -> None:
    _application = crop_tool.Qtw.QApplication.instance() or crop_tool.Qtw.QApplication([])
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    destination_dir = tmp_path / "destination"
    received: dict[str, object] = {}

    def crop_images(source: str, destination: str, size: int, *, padding: bool = True) -> int:
        received.update(source=source, destination=destination, size=size, padding=padding)
        return 0

    monkeypatch.setattr(crop_tool, "crop_images", crop_images)
    monkeypatch.setattr(crop_tool.Qtw.QMessageBox, "information", lambda *_args: None)
    tool = crop_tool.CropTool()
    assert tool._padding_checkbox.isChecked()
    tool._src_dir_lineedit.setText(str(source_dir))
    tool._dst_dir_lineedit.setText(str(destination_dir))
    tool._crop_size_edit.setText("128")
    tool._padding_checkbox.setChecked(False)

    tool.run()

    assert received == {
        "source": str(source_dir),
        "destination": str(destination_dir),
        "size": 128,
        "padding": False,
    }
    tool.close()
