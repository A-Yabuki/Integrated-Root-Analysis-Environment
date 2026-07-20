from pathlib import Path

import numpy as np

from annotator.ui import crop_tool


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
    patches = [image[:2, :2], image[2:, 2:]]
    written_paths: list[str] = []

    monkeypatch.setattr(crop_tool.cv2ext, "imread", lambda _path, _mode: image)
    monkeypatch.setattr(crop_tool.transforms, "crop", lambda _image, _width, _height: patches)
    monkeypatch.setattr(crop_tool.cv2ext, "imwrite", lambda path, _image: written_paths.append(path))

    count = crop_tool.crop_images(str(source_dir), str(destination_dir), 2)

    assert count == 2
    assert written_paths == [
        str(destination_dir / "image_0.png"),
        str(destination_dir / "image_1.png"),
    ]
    assert all(Path(path).parent == destination_dir for path in written_paths)
