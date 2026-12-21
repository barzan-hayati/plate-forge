import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml
from PIL import Image

from plateforge.dataset import (
    DatasetPreparationError,
    _convert_annotation,
    prepare_yolo_dataset,
)


def _write_annotation(
    path: Path, objects: list[tuple[str, tuple[int, int, int, int]]]
) -> None:
    root = ET.Element("annotation")
    for name, coordinates in objects:
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = name
        box = ET.SubElement(obj, "bndbox")
        for key, value in zip(("xmin", "ymin", "xmax", "ymax"), coordinates):
            ET.SubElement(box, key).text = str(value)
    ET.ElementTree(root).write(path, encoding="utf-8")


def test_convert_annotation_clips_and_skips_out_of_image_boxes(tmp_path: Path) -> None:
    image_path = tmp_path / "sample.jpg"
    annotation_path = tmp_path / "sample.xml"
    Image.new("RGB", (100, 50)).save(image_path)
    _write_annotation(
        annotation_path,
        [("digit", (-5, 10, 40, 60)), ("letter", (110, 10, 120, 20))],
    )

    converted = _convert_annotation(
        annotation_path, image_path, {"digit": 0, "letter": 1}
    )

    assert converted.labels == ("0 0.200000 0.600000 0.400000 0.800000",)
    assert converted.clipped_boxes == 1
    assert converted.skipped_boxes == 1


def test_prepare_yolo_dataset_derives_classes_and_preserves_images(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "voc"
    output_root = tmp_path / "prepared"
    split_dirs = {
        "train": Path("train"),
        "val": Path("val"),
        "test": Path("test"),
    }
    samples = {
        "train": [("letter", (30, 15, 50, 35)), ("digit", (10, 5, 30, 25))],
        "val": [("digit", (20, 10, 40, 30))],
        "test": [("letter", (30, 15, 50, 35))],
    }
    for split, relative_dir in split_dirs.items():
        folder = source_root / relative_dir
        folder.mkdir(parents=True)
        Image.new("RGB", (100, 50), color="white").save(folder / "sample.jpg")
        _write_annotation(folder / "sample.xml", samples[split])

    yaml_path = prepare_yolo_dataset(source_root, output_root, split_dirs)
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))

    assert data["names"] == ["digit", "letter"]
    assert (output_root / "images/train/sample.jpg").is_symlink()
    assert (output_root / "images/train/sample.jpg").resolve().is_file()
    assert (output_root / "labels/train/sample.txt").read_text(
        encoding="utf-8"
    ).splitlines() == [
        "1 0.400000 0.500000 0.200000 0.400000",
        "0 0.200000 0.300000 0.200000 0.400000",
    ]


def test_prepare_yolo_dataset_rejects_validation_only_classes(tmp_path: Path) -> None:
    source_root = tmp_path / "voc"
    split_dirs = {
        "train": Path("train"),
        "val": Path("val"),
        "test": Path("test"),
    }
    for split, relative_dir in split_dirs.items():
        folder = source_root / relative_dir
        folder.mkdir(parents=True)
        Image.new("RGB", (100, 50)).save(folder / "sample.jpg")
        name = "unknown" if split == "val" else "digit"
        _write_annotation(folder / "sample.xml", [(name, (10, 5, 30, 25))])

    with pytest.raises(DatasetPreparationError, match="absent from train"):
        prepare_yolo_dataset(source_root, tmp_path / "prepared", split_dirs)


def test_prepare_yolo_dataset_repairs_old_absolute_root_after_move(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "voc"
    output_root = tmp_path / "prepared"
    split_dirs = {
        "train": Path("train"),
        "val": Path("val"),
        "test": Path("test"),
    }
    for split, relative_dir in split_dirs.items():
        folder = source_root / relative_dir
        folder.mkdir(parents=True)
        Image.new("RGB", (100, 50)).save(folder / "sample.jpg")
        _write_annotation(folder / "sample.xml", [("digit", (10, 5, 30, 25))])

    yaml_path = prepare_yolo_dataset(source_root, output_root, split_dirs)
    old_config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    old_config["path"] = "/previous/project/location"
    yaml_path.write_text(yaml.safe_dump(old_config), encoding="utf-8")

    prepare_yolo_dataset(source_root, output_root, split_dirs)

    repaired_config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert "path" not in repaired_config
    assert repaired_config["train"] == "images/train"
