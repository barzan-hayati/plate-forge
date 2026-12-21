"""Pascal VOC to YOLO dataset preparation."""

import logging
import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import yaml
from PIL import Image

LOGGER = logging.getLogger(__name__)
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
DEFAULT_SPLITS = {
    "train": Path("plate_img-train/train"),
    "val": Path("plate_img-validation/validation"),
    "test": Path("plate_img-test/test"),
}


class DatasetPreparationError(ValueError):
    """Raised when the VOC dataset cannot be converted safely."""


@dataclass(frozen=True)
class ConvertedAnnotation:
    labels: tuple[str, ...]
    clipped_boxes: int
    skipped_boxes: int


def _find_image(annotation_path: Path) -> Path:
    candidates = [
        annotation_path.with_suffix(extension)
        for extension in IMAGE_EXTENSIONS
        if annotation_path.with_suffix(extension).is_file()
    ]
    if len(candidates) != 1:
        raise DatasetPreparationError(
            f"Expected exactly one image for {annotation_path}, found {len(candidates)}"
        )
    return candidates[0]


def _object_names(annotation_path: Path) -> set[str]:
    try:
        root = ET.parse(annotation_path).getroot()
    except ET.ParseError as error:
        raise DatasetPreparationError(f"Invalid XML: {annotation_path}") from error
    names = {
        (element.findtext("name") or "").strip() for element in root.findall("object")
    }
    names.discard("")
    return names


def _convert_annotation(
    annotation_path: Path,
    image_path: Path,
    class_ids: Mapping[str, int],
) -> ConvertedAnnotation:
    try:
        root = ET.parse(annotation_path).getroot()
    except ET.ParseError as error:
        raise DatasetPreparationError(f"Invalid XML: {annotation_path}") from error

    with Image.open(image_path) as image:
        image_width, image_height = image.size
    if image_width < 1 or image_height < 1:
        raise DatasetPreparationError(f"Invalid image dimensions: {image_path}")

    labels: list[str] = []
    clipped_boxes = 0
    skipped_boxes = 0
    for obj in root.findall("object"):
        class_name = (obj.findtext("name") or "").strip()
        if class_name not in class_ids:
            raise DatasetPreparationError(
                f"Class {class_name!r} in {annotation_path} is not in the training class list"
            )
        box = obj.find("bndbox")
        if box is None:
            raise DatasetPreparationError(f"Missing bndbox in {annotation_path}")
        try:
            x1, y1, x2, y2 = (
                float(box.findtext(key, "nan"))
                for key in ("xmin", "ymin", "xmax", "ymax")
            )
        except ValueError as error:
            raise DatasetPreparationError(
                f"Non-numeric bounding box in {annotation_path}"
            ) from error
        if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
            raise DatasetPreparationError(
                f"Non-finite bounding box in {annotation_path}"
            )

        clipped = (
            max(0.0, x1),
            max(0.0, y1),
            min(float(image_width), x2),
            min(float(image_height), y2),
        )
        was_clipped = clipped != (x1, y1, x2, y2)
        x1, y1, x2, y2 = clipped
        if x1 >= x2 or y1 >= y2:
            skipped_boxes += 1
            continue
        if was_clipped:
            clipped_boxes += 1

        center_x = ((x1 + x2) / 2) / image_width
        center_y = ((y1 + y2) / 2) / image_height
        width = (x2 - x1) / image_width
        height = (y2 - y1) / image_height
        labels.append(
            f"{class_ids[class_name]} {center_x:.6f} {center_y:.6f} "
            f"{width:.6f} {height:.6f}"
        )

    return ConvertedAnnotation(tuple(labels), clipped_boxes, skipped_boxes)


def prepare_yolo_dataset(
    source_root: Path,
    output_root: Path,
    split_directories: Mapping[str, Path] = DEFAULT_SPLITS,
) -> Path:
    """Convert VOC XML files and symlink source images into a YOLO layout."""
    source_root = source_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    required_splits = {"train", "val", "test"}
    if set(split_directories) != required_splits:
        raise DatasetPreparationError(
            "split_directories must define exactly train, val, and test"
        )

    split_sources: dict[str, tuple[Path, list[Path]]] = {}
    for split_name, relative_dir in split_directories.items():
        split_source = (source_root / relative_dir).resolve()
        if not split_source.is_dir():
            raise DatasetPreparationError(f"Missing {split_name} split: {split_source}")
        annotations = sorted(split_source.glob("*.xml"))
        if not annotations:
            raise DatasetPreparationError(f"No XML annotations found in {split_source}")
        split_sources[split_name] = (split_source, annotations)

    training_annotations = split_sources["train"][1]
    class_names = sorted(
        {
            class_name
            for annotation in training_annotations
            for class_name in _object_names(annotation)
        }
    )
    if not class_names:
        raise DatasetPreparationError("No object classes found in training annotations")
    class_ids = {name: index for index, name in enumerate(class_names)}

    for split_name in ("val", "test"):
        unknown = {
            name
            for annotation in split_sources[split_name][1]
            for name in _object_names(annotation)
            if name not in class_ids
        }
        if unknown:
            raise DatasetPreparationError(
                f"{split_name} contains classes absent from train: {sorted(unknown)}"
            )

    totals = {
        split_name: {"images": 0, "clipped_boxes": 0, "skipped_boxes": 0}
        for split_name in required_splits
    }
    for split_name, (_, annotations) in split_sources.items():
        for annotation_path in annotations:
            image_path = _find_image(annotation_path)
            converted = _convert_annotation(annotation_path, image_path, class_ids)
            target_image_dir = output_root / "images" / split_name
            target_label_dir = output_root / "labels" / split_name
            target_image_dir.mkdir(parents=True, exist_ok=True)
            target_label_dir.mkdir(parents=True, exist_ok=True)

            target_image = target_image_dir / image_path.name
            if target_image.is_symlink():
                if target_image.resolve() != image_path.resolve():
                    raise DatasetPreparationError(
                        f"Existing image symlink points elsewhere: {target_image}"
                    )
            elif target_image.exists():
                raise DatasetPreparationError(
                    f"Refusing to overwrite an existing image: {target_image}"
                )
            else:
                os.symlink(image_path.resolve(), target_image)

            target_label = target_label_dir / f"{annotation_path.stem}.txt"
            label_content = "\n".join(converted.labels) + (
                "\n" if converted.labels else ""
            )
            if target_label.exists():
                if target_label.read_text(encoding="utf-8") != label_content:
                    raise DatasetPreparationError(
                        f"Refusing to overwrite an existing label file: {target_label}"
                    )
            else:
                target_label.write_text(label_content, encoding="utf-8")
            totals[split_name]["images"] += 1
            totals[split_name]["clipped_boxes"] += converted.clipped_boxes
            totals[split_name]["skipped_boxes"] += converted.skipped_boxes

    dataset_yaml = {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": class_names,
    }
    yaml_path = output_root / "data.yaml"
    yaml_content = yaml.safe_dump(dataset_yaml, allow_unicode=True, sort_keys=False)
    if yaml_path.exists():
        existing_yaml = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if existing_yaml != dataset_yaml:
            is_previous_generated_config = (
                isinstance(existing_yaml, dict)
                and set(existing_yaml) == set(dataset_yaml) | {"path"}
                and {
                    key: value for key, value in existing_yaml.items() if key != "path"
                }
                == dataset_yaml
            )
            if not is_previous_generated_config:
                raise DatasetPreparationError(
                    f"Refusing to overwrite an existing dataset configuration: {yaml_path}"
                )
            yaml_path.write_text(yaml_content, encoding="utf-8")
    else:
        yaml_path.write_text(yaml_content, encoding="utf-8")

    for split_name, counts in totals.items():
        LOGGER.info(
            "%s: %d images; %d clipped boxes; %d fully out-of-image boxes skipped",
            split_name,
            counts["images"],
            counts["clipped_boxes"],
            counts["skipped_boxes"],
        )
    return yaml_path
