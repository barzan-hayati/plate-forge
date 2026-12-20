"""Prepare the supplied Pascal VOC dataset for YOLO training."""

import argparse
import logging
from pathlib import Path

from plateforge.dataset import DEFAULT_SPLITS, prepare_yolo_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("~/Documents/plates/plate_im"),
        help="Root containing the train, validation, and test source folders.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "plate_detection",
        help="Directory for generated YOLO labels, image symlinks, and data.yaml.",
    )
    for split_name, default_path in DEFAULT_SPLITS.items():
        parser.add_argument(
            f"--{split_name}-dir",
            type=Path,
            default=default_path,
            help=f"{split_name} directory relative to --source-root.",
        )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    data_yaml = prepare_yolo_dataset(
        args.source_root,
        args.output_root,
        {
            "train": args.train_dir,
            "val": args.val_dir,
            "test": args.test_dir,
        },
    )
    print(f"YOLO dataset configuration: {data_yaml}")


if __name__ == "__main__":
    main()
