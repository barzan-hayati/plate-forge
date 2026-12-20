"""Train a selected object-detection backend."""

import argparse
from pathlib import Path

from plateforge.factory import DetectorFactory
from plateforge.models.base import TrainingConfig
from plateforge.models.yolo11 import YOLO11_MODELS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--detector",
        default="yolo11",
        help="Registered backend name (currently: yolo11).",
    )
    parser.add_argument("--model", choices=YOLO11_MODELS, default="yolo11s")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "data"
        / "plate_detection"
        / "data.yaml",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', or CUDA id such as '0'.")
    parser.add_argument("--project", type=Path, default=Path("runs"))
    parser.add_argument("--name", default="character-detection")
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        help="Initialize the YOLO11 architecture without pretrained weights.",
    )
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(
            f"Dataset config not found at {args.data}. Run "
            "'python -m plateforge.prepare_dataset' first."
        )

    config = TrainingConfig(
        data=args.data,
        model=args.model,
        epochs=args.epochs,
        image_size=args.imgsz,
        batch_size=args.batch,
        device=args.device,
        workers=args.workers,
        pretrained=not args.from_scratch,
        project=args.project,
        run_name=args.name,
    )
    detector = DetectorFactory.create(args.detector)
    checkpoint = detector.train(config)
    print(f"Best checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
