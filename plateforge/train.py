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
    model_options = parser.add_mutually_exclusive_group()
    model_options.add_argument(
        "--model",
        choices=YOLO11_MODELS,
        default="yolo11s",
        help="YOLO11 model to train (default: yolo11s).",
    )
    model_options.add_argument(
        "--models",
        nargs="+",
        choices=YOLO11_MODELS,
        help="Train multiple YOLO11 models sequentially.",
    )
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
    parser.add_argument(
        "--device", default="auto", help="'auto', 'cpu', or CUDA id such as '0'."
    )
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

    models = args.models or [args.model]
    if len(models) != len(set(models)):
        parser.error("--models cannot contain duplicate model names")

    for model_name in models:
        run_name = f"{args.name}-{model_name}" if len(models) > 1 else args.name
        config = TrainingConfig(
            data=args.data,
            model=model_name,
            epochs=args.epochs,
            image_size=args.imgsz,
            batch_size=args.batch,
            device=args.device,
            workers=args.workers,
            pretrained=not args.from_scratch,
            project=args.project,
            run_name=run_name,
        )
        detector = DetectorFactory.create(args.detector)
        checkpoint = detector.train(config)
        if len(models) > 1:
            print(f"{model_name} best checkpoint: {checkpoint}")
        else:
            print(f"Best checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
