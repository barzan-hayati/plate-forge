"""Ultralytics YOLO11 detector adapter."""

import time
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.engine.trainer import BaseTrainer

from plateforge.models.base import Detection, ObjectDetector, TrainingConfig

YOLO11_MODELS = ("yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x")


class YOLO11Detector(ObjectDetector):
    def train(self, config: TrainingConfig) -> Path:
        if config.model not in YOLO11_MODELS:
            choices = ", ".join(YOLO11_MODELS)
            raise ValueError(
                f"Unsupported YOLO11 model {config.model!r}; choose {choices}"
            )

        model_file = (
            f"{config.model}.pt" if config.pretrained else f"{config.model}.yaml"
        )
        model = YOLO(model_file)

        def pause_every_five_epochs(trainer: BaseTrainer) -> None:
            completed_epochs = trainer.epoch + 1
            if completed_epochs % 5 == 0 and completed_epochs < config.epochs:
                print(f"Pausing for 120 seconds after epoch {completed_epochs}...")
                time.sleep(120)

        model.add_callback("on_fit_epoch_end", pause_every_five_epochs)
        model.train(
            data=str(config.data),
            epochs=config.epochs,
            imgsz=config.image_size,
            batch=config.batch_size,
            device=self._resolve_device(config.device),
            workers=config.workers,
            pretrained=config.pretrained,
            project=str(config.project),
            name=config.run_name,
        )

        save_dir = Path(model.trainer.save_dir)
        best_checkpoint = save_dir / "weights" / "best.pt"
        if not best_checkpoint.is_file():
            raise FileNotFoundError(
                f"Training completed without the expected checkpoint: {best_checkpoint}"
            )
        return best_checkpoint

    def predict(
        self,
        weights: Path,
        source: str | Path,
        confidence: float = 0.25,
        device: str = "auto",
    ) -> list[Detection]:
        if not 0 <= confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")

        model = YOLO(str(weights))
        results = model.predict(
            source=str(source),
            conf=confidence,
            device=self._resolve_device(device),
            verbose=False,
        )
        detections: list[Detection] = []
        for result in results:
            if result.boxes is None:
                continue
            boxes = result.boxes
            for coordinates, score, class_id in zip(
                boxes.xyxy.cpu().tolist(),
                boxes.conf.cpu().tolist(),
                boxes.cls.cpu().tolist(),
            ):
                index = int(class_id)
                detections.append(
                    Detection(
                        x1=float(coordinates[0]),
                        y1=float(coordinates[1]),
                        x2=float(coordinates[2]),
                        y2=float(coordinates[3]),
                        confidence=float(score),
                        class_id=index,
                        label=str(result.names[index]),
                    )
                )
        return detections

    def evaluate(
        self,
        weights: Path,
        data: Path,
        split: str = "val",
        device: str = "auto",
    ) -> dict[str, float]:
        if split not in {"val", "test"}:
            raise ValueError("split must be 'val' or 'test'")

        model = YOLO(str(weights))
        metrics = model.val(
            data=str(data),
            split=split,
            device=self._resolve_device(device),
        )
        return {key: float(value) for key, value in metrics.results_dict.items()}

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "auto":
            return "0" if torch.cuda.is_available() else "cpu"
        return device
