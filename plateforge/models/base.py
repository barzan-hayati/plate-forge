"""Shared detector contract and training configuration."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainingConfig:
    data: Path
    model: str = "yolo11s"
    epochs: int = 100
    image_size: int = 640
    batch_size: int = 8
    device: str = "auto"
    workers: int = 4
    pretrained: bool = True
    project: Path = Path("runs")
    run_name: str = "character-detection"

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be at least 1")
        if self.image_size < 1:
            raise ValueError("image_size must be at least 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if self.workers < 0:
            raise ValueError("workers cannot be negative")


@dataclass(frozen=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    label: str


class ObjectDetector(ABC):
    """Backend-neutral contract for training and using object detectors."""

    @abstractmethod
    def train(self, config: TrainingConfig) -> Path:
        """Train the detector and return the best checkpoint path."""

    @abstractmethod
    def predict(
        self,
        weights: Path,
        source: str | Path,
        confidence: float = 0.25,
        device: str = "auto",
    ) -> list[Detection]:
        """Detect objects in one image or another backend-supported source."""

    @abstractmethod
    def evaluate(
        self,
        weights: Path,
        data: Path,
        split: str = "val",
        device: str = "auto",
    ) -> dict[str, float]:
        """Evaluate a checkpoint and return scalar metrics."""
