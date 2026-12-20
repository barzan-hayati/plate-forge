"""PlateForge object-detection training package."""

from plateforge.factory import DetectorFactory
from plateforge.models.base import Detection, ObjectDetector, TrainingConfig

__all__ = ["Detection", "DetectorFactory", "ObjectDetector", "TrainingConfig"]
