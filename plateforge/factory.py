"""Named detector construction for interchangeable model backends."""

from typing import ClassVar

from plateforge.models.base import ObjectDetector
from plateforge.models.yolo11 import YOLO11Detector


class DetectorFactory:
    _detectors: ClassVar[dict[str, type[ObjectDetector]]] = {}

    @classmethod
    def register(cls, name: str, detector_type: type[ObjectDetector]) -> None:
        normalized_name = name.strip().lower()
        if not normalized_name:
            raise ValueError("Detector name cannot be empty")
        if not issubclass(detector_type, ObjectDetector):
            raise TypeError("Detector implementations must inherit ObjectDetector")
        if normalized_name in cls._detectors:
            raise ValueError(f"Detector {normalized_name!r} is already registered")
        cls._detectors[normalized_name] = detector_type

    @classmethod
    def create(cls, name: str) -> ObjectDetector:
        normalized_name = name.strip().lower()
        try:
            detector_type = cls._detectors[normalized_name]
        except KeyError as error:
            available = ", ".join(sorted(cls._detectors)) or "(none)"
            raise ValueError(
                f"Unknown detector {name!r}. Registered detectors: {available}"
            ) from error
        return detector_type()


DetectorFactory.register("yolo11", YOLO11Detector)
