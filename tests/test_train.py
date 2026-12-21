import sys
from pathlib import Path

from plateforge.models.base import TrainingConfig
from plateforge.train import main


def test_train_cli_runs_selected_models_with_separate_names(
    tmp_path: Path, monkeypatch
) -> None:
    data_path = tmp_path / "data.yaml"
    data_path.write_text("names: []\n", encoding="utf-8")
    configs: list[TrainingConfig] = []

    class FakeDetector:
        def train(self, config: TrainingConfig) -> Path:
            configs.append(config)
            return tmp_path / config.run_name / "weights" / "best.pt"

    monkeypatch.setattr(
        "plateforge.train.DetectorFactory.create", lambda _name: FakeDetector()
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "plateforge.train",
            "--data",
            str(data_path),
            "--models",
            "yolo11n",
            "yolo11m",
            "yolo11x",
            "--name",
            "comparison",
        ],
    )

    main()

    assert [config.model for config in configs] == [
        "yolo11n",
        "yolo11m",
        "yolo11x",
    ]
    assert [config.run_name for config in configs] == [
        "comparison-yolo11n",
        "comparison-yolo11m",
        "comparison-yolo11x",
    ]


def test_train_cli_keeps_single_model_run_name(tmp_path: Path, monkeypatch) -> None:
    data_path = tmp_path / "data.yaml"
    data_path.write_text("names: []\n", encoding="utf-8")
    configs: list[TrainingConfig] = []

    class FakeDetector:
        def train(self, config: TrainingConfig) -> Path:
            configs.append(config)
            return tmp_path / config.run_name / "weights" / "best.pt"

    monkeypatch.setattr(
        "plateforge.train.DetectorFactory.create", lambda _name: FakeDetector()
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "plateforge.train",
            "--data",
            str(data_path),
            "--model",
            "yolo11l",
            "--name",
            "large-model",
        ],
    )

    main()

    assert [(config.model, config.run_name) for config in configs] == [
        ("yolo11l", "large-model")
    ]
