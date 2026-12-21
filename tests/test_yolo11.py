from pathlib import Path
from types import SimpleNamespace

from plateforge.models.base import TrainingConfig
from plateforge.models.yolo11 import YOLO11Detector


def test_training_pauses_120_seconds_every_five_epochs(
    tmp_path: Path, monkeypatch
) -> None:
    sleeps: list[int] = []

    class FakeYOLO:
        def __init__(self, _model_file: str) -> None:
            self.trainer = SimpleNamespace(save_dir=tmp_path)

        def add_callback(self, event: str, callback) -> None:
            assert event == "on_fit_epoch_end"
            self.callback = callback

        def train(self, **kwargs) -> None:
            checkpoint = tmp_path / "weights" / "best.pt"
            checkpoint.parent.mkdir()
            checkpoint.touch()
            for epoch in range(kwargs["epochs"]):
                self.trainer.epoch = epoch
                self.callback(self.trainer)

    monkeypatch.setattr("plateforge.models.yolo11.YOLO", FakeYOLO)
    monkeypatch.setattr("plateforge.models.yolo11.time.sleep", sleeps.append)

    checkpoint = YOLO11Detector().train(
        TrainingConfig(data=tmp_path / "data.yaml", epochs=11)
    )

    assert checkpoint == tmp_path / "weights" / "best.pt"
    assert sleeps == [120, 120]
