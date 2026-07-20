from pathlib import Path

from rootstats.ml.run.progress import CsvTrainingProgressWriter
from rootstats.utils.transfer import Packet, PacketData, PacketHeader


def test_csv_training_progress_writer_creates_header_and_rows(tmp_path: Path) -> None:
    path = tmp_path / "training_progress.csv"
    writer = CsvTrainingProgressWriter(path)
    writer.update(Packet(PacketHeader("TrainingProgress", 1, partial=True), PacketData({"Epoch": 1, "T_Loss": 0.2})))
    writer.update(Packet(PacketHeader("TrainingProgress", 2, partial=True), PacketData({"Epoch": 2, "T_Loss": 0.1})))

    assert path.read_text(encoding="utf-8").splitlines() == ["Epoch,T_Loss", "1,0.2", "2,0.1"]
