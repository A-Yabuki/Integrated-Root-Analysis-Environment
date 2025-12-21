from dataclasses import dataclass
from pathlib import Path
import sys
from threading import Thread
from typing import Sequence

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication
import torch
import torch.nn as nn

from lib.abc.jsonmodel import JsonModel
from lib.ml.models.data import MLClass
from lib.img import cv2ext
from lib.logic.stats import OnlineStats
from lib.ml.models.data import IDataLoader, MatMLData, Normalization, SupervisedMLData, SupervisedMLDataset, SupervisedImageDataTransform
from lib.ml.modules.mobilenet import MobileNetV3Small
from lib.ml.modules.deeplabv3plus import DeepLabV3Plus, BackboneType
from lib.ml.trainer.trainer import SemanticSegmentationTrainer
from lib.ml.trainer.validator import SemanticSegmentationValidator
from lib.utils.env import get_cpu_affinity
from lib.utils.cache import DiskCacheManager
from lib.utils.transfer import DataPublisher, Packet
from lib.ui.widgets.graph_viewer import OnlineLineChart, GraphViewer
from lib.ui.components.notif import QtUpdateNotifier
from lib.utils.parallel import exec_parallel
from lib.img.colour import color_to_bgr, binarize


from lib.utils.transfer import DataSubscriber, Packet
from pathlib import Path
import numpy as np
import numpy.typing as npt
import pandas as pd
from typing import Optional
from lib.utils.path import append_datetime_suffix
from lib.ui.utils import cli_utils
from lib.ml.trainer.trainer import DataFramePacketData
from lib.ml.models.data import ImageMLData


class DataLoader(IDataLoader):
    def __init__(self, classes, use_disk_cache, cache_dir):
        self._colors = [(cls.value, color_to_bgr(cls.color)) for cls in classes]
        self._use_disk_cache = use_disk_cache
        self._cache_manager = DiskCacheManager(cache_dir)

    def load(self, data_path: Path, label_path: Path) -> SupervisedMLData:
        img = cv2ext.imread(str(data_path), cv2.IMREAD_COLOR_BGR)
        label = cv2ext.imread(str(label_path), cv2.IMREAD_COLOR_BGR)
        l = np.zeros(label.shape[:2])
        for value, color in self._colors:
            tmp = binarize(label, color, color)
            tmp[tmp!=0] = value
        mlimg = MatMLData(img, use_disk_cache=self._use_disk_cache, cache_manager=self._cache_manager)
        mllabel = MatMLData(l, use_disk_cache=self._use_disk_cache, cache_manager=self._cache_manager)
        mldata = SupervisedMLData(mlimg, mllabel, use_disk_cache=self._use_disk_cache, cache_manager=self._cache_manager)
        mldata.compress()
        return mldata


class CsvWriter(DataSubscriber):
    """
    Subscriber implementation for CSV file output.

    Writes received data updates to a CSV file, handling both complete
    and partial updates appropriately.

    Parameters
    ----------
    filename : Path
        The path where the CSV file will be saved
    sep : str, optional
        The separator to use in the CSV file, by default '.'

    Methods
    -------
    update(data: Packet)
        Write received data to CSV file
    """
    
    def __init__(self, filename: Path, sep=','):
        """
        Initialize the CSV writer.

        Parameters
        ----------
        filename : Path
            Path to the output CSV file
        sep : str, optional
            CSV field separator, by default ','
        """
        self.filename = filename
        self.tmp_filename = filename
        self.sep = sep
    
    def update(self, packet: Packet) -> None:
        """
        Write data to CSV file.

        Handles both partial updates (append mode) and full updates
        (overwrite mode).

        Parameters
        ----------
        packet : Packet
            The data packet to write to the CSV file
        """
        if isinstance(packet.data, DataFramePacketData) is False:
            return  # Ignore non-DataFrame packets

        if packet.header.seq_no == 0 or not self.filename.exists():
            self.tmp_filename = append_datetime_suffix(self.filename, packet.header.timestamp)
            packet.data.data.to_csv(str(self.tmp_filename), index=False, sep=self.sep)

        else:
            # Append only new data without header
            packet.data.data.to_csv(str(self.tmp_filename), mode="a", header=False, index=False, sep=self.sep)


class ConsoleWriter(DataSubscriber):
    """
    A concrete implementation of DataSubscriber that writes data to the console.

    This class receives data updates and prints them to the console in a formatted way,
    with options to display only the most recent entries.

    Parameters
    ----------
    show_last_n : Optional[int], optional
        Number of last rows to display. If None, shows all rows. Default is 1.

    Attributes
    ----------
    show_last_n : int
        Number of rows to display in console
    data : pd.DataFrame | None
        Stored DataFrame for maintaining state between updates

    Methods
    -------
    update(data: Packet)
        Display the received data in the console
    """

    def __init__(self, show_last_n: Optional[int] = 1):
        """
        Initialize the console writer.

        Parameters
        ----------
        show_last_n : Optional[int], optional
            Number of last rows to display. If None, shows all rows. Default is 1.
        """
        self.show_last_n: int = show_last_n
        self.data: Optional[pd.DataFrame] = None
    
    def update(self, packet: Packet) -> None:
        """
        Write the received data to the console.

        Formats and displays the data in the console, with options for
        showing only the most recent entries. Includes header formatting
        and clear screen functionality.

        Parameters
        ----------
        packet : Packet
            Data packet containing the DataFrame to be displayed
        """
        if isinstance(packet.data, DataFramePacketData) is False:
            return  # Ignore non-DataFrame packets

        cli_utils.clear_cli()

        if packet.header.seq_no == 0:
            # Replace data
            self.data = packet.data.data
        else:
            # Append received record
            self.data = pd.concat([self.data, packet.data.data])

        # Determine what data to display
        if self.show_last_n is not None:
            display_data = self.data.tail(self.show_last_n)
        else:
            display_data = self.data

        # Print header
        header = str.join(",", display_data.columns)
        cli_utils.print_bold(header)  # Bold header
        cli_utils.print_bold("-" * len(header))  # Separator line
        
        # Print data rows
        print(display_data.to_string(header=False))

@dataclass
class JsonModelRGB(JsonModel):
    r: float
    g: float
    b: float

@dataclass
class RootDetectionClass(MLClass, JsonModel):
    """
    Additional Class Information used by the App.

    Members
    -------
    is_root: bool
    """
    color: str
    is_root: bool


@dataclass
class JsonModelNormalization(Normalization, JsonModel):
    pass


@dataclass
class TrainingMeta(JsonModel):
    """
    Metadata for training session.
    """
    classes: Sequence[RootDetectionClass]
    normalization: Normalization


class TrainingSuite:
    def __init__(self):
        self.use_disk_cache: bool = False
        self.cache_dir: str | Path | None = None
        self.datasrc: list[tuple[Path, Path]] = list()
        self.cache_manager: DiskCacheManager | None = None
        self.training_data_loader: torch.utils.data.DataLoader | None = None
        self.validation_data_loader: torch.utils.data.DataLoader | None = None
        self.classes: Sequence[RootDetectionClass] | None = None
        self.trainer: SemanticSegmentationTrainer | None = None
        self._stats: OnlineStats | None = None


    def __del__(self):
        self.free()


    def prepare(
        self, 
        datasrc: list[tuple[Path, Path]],
        dsize: int | tuple[int, int],
        bsize: int,
        val_ratio: float,
        classes: Sequence[RootDetectionClass],
        use_disk_cache: bool = True,
        cache_dir: str | Path = None
    ) -> None:

        self.use_disk_cache = use_disk_cache
        self.cache_dir = cache_dir
        self.datasrc = datasrc
        self.cache_manager = DiskCacheManager(cache_dir) if cache_dir else None
        self.classes = classes
        self._stats = OnlineStats()

        load_fn = lambda x, y: self._load(x, y, classes)
        ml_dataset = list(exec_parallel(load_fn, self.datasrc).values())
        transform = SupervisedImageDataTransform(dsize, Normalization(self._stats.mean, self._stats.std))

        num_training_data = int(len(ml_dataset) * val_ratio)
        num_validation_data = len(ml_dataset) - num_training_data
        training_data, validation_data = ml_dataset[:num_training_data], ml_dataset[num_training_data:]

        training_dataset = SupervisedMLDataset(training_data, transform)
        validation_dataset = SupervisedMLDataset(validation_data, transform)

        self.training_data_loader = torch.utils.data.DataLoader(
            training_dataset, shuffle=True, batch_size=bsize,
            num_workers=1, persistent_workers=True, pin_memory=True)
    
        self.validation_data_loader = torch.utils.data.DataLoader(
            validation_dataset, shuffle=True, batch_size=bsize,
            num_workers=1, persistent_workers=True, pin_memory=True)   
        

    def setup_trainer(
            self,
            epoch: int,
            publisher: DataPublisher
        ) -> None:

        model = DeepLabV3Plus(len(self.classes), BackboneType.XCEPTION, mid_layers=16, mid_stride=16)
        loss = nn.CrossEntropyLoss(weight=torch.tensor([cl.weight for cl in self.classes], device="cuda", dtype=torch.float32))
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9, nesterov=True, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.9, last_epoch=-1)
        validator = SemanticSegmentationValidator(self.validation_data_loader, [cl.value for cl in self.classes])
        trainer = SemanticSegmentationTrainer(
            epoch, model, loss, optimizer, scheduler, validator, publisher, num_gpu=1, debug=False)

        self.trainer = trainer


    def train(self):
        self.trainer.train(self.training_data_loader)


    def save(self, outdir: str | Path):
        outdir = Path(outdir) if isinstance(outdir, str) else outdir
        model_outpath = outdir.joinpath("model.pth")
        if outdir.parent.exists():
            self.trainer.save(str(model_outpath))
            self._stats.save()


    def free(self):
        self._stats = None
        self.cache_manager.clear_cache()
        del self.training_data_loader
        del self.validation_data_loader
        del self.cache_manager
        del self.trainer

        self.training_data_loader = None
        self.validation_data_loader = None
        self.cache_manager = None
        self.classes = None
        self.trainer = None


    def _load(self, imagepath: str | Path, labelpath: str | Path, classes: Sequence[RootDetectionClass]) -> SupervisedMLData:
        def _cvt_label(mat: npt.NDArray[np.uint8]):
            label = np.zeros(mat.shape[:2])
            for cls in classes:
                color = color_to_bgr(cls.color)
                tmp = binarize(mat, color, color)
                label[tmp!=0] = cls.value

            return label

        if not imagepath.exists() or not imagepath.is_file():
            raise FileNotFoundError(f"Image not found: {imagepath}")

        if not labelpath.exists() or not labelpath.is_file():
            raise FileNotFoundError(f"Label not found: {labelpath}")
        
        ml_image = ImageMLData.from_file(imagepath, self.use_disk_cache, self.cache_manager)
        ml_label = ImageMLData.from_file(labelpath, self.use_disk_cache, self.cache_manager, _cvt_label)

        # Compute mean and std
        self._stats.update(np.mean(ml_image.data, axis=(0, 1)))
        
        ret = SupervisedMLData(ml_image, ml_label, self.use_disk_cache, self.cache_manager)
        ret.compress()
        return ret


def run():

    spath = Path(r"E:\imgtmp")
    lpath = Path(r"E:\lbltmp")
    srcs = spath.glob("*.png")
    lbls = lpath.glob("*.png")
    dataset_path = list(zip(srcs, lbls))

    cls1 = RootDetectionClass(id=0, name="root", value=0, color="#FF0000", weight=30, ignore=True, is_root=True)
    cls2 = RootDetectionClass(id=1, name="edge", value=1, color="#00FF00", weight=0, ignore=False, is_root=False)
    cls3 = RootDetectionClass(id=2, name="bg", value=2, color="#000000", weight=1, ignore=False, is_root=False)
    classes = [cls1, cls2, cls3]
    cache_dir = Path("training_outputs") / "cache"
    trainer = TrainingSuite()

    try:
        trainer.prepare(dataset_path, (400, 400), 1, 0.9, classes, True, cache_dir)

            # Initialize training
        pub = DataPublisher()
        root = Path("training_outputs")
        root.mkdir(parents=True, exist_ok=True)
        pub.subscribe(ConsoleWriter(10))
        pub.subscribe(CsvWriter(root / "out.csv"))
        pub.subscribe(CsvWriter(root / "out.tsv", sep="\t"))
        notifier = QtUpdateNotifier()
        pub.subscribe(notifier)

        trainer.setup_trainer(10, pub)

        training_thread = Thread(
            target=trainer.train,
            args=(),
            daemon=True
        )

        training_thread.start()
        app = QApplication(sys.argv)
        chart = OnlineLineChart(
                xLabel="Epoch", yLabel="Loss", title="Training Progress")
        window = GraphViewer(notifier, chart)
        window.show()
        app.exec()
        training_thread.join()
        trainer.save("training_outputs")

    finally:
        trainer.free()


if __name__ == "__main__":
    run()
