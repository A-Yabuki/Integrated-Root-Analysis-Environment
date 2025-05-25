from dataclasses import dataclass
import glob
import math
import os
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
from lib.ml.models.data import IntMLData, MatMLData, Normalization, SupervisedMLData, SupervisedMLDataset, SupervisedImageDataTransform
from lib.ml.modules.mobilenet import MobileNetV3Small
from lib.ml.modules.deeplabv3plus import DeepLabV3Plus, BackboneType
from lib.ml.trainer.trainer import ImageClassificationTrainer, SemanticSegmentationTrainer
from lib.ml.trainer.validator import ImageClassificationValidator, SemanticSegmentationValidator
from lib.utils.linkage import DataPublisher, Packet, ConsoleWriter, CsvWriter, QtUpdateNotifier
from lib.ui.widgets.graph_viewer import OnlineLineChart, GraphViewer
from lib.utils.parallel import exec_parallel
from lib.img.colour import color_to_bgr, binarize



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

class TrainerForRootDetection:
    def __init__(self):
        self.training_loader: None | torch.utils.data.DataLoader = None
        self.validation_loader: None | torch.utils.data.DataLoader = None
        self._stats: OnlineStats = OnlineStats()

    def load_data(
            self,
            datasrc: list[tuple[Path, Path]],
            dsize: int | tuple[int, int],
            bsize: int,
            classes: Sequence[RootDetectionClass],
        ) -> None:
        """
        Load ML data for Obscure Image Detection from the given CSV lines.
        
        Parameters
        ----------
        datasrc: list[Path, int]
            List of path to the image file and label
        """

        self._stats = OnlineStats()
        self._colors = [(cls.value, color_to_bgr(cls.color)) for cls in classes]

        data = list(exec_parallel(self._load_root_detection_data, datasrc).values())
        tf = SupervisedImageDataTransform(dsize, Normalization(self._stats.mean, self._stats.std))
        dnum_for_train = math.floor(len(data) * 0.9)
        training_data, validation_data = data[:dnum_for_train], data[dnum_for_train:]

        training_dataset = SupervisedMLDataset(training_data, tf)
        validation_dataset = SupervisedMLDataset(validation_data, tf)

        self.training_loader = torch.utils.data.DataLoader(
            training_dataset, shuffle=True, batch_size=bsize,
            num_workers=os.cpu_count(), pin_memory=True, persistent_workers=True)
    
        self.validation_loader = torch.utils.data.DataLoader(
            validation_dataset, shuffle=True, batch_size=bsize,
            num_workers=os.cpu_count(), pin_memory=True, persistent_workers=True)

    def setup_trainer(
            self,
            epoch: int,
            classes: Sequence[RootDetectionClass],
            publisher: DataPublisher
        ) -> None:

        model = DeepLabV3Plus(len(classes), BackboneType.XCEPTION, mid_layers=16, mid_stride=16)
        
        loss = nn.CrossEntropyLoss(weight=torch.tensor([cl.weight for cl in classes], device="cuda", dtype=torch.float32))
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9, nesterov=True, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.9, last_epoch=-1)
        validator = SemanticSegmentationValidator(self.validation_loader, [cl.value for cl in classes])
        trainer = SemanticSegmentationTrainer(
            epoch, model, loss, optimizer, scheduler, validator, publisher, num_gpu=1, debug=False)

        self.trainer = trainer

    def train(self):
        self.trainer.train(self.training_loader)

    def save(self, outpath: Path):
        if outpath.parent.exists():
            self.trainer.save(str(outpath))

    def _load_root_detection_data(self, imgpath: Path, labelpath: Path) -> SupervisedMLData:
        """
        Load ML data for Root Detection from the given file.
        
        Parameters
        ----------
        imgpath: str
            Path to the image file

        labelpath: str
            Path to the label file
            
        Returns
        -------
        mldata : SupervisedMLData
            Loaded ML data.
        """
        if not imgpath.exists() and not imgpath.is_file():
            raise FileNotFoundError(f"Image not found: {imgpath}")

        if not labelpath.exists() and not labelpath.is_file():
            raise FileNotFoundError(f"Label not found: {labelpath}")
        
        img = cv2ext.imread(str(imgpath), cv2.IMREAD_COLOR_BGR)
        label = cv2ext.imread(str(labelpath), cv2.IMREAD_COLOR_BGR)

        # Compute mean and std
        self._stats.update(np.mean(img, axis=(0, 1)))

        l = np.zeros(label.shape[:2])
        for value, color in self._colors:
            tmp = binarize(label, color, color)
            tmp[tmp!=0] = value

        mlimg = MatMLData(img)
        mllabel = MatMLData(l)
        mldata = SupervisedMLData(mlimg, mllabel)
        mldata.compress()
        return mldata

def demo_deeplab():
    """
    Main function to run the training demo.
    """
    spath = Path(r"E:\image")
    lpath = Path(r"E:\label")
    srcs = spath.glob("*.png")
    lbls = lpath.glob("*.png")

    cls1 = RootDetectionClass(id=0, name="root", value=0, color="#FF0000", weight=30, ignore=True, is_root=True)
    cls2 = RootDetectionClass(id=1, name="edge", value=1, color="#00FF00", weight=0, ignore=False, is_root=False)
    cls3 = RootDetectionClass(id=2, name="bg", value=2, color="#000000", weight=1, ignore=False, is_root=False)
    classes = [cls1, cls2, cls3]

    trainer = TrainerForRootDetection()
    trainer.load_data(
        zip(srcs, lbls),
        (400, 400),
        1,
        classes
    )

    # Initialize training
    pub = DataPublisher()
    root = Path("training_outputs")
    root.mkdir(parents=True, exist_ok=True)
    pub.subscribe(ConsoleWriter(10))
    pub.subscribe(CsvWriter(root / "out.csv"))
    pub.subscribe(CsvWriter(root / "out.tsv", sep="\t"))
    notifier = QtUpdateNotifier()
    pub.subscribe(notifier)

    trainer.setup_trainer(
        10,
        classes,
        pub
    )

    training_thread = Thread(
        target=train,
        args=(trainer, root),
        daemon=True
    )

    training_thread.start()
    app = QApplication(sys.argv)
    chart = OnlineLineChart(
            xLabel="Epoch", yLabel="Loss", title="Training Progress")
    window = GraphViewer(notifier, chart)
    window.show()
    sys.exit(app.exec())

def train(trainer, path):
    trainer.train()
    trainer.save(path / "out.pth")

def demo_mobilenet():
    pass


if __name__ == "__main__":
    demo_deeplab()
