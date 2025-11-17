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
from lib.ml.models.data import IDataLoader, IntMLData, MatMLData, Normalization, SupervisedMLData, SupervisedMLDataset, LazySupervisedMLDataset, SupervisedImageDataTransform
from lib.ml.modules.mobilenet import MobileNetV3Small
from lib.ml.modules.deeplabv3plus import DeepLabV3Plus, BackboneType
from lib.ml.trainer.trainer import ImageClassificationTrainer, SemanticSegmentationTrainer
from lib.ml.trainer.validator import ImageClassificationValidator, SemanticSegmentationValidator
from lib.utils.env import get_cpu_affinity
from lib.utils.cache import DiskCacheManager
from lib.utils.linkage import DataPublisher, Packet, ConsoleWriter, CsvWriter, QtUpdateNotifier
from lib.ui.widgets.graph_viewer import OnlineLineChart, GraphViewer
from lib.utils.parallel import exec_parallel
from lib.img.colour import color_to_bgr, binarize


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
    def __init__(self, use_disk_cache: bool = True, cache_dir: str | Path = None):
        self.training_loader: None | torch.utils.data.DataLoader = None
        self.validation_loader: None | torch.utils.data.DataLoader = None
        self._stats: OnlineStats = OnlineStats()
        self._use_disk_cache = use_disk_cache
        self._cache_dir = cache_dir
        self._cache_manager = DiskCacheManager(cache_dir) if cache_dir else None

    def load_data(
            self,
            datasrc: list[tuple[Path, Path]],
            dsize: int | tuple[int, int],
            bsize: int,
            classes: Sequence[RootDetectionClass],
        ) -> None:
        """
        Load ML data for Obscure Image Detection using memory-efficient lazy loading.
        
        Parameters
        ----------
        datasrc: list[tuple[Path, Path]]
            List of (image_path, label_path) tuples
        dsize: int | tuple[int, int]
            Image size for transformation
        bsize: int
            Batch size for data loaders
        classes: Sequence[RootDetectionClass]
            Classes for the detection task
        """

        self._stats = OnlineStats()
        self._colors = [(cls.value, color_to_bgr(cls.color)) for cls in classes]

        data = list(exec_parallel(self._load_root_detection_data, datasrc).values())

        # Convert datasrc to list for indexing
        data_paths = list(datasrc)
        
        # Calculate split
        dnum_for_train = math.floor(len(data_paths) * 0.9)
        training_paths, validation_paths = data_paths[:dnum_for_train], data_paths[dnum_for_train:]

        training_data, validation_data = data[:dnum_for_train], data[dnum_for_train:]

        dl = DataLoader(classes, self._use_disk_cache, self._cache_dir)
        # Create transform
        tf = SupervisedImageDataTransform(dsize, Normalization(self._stats.mean, self._stats.std))

        if __name__ == "__main__":
            # Use lazy loading datasets
            training_dataset = LazySupervisedMLDataset(
                training_paths, tf, dl
            )
            validation_dataset = LazySupervisedMLDataset(
                validation_paths, tf, dl
            )

        # training_dataset = SupervisedMLDataset(
        #     training_data, tf
        # )
        # validation_dataset = SupervisedMLDataset(
        #     validation_data, tf
        # )

        # # Use lazy loading datasets
        # training_dataset = LazySupervisedMLDataset(
        #     training_paths, tf, self._load_root_detection_data, 
        #     use_disk_cache=self._use_disk_cache, cache_manager=self._cache_manager
        # )
        # validation_dataset = LazySupervisedMLDataset(
        #     validation_paths, tf, self._load_root_detection_data,
        #     use_disk_cache=self._use_disk_cache, cache_manager=self._cache_manager
        # )

            self.training_loader = torch.utils.data.DataLoader(
                training_dataset, shuffle=True, batch_size=bsize,#pin_memory=True, num_workers=2)
                num_workers=len(get_cpu_affinity()), persistent_workers=True, pin_memory=True)
        
            self.validation_loader = torch.utils.data.DataLoader(
                validation_dataset, shuffle=True, batch_size=bsize,pin_memory=True, #num_workers=2)
                num_workers=len(get_cpu_affinity()), persistent_workers=True, pin_memory=True)

            # for data in self.training_loader:
            #     print(data[0].size())
            # print("--------------------------------")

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

    def _load_(self, imgpath, labelpath):
        img = cv2ext.imread(str(imgpath), cv2.IMREAD_COLOR_BGR)
        label = cv2ext.imread(str(labelpath), cv2.IMREAD_COLOR_BGR)
        l = np.zeros(label.shape[:2])
        for value, color in self._colors:
            tmp = binarize(label, color, color)
            tmp[tmp!=0] = value
        mlimg = MatMLData(img, use_disk_cache=self._use_disk_cache, cache_manager=self._cache_manager)
        mllabel = MatMLData(l, use_disk_cache=self._use_disk_cache, cache_manager=self._cache_manager)
        mldata = SupervisedMLData(mlimg, mllabel, use_disk_cache=self._use_disk_cache, cache_manager=self._cache_manager)
        mldata.compress()
        return mldata

    def _load_root_detection_data(self, imgpath: Path, labelpath: Path) -> SupervisedMLData:
        """
        Load ML data for Root Detection from the given file with disk caching.
        
        Parameters
        ----------
        imgpath: Path
            Path to the image file

        labelpath: Path
            Path to the label file
            
        Returns
        -------
        mldata : SupervisedMLData
            Loaded ML data with disk caching support.
        """
        if not imgpath.exists() or not imgpath.is_file():
            raise FileNotFoundError(f"Image not found: {imgpath}")

        if not labelpath.exists() or not labelpath.is_file():
            raise FileNotFoundError(f"Label not found: {labelpath}")
        
        img = cv2ext.imread(str(imgpath), cv2.IMREAD_COLOR_BGR)
        label = cv2ext.imread(str(labelpath), cv2.IMREAD_COLOR_BGR)

        # Compute mean and std
        self._stats.update(np.mean(img, axis=(0, 1)))

        l = np.zeros(label.shape[:2])
        for value, color in self._colors:
            tmp = binarize(label, color, color)
            tmp[tmp!=0] = value

        # Create MLData objects with disk caching
        mlimg = MatMLData(img, use_disk_cache=self._use_disk_cache, cache_manager=self._cache_manager)
        mllabel = MatMLData(l, use_disk_cache=self._use_disk_cache, cache_manager=self._cache_manager)
        mldata = SupervisedMLData(mlimg, mllabel, use_disk_cache=self._use_disk_cache, cache_manager=self._cache_manager)
        
        # Compress to save memory
        mldata.compress()
        return mldata

# cls1 = RootDetectionClass(id=0, name="root", value=0, color="#FF0000", weight=30, ignore=True, is_root=True)
# cls2 = RootDetectionClass(id=1, name="edge", value=1, color="#00FF00", weight=0, ignore=False, is_root=False)
# cls3 = RootDetectionClass(id=2, name="bg", value=2, color="#000000", weight=1, ignore=False, is_root=False)
# classes = [cls1, cls2, cls3]
# colors = [(cls.value, color_to_bgr(cls.color)) for cls in classes]
# use_disk_cache = True
# cache_manager = DiskCacheManager(Path("training_outputs"))

# def load_(imgpath, labelpath):
#     global colors
#     global use_disk_cache
#     global cache_manager
#     img = cv2ext.imread(str(imgpath), cv2.IMREAD_COLOR_BGR)
#     label = cv2ext.imread(str(labelpath), cv2.IMREAD_COLOR_BGR)
#     l = np.zeros(label.shape[:2])
#     for value, color in colors:
#         tmp = binarize(label, color, color)
#         tmp[tmp!=0] = value
#     mlimg = MatMLData(img, use_disk_cache=use_disk_cache, cache_manager=cache_manager)
#     mllabel = MatMLData(l, use_disk_cache=use_disk_cache, cache_manager=cache_manager)
#     mldata = SupervisedMLData(mlimg, mllabel, use_disk_cache=use_disk_cache, cache_manager=cache_manager)
#     mldata.compress()
#     return mldata




def demo_deeplab():
    """
    Main function to run the training demo.
    """
    spath = Path(r"E:\imgtmp")
    lpath = Path(r"E:\lbltmp")
    srcs = spath.glob("*.png")
    lbls = lpath.glob("*.png")

    cls1 = RootDetectionClass(id=0, name="root", value=0, color="#FF0000", weight=30, ignore=True, is_root=True)
    cls2 = RootDetectionClass(id=1, name="edge", value=1, color="#00FF00", weight=0, ignore=False, is_root=False)
    cls3 = RootDetectionClass(id=2, name="bg", value=2, color="#000000", weight=1, ignore=False, is_root=False)
    classes = [cls1, cls2, cls3]

    # Create trainer with disk caching enabled
    cache_dir = Path("training_outputs") / "cache"
    trainer = TrainerForRootDetection(use_disk_cache=True, cache_dir=cache_dir)
    trainer.load_data(
        list(zip(srcs, lbls)),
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
    """Train the model with memory management."""
    try:
        trainer.train()
        trainer.save(path / "out.pth")
    finally:
        # Clean up memory after training
        if hasattr(trainer, 'training_loader') and trainer.training_loader is not None:
            if hasattr(trainer.training_loader.dataset, 'unload_all_from_memory'):
                trainer.training_loader.dataset.unload_all_from_memory()
        if hasattr(trainer, 'validation_loader') and trainer.validation_loader is not None:
            if hasattr(trainer.validation_loader.dataset, 'unload_all_from_memory'):
                trainer.validation_loader.dataset.unload_all_from_memory()

def demo_mobilenet():
    pass


if __name__ == "__main__":
    demo_deeplab()
