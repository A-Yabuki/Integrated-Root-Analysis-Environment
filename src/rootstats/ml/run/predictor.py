
from enum import IntEnum, auto
from typing import Any, Iterable

import torch
from torch import nn

from rootstats.ml.container.data import MLData, SupervisedMLData
from rootstats.ml.utils.functions import try_gpu

class PredictionEventType(IntEnum):
    """Event types emitted by Predictor during the training lifecycle."""

    ON_START = auto()
    ON_PAUSE = auto()
    ON_ABORT = auto()
    ON_END = auto()
    ON_ERROR = auto()
    ON_OUTPUT = auto()

class Predictor:
    """Simple inference wrapper that runs a model over a stream of MLData items."""

    def __init__(self):
        """Initialize the predictor with no model attached yet."""
        self.model: nn.Module = None

    def setup(
        self,
        model: nn.Module,
        num_gpu: int = 1,
        debug: bool = False,
    ):
        """Prepare the model for inference on the requested device.

        This method places the model on GPU when available, switches it to
        evaluation mode, and stores the runtime flags used during prediction.
        """
        if num_gpu > 0:
            model = try_gpu(model)
            lossfn = try_gpu(lossfn)
            num_available_gpu = torch.cuda.device_count()
            num_gpu = min(num_gpu, num_available_gpu)

        # Put the model in training mode before training begins.
        model.train(False)

        self.model = model
        self.num_gpu = num_gpu
        self.debug = debug
    
    def infer(self, dataset: Iterable[MLData]) -> None:
        """Iterate over the given dataset and emit prediction events for each item."""
        try:
            self._emit(PredictionEventType.ON_START)
            for x in dataset:
                with torch.no_grad():
                    if isinstance(x, SupervisedMLData):
                        output = self.model(x.data[0])
                        self._emit(PredictionEventType.ON_OUTPUT, output, x.data[1])
                    else:
                        output = self.model(x.data)
                        self._emit(PredictionEventType.ON_OUTPUT, output)

            self._emit(PredictionEventType.ON_END)
        except Exception as e:
            self._emit(PredictionEventType.ON_ERROR, e)
        finally:
            self.release_gpu_cache()

    def release_gpu_cache() -> None:
        """
        Release all unoccupied cached memory
        """
        torch.cuda.empty_cache()  # free GPU memory

    def _emit(self, event_type: PredictionEventType, *data: Any) -> None:
        """Invoke all handlers registered for a given event type."""
        for handler in self._handlers[event_type]:
            handler(*data)
