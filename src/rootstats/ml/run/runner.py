"""
This module defines the `TrainingRunner` class, which serves as a high-level interface to drive the training process using a `Trainer` instance.
It encapsulates the training loop and provides methods to pause, resume, and abort training using a `StopToken`.
The `TrainingRunnerConfig` dataclass is used to simplify the initialization of the runner by grouping related parameters together.
"""

import threading
from dataclasses import dataclass
from typing import Callable, Literal

import torch

from rootstats.ml.container.meta import EarlyStopSetting
from rootstats.ml.run.trainer import IntermediateValidationResult, StopToken, Trainer


@dataclass
class TrainingRunnerConfig:
    """
    Configuration object for TrainingRunner to simplify its interface.

    Attributes
    ----------
    trainer:
        Trainer instance that performs training steps.
    training_dataloader:
        DataLoader for training batches.
    validation_dataloader:
        DataLoader for validation batches.
    stop_token:
        Optional StopToken used to pause/resume/abort training.
    early_stop_setting:
        Optional EarlyStopSetting (patience/delta) used by the runner.
    """

    trainer: Trainer
    training_dataloader: torch.utils.data.DataLoader
    validation_dataloader: torch.utils.data.DataLoader
    stop_token: StopToken | None = None
    early_stop_setting: EarlyStopSetting | None = None
    validation_evaluator: Callable[[IntermediateValidationResult], float] | None = None
    monitor_mode: Literal["min", "max"] = "min"
    initial_best_score: float | None = None
    initial_adviser_state: dict[str, object] | None = None


class TrainingRunner:
    """
    Runner object that drives `Trainer` using a `TrainingRunnerConfig`.

    The constructor now accepts a single `TrainingRunnerConfig` to keep the
    initializer simple and extensible.
    """

    def __init__(self, config: TrainingRunnerConfig) -> None:
        # store the config for later inspection if needed
        self.config = config
        self.trainer: Trainer = config.trainer
        self._training_dataloader = config.training_dataloader
        self._validation_dataloader = config.validation_dataloader
        self._stop_token = config.stop_token
        # expose early stop settings on the runner for clarity
        self._early_stop_setting = config.early_stop_setting
        self._validation_evaluator = config.validation_evaluator
        self._monitor_mode = config.monitor_mode
        self._initial_best_score = config.initial_best_score
        self._initial_adviser_state = config.initial_adviser_state
        self._training_thread: threading.Thread | None = None

    def _train_loop(self, epoch: int) -> None:
        """Internal thread target for running training."""
        patience = -1
        delta = 0.0
        if self._early_stop_setting is not None and self._early_stop_setting.enable:
            patience = self._early_stop_setting.patience
            delta = self._early_stop_setting.delta

        self.trainer.train(
            self._training_dataloader,
            self._validation_dataloader,
            epoch,
            self._stop_token,
            patience,
            delta,
            self._validation_evaluator,
            self._monitor_mode,
            self._initial_best_score,
            self._initial_adviser_state,
        )

    def run(self, epoch: int) -> threading.Thread:
        """
        Start training in a separate thread.

        The returned thread can be joined by the caller if synchronous behavior is needed.

        Parameters
        ----------
        epoch: int
            The number of epochs to train for.
        """
        if self._training_thread is not None and self._training_thread.is_alive():
            raise RuntimeError("Training is already running")

        # Start a background thread so the training loop can run independently.
        thread = threading.Thread(target=self._train_loop, args=(epoch,), daemon=True)
        self._training_thread = thread
        thread.start()
        return thread

    def run_blocking(self, epoch: int) -> None:
        """Run training synchronously in the calling thread.

        This entry point is intended for command-line tools and service
        processes that must propagate training exceptions to their caller.
        GUI applications can continue to use :meth:`run`.

        Parameters
        ----------
        epoch:
            Number of epochs to train.

        Raises
        ------
        RuntimeError
            If asynchronous training is already active.
        Exception
            Any exception raised by the configured training loop.
        """
        if self._training_thread is not None and self._training_thread.is_alive():
            raise RuntimeError("Training is already running")
        self._train_loop(epoch)

    def pause(self) -> None:
        """Request that the active training loop suspend at the next safe checkpoint."""
        if self._stop_token is not None:
            self._stop_token.request_suspend()

    def resume(self) -> None:
        """Resume training after a previous suspend request."""
        if self._stop_token is not None:
            self._stop_token.request_resume()

    def abort(self) -> None:
        """Request that the active training loop stop as soon as possible."""
        if self._stop_token is not None:
            self._stop_token.request_abort()

    def join(self, timeout: float | None = None) -> None:
        """Wait for the training thread to complete."""
        if self._training_thread is not None:
            self._training_thread.join(timeout)
