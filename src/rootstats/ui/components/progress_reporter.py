import abc
import contextlib
import typing

import tqdm

from rootstats.ui.components.progress_bar_wrapper import ProgressBarWrapper


class AbstractProgressReporter(abc.ABC, contextlib.ContextDecorator):
    """
    Base class for reporting progress.
    """

    pass


class GuiProgressReporter(typing.Iterator, AbstractProgressReporter):
    """
    Notify progress with the progress bar.
    """

    def __init__(self, processes: typing.Sequence, progress_bar: ProgressBarWrapper):
        self._processes = processes
        self._progress_bar = progress_bar
        self._len = len(processes)
        self._idx = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self._idx >= self._len:
            raise StopIteration

        item = self._processes[self._idx]
        self._idx += 1
        self._progress_bar.update((self._idx + 1) // self._len)
        return item

    def __getitem__(self, idx: int):
        return self._processes[idx]

    def __enter__(self):
        # reset index when context starts.
        self._idx = 0
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._progress_bar.update(1)


class CliProgressReporter(AbstractProgressReporter, tqdm.tqdm):
    """
    tqdm wrapper
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)


class ProgressReporterFactory:
    CLI = "cli"
    GUI = "gui"

    def __init__(self, mode: str = "cli") -> None:
        """
        Parameters
        ----------
        mode: str
            Select the output destination of progress notifications
            "cli"... output to Command Line
            "gui"... output to Graphical User Interface
        """
        if mode not in (self.CLI, self.GUI):
            raise ValueError(f"Given argument is invalid. \nmode must be 'cli' or 'gui' but {mode} was given.")
        self._mode = mode

    def __call__(self, iterable: typing.Iterable[typing.Any]) -> AbstractProgressReporter:
        """
        Create instance of the ProgressReporter class.
        Parameters
        ----------
        iterable: Iterable[Any]
            iterable

        Returns
        -------
        reporter: AbstractProgressReporter
            reporter
        """
        if self._mode == "cli":
            return CliProgressReporter(iterable)
        else:
            return GuiProgressReporter(iterable)
