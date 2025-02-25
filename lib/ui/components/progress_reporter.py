import tqdm
import typing

from .progress_bar_wrapper import ProgressBarWrapper


class GuiProgressReporter(typing.Iterator):
    def __init__(self, processes: typing.Sequence, progress_bar: ProgressBarWrapper):
        self._processes = processes
        self._progress_bar = progress_bar
        self._len = len(processes)
        self._idx = 0

    def __iter__(self):
        return self
    
    def __next__(self):
        try:
            item = self._processes[self._idx]
        except IndexError:
            raise StopIteration
        else:
            self._idx += 1
            return item

    def __getitem__(self, idx: int):
        self._progress_bar.update((idx + 1) // self._len)
        return self._processes[idx]


class CliProgressReporter(tqdm.tqdm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
