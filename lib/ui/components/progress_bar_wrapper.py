from PySide6.QtWidgets import QProgressBar


class ProgressBarWrapper:

    def __init__(self, progress_bar: QProgressBar):
        """
        Progress Bar Wrapper
        
        Parameters
        ----------
        progress_bar: QProgressBar
        """
        # Create a progress bar
        self.progress_bar: QProgressBar = progress_bar
        self._start: int = progress_bar.minimum()
        self._end: int = progress_bar.maximum()

    def initialize(self, start: int, end: int) -> None:
        """
        Initialize the progress bar.

        Parameters
        ----------
        start: int
        end: int
            The progress value ranges from start to end.
            Both start and end are within the range.
        """
        self._start = start
        self._end = end

        # Set the initial value of the progress bar
        self.progress_bar.setValue(self._start)

        # Set the maximum value for the progress bar
        self.progress_bar.setMaximum(self._end)

    def increment(self) -> None:
        """
        Increment the progress value
        """
        # Get the current value of the progress bar
        value = self.progress_bar.value()

        if value > self._end:
            return

        # Update the value
        value += 1

        self.progress_bar.setValue(value)

    def update(self, value: int) -> None:
        """
        Update the progress value 
        
        Parameters
        ----------
        value: int        
        """
        if (value < self._start) or (value > self._end):
            return

        # Update the value
        self.progress_bar.setValue(value)
