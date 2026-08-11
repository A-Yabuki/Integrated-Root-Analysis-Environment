"""Asynchronous startup coordination for the IRAE Qt application."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Protocol

from PySide6.QtCore import QObject, QThread, Signal, Slot
from PySide6.QtWidgets import QWidget

from rootstats.ui.widgets.splash import AnimatedSplash


class StartupLogger(Protocol):
    """Logging operations required by the startup coordinator."""

    def info(self, message: str) -> None:
        """Write an informational event.

        Parameters
        ----------
        message:
            Event text.
        """

    def error(self, message: str, exc_info: BaseException | None = None) -> None:
        """Write an error event with optional exception details.

        Parameters
        ----------
        message:
            Error text.
        exc_info:
            Optional exception to include in the log.
        """

    def warning(self, message: str) -> None:
        """Write a warning event.

        Parameters
        ----------
        message:
            Warning text.
        """


MainWindowFactory = Callable[[Path, StartupLogger], QWidget]
MainWindowLoader = Callable[[], MainWindowFactory]


@dataclass(frozen=True)
class MainWindowLoadResult:
    """Result of loading the main-window module in a worker thread.

    Parameters
    ----------
    factory:
        Callable that constructs the fully initialized main window.
    elapsed_seconds:
        Wall-clock time used to import the main-window module.
    """

    factory: MainWindowFactory
    elapsed_seconds: float


def load_main_window_factory() -> MainWindowFactory:
    """Import and return the IRAE main-window class.

    This function must not construct Qt widgets. It is safe to execute in the
    startup worker because widget construction remains on the GUI thread.

    Returns
    -------
    MainWindowFactory
        Main-window constructor loaded with all tab dependencies.
    """
    from annotator.ui.main_window import MainWindow

    return MainWindow


class _MainWindowLoaderWorker(QObject):
    """Execute a main-window module loader in a dedicated Qt thread."""

    loaded = Signal(object)
    failed = Signal(object)

    def __init__(self, loader: MainWindowLoader) -> None:
        super().__init__()
        self._loader = loader

    @Slot()
    def run(self) -> None:
        """Load the main-window factory and emit its result."""
        started_at = perf_counter()
        try:
            factory = self._loader()
        except Exception as exc:
            self.failed.emit(exc)
            return
        self.loaded.emit(MainWindowLoadResult(factory, perf_counter() - started_at))


class ApplicationStartupCoordinator(QObject):
    """Keep the splash responsive while eagerly preparing every application tab.

    Parameters
    ----------
    base_dir:
        Writable application directory passed to the main window.
    logger:
        Application logger used for startup diagnostics.
    splash:
        Visible animated splash, or ``None`` when the splash resource failed.
    loader:
        Callable that imports and returns the main-window constructor. Tests may
        supply a deterministic loader.
    parent:
        Optional Qt parent object.
    """

    initialized = Signal(object)
    failed = Signal(object)

    def __init__(
        self,
        base_dir: Path,
        logger: StartupLogger,
        splash: AnimatedSplash | None,
        loader: MainWindowLoader = load_main_window_factory,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._base_dir = Path(base_dir)
        self._logger = logger
        self._splash = splash
        self._window: QWidget | None = None
        self._started = False
        self._completed = False

        self._thread = QThread(self)
        self._thread.setObjectName("IRAE startup module loader")
        self._worker = _MainWindowLoaderWorker(loader)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.loaded.connect(self._on_module_loaded)
        self._worker.failed.connect(self._on_module_failed)
        self._worker.loaded.connect(self._worker.deleteLater)
        self._worker.failed.connect(self._worker.deleteLater)
        self._worker.loaded.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)

    @property
    def window(self) -> QWidget | None:
        """Return the initialized main window, if available.

        Returns
        -------
        PySide6.QtWidgets.QWidget | None
            Fully initialized main window.
        """
        return self._window

    def start(self) -> None:
        """Start loading all main-window dependencies in the worker thread.

        Raises
        ------
        RuntimeError
            If startup has already been initiated.
        """
        if self._started:
            raise RuntimeError("Application startup has already been initiated.")
        self._started = True
        self._thread.start()

    @Slot()
    def shutdown(self) -> None:
        """Stop and join the loader thread before application destruction."""
        if not self._thread.isRunning():
            return
        self._thread.requestInterruption()
        self._thread.quit()
        if not self._thread.wait(10_000):
            self._logger.warning("Startup loader thread did not stop within 10 seconds.")

    @Slot(object)
    def _on_module_loaded(self, result: object) -> None:
        """Construct every tab on the GUI thread after imports complete.

        Parameters
        ----------
        result:
            :class:`MainWindowLoadResult` emitted by the worker.
        """
        if not isinstance(result, MainWindowLoadResult):
            self._finish_with_error(TypeError("Startup loader returned an invalid result."))
            return

        self._logger.info(f"Main window modules loaded in {result.elapsed_seconds:.3f} seconds")
        started_at = perf_counter()
        try:
            window = result.factory(self._base_dir, self._logger)
        except Exception as exc:
            self._finish_with_error(exc)
            return

        self._window = window
        self._completed = True
        self._logger.info(f"All application tabs initialized in {perf_counter() - started_at:.3f} seconds")
        if self._splash is not None:
            self._splash.finish(window)
        else:
            window.show()
        self.initialized.emit(window)

    @Slot(object)
    def _on_module_failed(self, error: object) -> None:
        """Handle an exception raised while importing the main window.

        Parameters
        ----------
        error:
            Exception emitted by the worker.
        """
        if isinstance(error, Exception):
            self._finish_with_error(error)
        else:
            self._finish_with_error(RuntimeError(str(error)))

    def _finish_with_error(self, error: Exception) -> None:
        """Close the splash and publish one startup failure.

        Parameters
        ----------
        error:
            Startup exception to log and emit.
        """
        if self._completed:
            return
        self._completed = True
        if self._splash is not None:
            self._splash.finish()
        self._logger.error("Application startup failed", exc_info=error)
        self.failed.emit(error)
