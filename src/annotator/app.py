"""Qt application bootstrap for IRAE."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication, QMessageBox, QWidget

SPLASH_IMAGE_PATH = Path("resources/Sempervivum.png")


def application_base_dir() -> Path:
    """Return the writable application data directory.

    Source runs store configuration and outputs at the repository root.
    PyInstaller builds instead use the directory containing ``IRAE.exe`` so
    one-file extraction paths are never exposed to users.

    Returns
    -------
    pathlib.Path
        Application root used for configuration, logs, models, and outputs.
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def application_resource_path(relative_path: str | Path) -> Path:
    """Resolve a bundled read-only application resource.

    Parameters
    ----------
    relative_path:
        Resource path relative to the project or PyInstaller bundle root.

    Returns
    -------
    pathlib.Path
        Absolute path to the resource in a source or frozen run.
    """
    bundle_root = getattr(sys, "_MEIPASS", None)
    if bundle_root is not None:
        return Path(bundle_root).resolve() / relative_path
    return Path(__file__).resolve().parents[2] / relative_path


def _show_startup_splash(app: QApplication) -> tuple[QWidget | None, Exception | None]:
    """Show the startup animation before heavyweight GUI modules are loaded.

    Parameters
    ----------
    app:
        Active Qt application.

    Returns
    -------
    tuple[PySide6.QtWidgets.QWidget | None, Exception | None]
        Splash widget and ``None`` on success, otherwise ``None`` and the
        exception that prevented display. Startup remains possible when the
        optional visual resource is unavailable.
    """
    try:
        from rootstats.ui.widgets.splash import AnimatedSplash

        splash = AnimatedSplash(
            application_resource_path(SPLASH_IMAGE_PATH),
            duration=None,
            crop_center=True,
        )
        splash.show()
        app.processEvents()
    except Exception as exc:
        return None, exc
    return splash, None


def _show_startup_failure(app: QApplication, error: object) -> None:
    """Report an asynchronous startup failure and stop the event loop.

    Parameters
    ----------
    app:
        Active Qt application.
    error:
        Exception or diagnostic object emitted by the startup coordinator.
    """
    QMessageBox.critical(
        None,
        "IRAE",
        f"Application startup failed.\nアプリケーションの起動に失敗しました。\n\n{error}",
    )
    app.exit(1)


def run_app() -> None:
    """Initialize application services and run the Qt event loop."""
    app = QApplication(sys.argv)
    app.setApplicationName("Integrated Root Analysis Environment")
    app.setOrganizationName("irae")

    splash, splash_error = _show_startup_splash(app)
    # These lightweight imports are intentionally delayed until the splash is visible.
    from annotator.app_logging import ApplicationLogger
    from annotator.startup import ApplicationStartupCoordinator

    base_dir = application_base_dir()
    logger = ApplicationLogger(base_dir)
    if splash_error is not None:
        logger.warning(f"Startup splash could not be displayed: {splash_error}")
    logger.info("Application started")

    startup = ApplicationStartupCoordinator(base_dir, logger, splash)
    startup.failed.connect(lambda error: _show_startup_failure(app, error))
    app.aboutToQuit.connect(startup.shutdown)
    app.aboutToQuit.connect(logger.stop)
    startup.start()
    exit_code = app.exec()
    sys.exit(exit_code)
