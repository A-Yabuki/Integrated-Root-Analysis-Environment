"""
This module provides a custom exception hook for handling uncaught exceptions in Python.
"""

import sys
import threading
import traceback


def debughook(exc_type, exc_value, exc_traceback):
    """
    Custom exception hook to handle uncaught exceptions.
    Prints the exception type, value, and traceback.

    Parameters
    ----------
    exc_type: type
        The type of the exception.
    exc_value: Exception
        The exception instance.
    exc_traceback: traceback
        The traceback object.
    """

    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return

    print("Uncaught exception:", exc_type.__name__, exc_value)
    traceback.print_exception(exc_type, exc_value, exc_traceback)


def debughook_thread(args):
    """
    Custom exception hook for threading to handle uncaught exceptions.
    Prints the exception type, value, and traceback.

    Parameters
    ----------
    args: threading.ExceptHookArgs
        An object containing the exception type, value, and traceback.
    """

    if issubclass(args.exc_type, KeyboardInterrupt):
        sys.__excepthook__(args.exc_type, args.exc_value, args.exc_traceback)
        return

    print("Uncaught exception in thread:", args.exc_type.__name__, args.exc_value)
    traceback.print_exception(args.exc_type, args.exc_value, args.exc_traceback)


def setup_debughook():
    """
    Set up the custom exception hook for the main thread and all new threads.
    This function is called to set up the exception handling mechanism.
    """
    sys.excepthook = debughook
    threading.excepthook = debughook_thread


def restore_default_hook():
    """
    Restore the custom exception hook, restoring the default behavior.
    This function is called to reset the exception handling mechanism.
    """
    sys.excepthook = sys.__excepthook__
    threading.excepthook = threading.__excepthook__
