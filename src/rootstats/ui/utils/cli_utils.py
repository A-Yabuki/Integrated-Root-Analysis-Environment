"""
CLI utils

This module provides utilities for command-line interfaces.
"""

import os
import sys

from rootstats.utils import env


def reset_cli() -> None:
    """Reset the console"""
    if env.is_windows():
        # cmd.exe does not support ANSI escape sequence, so use Windows command.
        os.system("cls")

    else:
        # "\033c" means reset in ANSI escape sequence
        print("\033c", end="")


def clear_cli() -> None:
    """Clear the console"""
    if env.is_windows():
        # stdout is windows terminal
        # check stdout is windows terminal.
        if is_windows_terminal():
            # Enable ANSI escape sequence
            enable_esc_in_windows_terminal()
            print("\033[2J\033[H", end="")
        else:
            # stdout is cmd
            os.system("cls")
    else:
        # Linux/macOS/Unix family environment
        print("\033[2J\033[H", end="")


def print_bold(text: str, end: str = "\n") -> None:
    """
    Print bold text

    Parameters
    ----------
    text: str
        Text to print
    end: str
        End character
    """
    if env.is_windows() and not is_windows_terminal():
        # Windows cmd does not support ANSI escape sequence
        print(text, end=end)
    else:
        # Linux/macOS/Unix family environment
        print("\033[1m" + text + "\033[0m", end=end)


def is_windows_terminal() -> bool:
    """
    check stdout is windows terminal or not
    Returns
    -------
    is_windows_terminal: bool
        True: windows terminal
        False: cmd or etc
    """
    return sys.stdout.isatty()


def enable_esc_in_windows_terminal() -> None:
    """Enable escape sequence in windows terminal"""
    os.system("")
