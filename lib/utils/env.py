"""
Environment related utilities.
"""

import platform
import enum


class _PlatformEnum(enum.StrEnum):
    """
    Platform
    """
    UNKNOWN = ""
    WINDOWS = "Windows"
    LINUX = "Linux"
    DARWIN = "Darwin"
    JAVA = "Java"


def _get_platform() -> _PlatformEnum:
    sys_name = platform.system()
    return _PlatformEnum(sys_name)


def is_supported_platform() -> bool:
    """
    return whether this app supports your platform or not.

    Returns
    -------
    supported : bool
        your platform is supported by this app or not.
    """
    system = _get_platform()
    return system in (_PlatformEnum.WINDOWS, _PlatformEnum.LINUX)


def is_windows() -> bool:
    """
    return os is windows or not.

    Returns
    -------
    is_windows: bool
        true: windows, false: not windows.
    """
    system = _get_platform()
    return system == _PlatformEnum.WINDOWS


def is_linux() -> bool:
    """
    return os belongs to linux family or not.

    Returns
    -------
    is_linux: bool
        true: linux, false: not linux.
    """
    system = _get_platform()
    return system == _PlatformEnum.LINUX


def get_cpu_affinity() -> list[int] | None:
    """
    Get CPU affinity of the current process.

    Returns
    -------
    affinity : list[int] | None
        List of CPU core indices the process is allowed to run on.
        None if not supported on the current OS.
    
    Raises
    ------
    NotImplementedError
        If the OS does not support getting CPU affinity.
    """
    system = platform.system()
    if system == "Linux" or system == "Windows":
        import psutil
        p = psutil.Process()
        return p.cpu_affinity()
    elif system == "Darwin":
        raise NotImplementedError("MacOS does not support to get affinity.")
    else:
        raise NotImplementedError("Unsupported OS")
