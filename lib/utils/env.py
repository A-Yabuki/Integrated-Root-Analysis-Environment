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
