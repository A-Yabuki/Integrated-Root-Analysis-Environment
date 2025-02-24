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
