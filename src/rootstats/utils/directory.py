import glob

from rootstats.utils.path import hasext, isfile


def get_subdirectories(path: str, recursive: bool = False) -> list[str]:
    """
    get directory and file paths.

    Parameters
    ----------
    path: str
    recursive: bool

    Returns
    -------
    paths: list[str]
    """
    return glob.glob(path, recursive=recursive)


def get_filepaths(path: str, ext: str, recursive: bool = False) -> list[str]:
    """
    get file paths

    Parameters
    ----------
    path: str
    ext: str
    recursive: bool

    Returns
    -------
    filepaths: list[str]
    """
    return [path for path in glob.iglob(path, recursive=recursive) if isfile(path) and hasext(path, ext)]
