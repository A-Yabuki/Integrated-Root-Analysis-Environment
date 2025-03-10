import datetime
import os


def get_ext(path: str) -> str:
    """
    get a file extension from given path string

    Parameters
    ----------
    path: str

    Returns
    -------
    ext: str
    """
    return os.path.splitext(path)[-1]


def get_basename(path: str) -> str:
    """
    get a base name from given path string

    Parameters
    ----------
    path: str

    Returns
    -------
    filename: str
    """
    return os.path.basename(path)


def get_parentname(path: str) -> str:
    """
    get a parent dirname from given path string

    Parameters
    ----------
    path: str

    Returns
    -------
    parentname: str
    """
    if isfile(path):
        return os.path.dirname(path)
    
    else:
        return os.path.split(path)[0]


def isfile(path: str) -> bool:
    """
    check given path is filepath or not

    Parameters
    ----------
    path: str

    Returns
    -------
    isfile: bool
    """
    return os.path.isfile(path)


def isdir(path: str) -> bool:
    """
    check given path is dir or not

    Parameters
    ----------
    path: str

    Returns
    -------
    isdir: bool
    """
    return os.path.isdir(path)


def hasext(path: str, ext: str) -> bool:
    """
    check given path has same extension

    Parameters
    ----------
    path: str
    ext: str

    Returns
    -------
    hasext: bool
    """
    return get_ext(path) == ext


def append_datetime_suffix(path: str, dtime: datetime.datetime, format_: str = '%Y%m%d-%H%M%S') -> str:
    """
    Append datetime as suffix to the name of any directory or file.

    Parameters
    ----------
    path: str
        directory or file name
    dtime: datetime
        the suffix datetime
    format_: str
        datetime format

    Returns
    -------
    result: str
        if "path" is directory
            {path}_{formatted datetime}

        if "path" is file
            {path except extension}_{formatted_datetime}{extension}
    """
    name, ext = os.path.splitext(path)
    datetime_str = dtime.strftime(format_)
    result = f"{name}_{datetime_str}{ext}"
    return result
