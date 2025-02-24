import typing


def is_iterable(obj: typing.Any) -> bool:
    """
    check whether given object is iterable or implements iterator protocol or not.
    
    Parameters
    ----------
    obj : Any

    Returns
    -------
    is_iterable: bool
    """
    try:
        _ = iter(obj)
    except TypeError:
        return False
    else:
        return True


def is_non_or_empty(seq: typing.Sequence[typing.Any]) -> bool:
    """
    evaluates given seq is empty or not empty.
    
    Parameters
    ----------
    seq : Sequence
    
    Returns
    -------
    is_null_or_empty : None    
    """
    return True if (seq is None or len(seq) == 0) else False
