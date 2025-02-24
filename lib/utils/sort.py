import re
import typing


def cvt_numeric_string_to_integer(value: str) -> list[typing.Any]:
    """
    converts all numeric partial strings to integers.
    Parameters
    ----------
    value : str

    Returns
    -------
    parts : list[Any]
        elements ... [str, int, str, int, ...]
    """
    
    numbers = re.compile(r'(\d+)')
    parts = numbers.split(value)
    parts[1::2] = map(int, parts[1::2])
    return parts
