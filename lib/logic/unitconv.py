"""
Unit conversion functions.
"""

def ppi2mmpp(ppi: float) -> float:
    """
    Convert given pixels per inch value to millimeters per pixel value.
    
    Parameters
    ----------
    ppi: float
        Pixels per inch.

    Returns
    -------
    mmpp: float
        mm per pixel.
    """

    if ppi <= 0:
        raise ValueError("Ppi value must be greater than zero.")

    return 25.4 / ppi


def px2mm(px: float, ppi: float) -> float:
    """
    Calculate the length of a line in millimeters from given pixel number.
    
    Parameters
    ----------
    px: float
        Pixels.
    ppi: float
        Pixels per inch.

    Returns
    -------
    mm: float
        Millimeters.
    """

    return px * ppi2mmpp(ppi)


def px2mm2(px: float, ppi: float) -> float:
    """
    Calculate the area of a square in square millimeters from given pixel number.
    
    Parameters
    ----------
    px: float
        Pixels.
    ppi: float
        Pixels per inch.

    Returns
    -------
    mm2: float
        Square millimeters.
    """

    return px * (ppi2mmpp(ppi) ** 2)
