def cvt_dpi2mmpd(dpi: float) -> float:
    """
    Convert given dot per inch value to mm per dot value.
    
    Parameters
    ----------
    dpi: float
        Dots per inch.

    Returns
    -------
    mmpd: float
        mm per dot.
    """

    if dpi <= 0:
        raise ValueError("Dpi value must be greater than zero.")

    return 25.4 / dpi
