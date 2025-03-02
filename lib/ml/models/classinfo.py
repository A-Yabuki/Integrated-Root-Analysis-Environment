from typing import NamedTuple

class ClassInfo(NamedTuple):
    """
    Class Information
    
    Members
    -------
    class_id: int
    name: str
    color: tuple[int, int, int]
    weight: int
    is_ignored: bool
    """
    class_id: int
    name: str
    color: tuple[int, int, int]
    weight: int
    is_ignored: bool
