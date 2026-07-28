"""
json module for dataclass instances.
It provides functions to encode and decode dataclass instances to and from JSON format.
The module supports nested dataclasses, optional fields, lists, sets, dictionaries, tuples, enums, and primitive types.
It also provides functions to read from and write to files.
"""

import json
import os
from dataclasses import MISSING, Field, fields, is_dataclass
from datetime import datetime
from enum import Enum, IntEnum, StrEnum
from types import NoneType, UnionType
from typing import Any, ClassVar, Protocol, Union, get_args, get_origin, get_type_hints

from dateutil import parser


class DataclassInstance(Protocol):
    """
    Protocol for dataclass instances.
    """

    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]


def _is_optional(tp: type) -> bool:
    return get_origin(tp) in (Union, UnionType) and NoneType in get_args(tp)


def _decode_value(tp: type, value: Any) -> Any:
    """
    Decode a value to the given type.
    This function supports the following types:

    - User defined types
        - dataclass

    - Sequences
        - List
        - set
        - dict
        - tuple

    - combined types
        - Optional
        - Union

    - basic types
        - None
        - datetime
        - enum
        - primitives (int, float, str, bool)

    Parameters
    ----------
    tp : type
        The type to decode to
    value : Any
        The value to decode

    Returns
    -------
    Any
        The decoded value
    """
    origin = get_origin(tp)
    args = get_args(tp)

    # None
    if tp is NoneType:
        if value is None:
            return value
        else:
            raise TypeError(f"cannot decode {value} as {tp}")

    # dataclass
    if is_dataclass(tp):
        return _decode_dataclass(tp, value)

    # Optional or Union
    if origin in (UnionType, Union):
        for t in args:
            try:
                return _decode_value(t, value)
            except Exception:
                pass

        raise TypeError(f"cannot decode {value} as {tp}")

    # list
    if origin is list:
        (t,) = args
        return [_decode_value(t, v) for v in value]

    # set
    if origin is set:
        (t,) = args
        return (_decode_value(t, v) for v in value)

    # dict
    if origin is dict:
        key_type, val_type = args
        return {_decode_value(key_type, k): _decode_value(val_type, v) for k, v in value.items()}

    # tuple
    if origin is tuple:
        if len(args) == 2 and args[1] is ...:
            # Variable length tuple
            return tuple(_decode_value(args[0], v) for v in value)

        return tuple(_decode_value(t, v) for t, v in zip(args, value))

    # datetime
    if tp is datetime:
        return parser.parse(value)

    if issubclass(tp, (Enum, StrEnum, IntEnum)):
        try:
            return tp(value)
        except Exception:
            raise TypeError(f"cannot decode {value} as {tp}")

    # int
    if tp is int:
        if type(value) is int:
            return value
        else:
            raise TypeError(f"cannot decode {value} as {tp}")

    # float
    if tp is float:
        if type(value) in (int, float):
            return tp(value)
        else:
            raise TypeError(f"cannot decode {value} as {tp}")

    # bool
    if tp is bool:
        if type(value) is bool:
            return value
        else:
            raise TypeError(f"cannot decode {value} as {tp}")

    # str
    if tp is str:
        if type(value) is str:
            return value
        else:
            raise TypeError(f"cannot decode {value} as {tp}")

    # Any
    return value


def _decode_dataclass(cls: type, data: dict) -> DataclassInstance:
    """
    Decode a dataclass instance from a dictionary.
    Parameters
    ----------
    cls : type
        The dataclass type to decode to
    data : dict
        The dictionary to decode from

    Returns
    -------
    DataclassInstance
        The decoded dataclass instance
    """
    # dataclass
    if not is_dataclass(cls):
        raise TypeError(f"cls must be dataclass, but {cls} was given")

    type_hints = get_type_hints(cls)
    kwargs = {}

    for f in fields(cls):
        name = f.name
        tp = type_hints[name]

        if name in data:
            kwargs[name] = _decode_value(tp, data[name])

        elif f.default is not MISSING or f.default_factory is not MISSING:
            # Omit the keyword so the dataclass constructor applies its
            # declared default. This also permits additive metadata fields.
            continue

        elif not _is_optional(tp) or tp is NoneType:
            raise KeyError(f"Key: {name} is required, but not found. You must assign a value of type: {tp} to the key.")

    return cls(**kwargs)


def _encode_value(tp: type, value: Any) -> Any:
    """
    Encode a value to a JSON-serializable format.
    This function supports the following types:

    - User defined types
        - dataclass

    - Sequences
        - List
        - set
        - dict
        - tuple

    - combined types
        - Optional
        - Union

    - basic types
        - None
        - datetime
        - enum
        - primitives (int, float, str, bool)

    Parameters
    ----------
    tp : type
        The type to encode to
    value : Any
        The value to encode

    Returns
    -------
    Any
        The encoded value
    """
    origin = get_origin(tp)
    args = get_args(tp)

    # None
    if value is None:
        return None

    # dataclass
    if is_dataclass(tp):
        return _encode_dataclass(value)

    # Optional or Union
    if origin in (UnionType, Union):
        for t in args:
            try:
                return _encode_value(t, value)
            except Exception:
                pass

        raise TypeError(f"cannot decode {value} as {tp}")

    # list
    if origin is list:
        (t,) = args
        return [_encode_value(t, v) for v in value]

    # set
    if origin is set:
        (t,) = args
        return (_encode_value(t, v) for v in value)

    # dict
    if origin is dict:
        key_type, val_type = args
        return {_encode_value(key_type, k): _encode_value(val_type, v) for k, v in value.items()}

    # tuple
    if origin is tuple:
        if len(args) == 2 and args[1] is ...:
            # Variable length tuple
            return tuple(_encode_value(args[0], v) for v in value)

        return tuple(_encode_value(t, v) for t, v in zip(args, value))

    # datetime
    if tp is datetime:
        return str(value)

    # enum
    if issubclass(tp, (Enum, StrEnum, IntEnum)):
        return value.value

    # primitives and others
    return value


def _encode_dataclass(src: DataclassInstance) -> dict[str, Any]:
    """
    Encode a dataclass instance to a JSON-serializable dictionary.
    Parameters
    ----------
    src : DataclassInstance
        The dataclass instance to encode

    Returns
    -------
    dict[str, Any]
        The encoded dictionary
    """
    # dataclass
    if not is_dataclass(src):
        raise TypeError(f"cls must be dataclass, but {src} was given")

    type_hints = get_type_hints(type(src))
    encoded = dict[str, Any]()
    for f in fields(src):
        name = f.name
        tp = type_hints[name]
        encoded[name] = _encode_value(tp, getattr(src, name))

    return encoded


def from_dict(cls: type, src: dict) -> DataclassInstance:
    """
    Decode a dataclass instance from a dictionary.
    Parameters
    ----------
    cls : type
        The dataclass type to decode to
    src : dict
        The dictionary to decode from

    Returns
    -------
    DataclassInstance
        The decoded dataclass instance
    """
    return _decode_dataclass(cls, src)


def from_str(cls: type, src: str) -> DataclassInstance:
    """
    Decode a dataclass instance from a JSON string.
    Parameters
    ----------
    cls : type
        The dataclass type to decode to
    src : str
        The JSON string to decode from

    Returns
    -------
    DataclassInstance
        The decoded dataclass instance
    """
    parsed = json.loads(src)
    return from_dict(cls, parsed)


def from_file(cls: type, src: Union[bytes, str, os.PathLike]) -> DataclassInstance:
    """
    Decode a dataclass instance from a JSON file.
    Parameters
    ----------
    cls : type
        The dataclass type to decode to
    src : str
        The JSON file to decode from

    Returns
    -------
    DataclassInstance
        The decoded dataclass instance
    """
    filename = os.fspath(src)
    with open(filename, "r", encoding="utf-8") as f:
        parsed = json.load(f)
    return from_dict(cls, parsed)


def to_dict(src: DataclassInstance) -> dict[str, Any]:
    """
    Encode a dataclass instance to a JSON-serializable dictionary.
    Parameters
    ----------
    src : DataclassInstance
        The dataclass instance to encode

    Returns
    -------
    dict[str, Any]
        The encoded dictionary
    """
    return _encode_dataclass(src)


def to_str(src: DataclassInstance) -> str:
    """
    Encode a dataclass instance to a JSON string.
    Parameters
    ----------
    src : DataclassInstance
        The dataclass instance to encode

    Returns
    -------
    str
        The encoded JSON string
    """
    return json.dumps(to_dict(src), ensure_ascii=False, indent=2, separators=(",", ":"))


def to_file(src: DataclassInstance, dst: Union[bytes, str, os.PathLike], encoding: str = "utf-8") -> None:
    """
    Encode a dataclass instance to a JSON file.
    Parameters
    ----------
    src : DataclassInstance
        The dataclass instance to encode
    dst : Union[bytes, str, os.PathLike]
        The JSON file to encode to
    encoding : str, optional
        The encoding to use for the file, by default "utf-8"
    """
    filename = os.fspath(dst)
    with open(filename, "w", encoding=encoding) as f:
        return json.dump(to_dict(src), f, ensure_ascii=False, indent=2, separators=(",", ":"))
