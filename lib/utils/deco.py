import cProfile
import dataclasses
import functools
import io
import inspect
import pstats
import time
import tracemalloc
import typing

try:
    from typeguard import TypeCheckError
    from typeguard import check_type
except ImportError:  # pragma: no cover - optional until installed
    TypeCheckError = Exception  # type: ignore[misc,assignment]
    check_type = None  # type: ignore[misc,assignment]

_STRICT_TYPEGUARD_CONFIG: typing.Optional[typing.Any] = None
try:
    from typeguard import CollectionCheckStrategy
    from typeguard import TypeCheckConfiguration

    _STRICT_TYPEGUARD_CONFIG = TypeCheckConfiguration(
        collection_check_strategy=CollectionCheckStrategy.ALL_ITEMS,
    )
except (ImportError, AttributeError):  # pragma: no cover
    _STRICT_TYPEGUARD_CONFIG = None


def timeit(func: typing.Callable[..., typing.Any]) -> typing.Callable[..., typing.Any]:
    """
    Decorator to measure execution time of a function.

    Parameters
    ----------
    func : Callable[..., Any]
        The function whose execution time is to be measured.

    Returns
    -------
    Callable[..., Any]
        A wrapper function that measures execution time.
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs) -> float:
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()

        consumed_time = end_time - start_time
        print(f"{func.__name__} took {consumed_time :.4f} seconds")

        return result
    
    return wrapper


def validate(rules: dict[str, typing.Any]) -> typing.Callable[..., typing.Any]:
    """
    Decorator for type and range validation of function arguments.

    Parameters
    ----------
    rules : dict[str, Any]
        A dictionary specifying validation rules for function arguments.
        Each key is an argument name, and the value is a dictionary with
        optional 'type', 'min', and 'max' keys.
        
        e.g)
            rules =
                {
                    'arg_name': {'type': int, 'min': 0, 'max': 100},
                    ...
                }

    Returns
    -------
    Callable[..., Any]
        A wrapper function that validates arguments.
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # bind argname and argvalue
            sig = inspect.signature(func)
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            
            for name, rule in rules.items():
                if name not in bound.arguments:
                    continue  # Skip if specified arg is not given.
                value = bound.arguments[name]

                # Type validation
                if 'type' in rule and not isinstance(value, rule['type']):
                    raise TypeError(f"'{name}' must be of type {rule['type'].__name__}, got {type(value).__name__}")
                
                # Range validation (min)
                if 'min' in rule and value < rule['min']:
                    raise ValueError(f"'{name}' must be >= {rule['min']}, got {value}")
                
                # Range validation (max)
                if 'max' in rule and value > rule['max']:
                    raise ValueError(f"'{name}' must be <= {rule['max']}, got {value}")
            
            return func(*args, **kwargs)
        return wrapper
    return decorator


def _merged_type_hints_for_dataclass(dc_cls: type) -> dict[str, typing.Any]:
    merged: dict[str, typing.Any] = {}
    for base in dc_cls.__mro__:
        if base is object:
            continue
        ann = getattr(base, "__annotations__", None)
        if not ann:
            continue
        mod = inspect.getmodule(base)
        globalns = vars(mod) if mod is not None else {}
        localns = vars(dc_cls)
        merged.update(
            typing.get_type_hints(
                base,
                globalns=globalns,
                localns=localns,
                include_extras=True,
            )
        )
    return merged


def _instance_dataclass_field_names(dc_cls: type) -> frozenset[str]:
    instance_kind = dataclasses._FIELD  # noqa: SLF001
    return frozenset(
        f.name for f in dataclasses.fields(dc_cls) if f._field_type is instance_kind
    )


def _annotation_label(hint: typing.Any) -> str:
    if hint is typing.Any:
        return "Any"
    if isinstance(hint, type):
        return hint.__name__
    name = getattr(hint, "__name__", None)
    if isinstance(name, str) and name:
        return name
    text = str(hint).replace("typing.", "")
    return text if len(text) <= 160 else f"{text[:157]}..."


def validate_dataclass(cls: type) -> type:
    """
    Class decorator for strict runtime type checking of dataclass fields.

    Uses ``typeguard.check_type`` with collection item checks enabled. Field
    values are validated after ``__init__`` (via ``__post_init__``) and on each
    assignment for non-frozen dataclasses. For ``frozen=True``, only the
    post-init pass runs (initial values are set with ``object.__setattr__``).

    Apply above ``@dataclass``::

        @validate_dataclass
        @dataclasses.dataclass
        class Point:
            x: int
            y: int

    This requires the ``typeguard`` package (``pip install typeguard``).

    Parameters
    ----------
    cls : type
        A type produced by :func:`dataclasses.dataclass`.

    Returns
    -------
    type
        The same class, with ``__post_init__`` and optionally ``__setattr__``
        augmented.

    Raises
    ------
    TypeError
        When a field value does not match its type hint (same wording style as
        :func:`validate`).
    ImportError
        When ``typeguard`` is not installed.
    """
    if check_type is None:
        raise ImportError(
            "validate_dataclass requires the 'typeguard' package; install with: pip install typeguard"
        ) from None
    if not dataclasses.is_dataclass(cls):
        raise TypeError("validate_dataclass must be applied to a dataclass type")

    original_post_init = getattr(cls, "__post_init__", None)

    def _validate_field(name: str, value: typing.Any, hint: typing.Any) -> None:
        kwargs: dict[str, typing.Any] = {} #{"argname": name}
        if _STRICT_TYPEGUARD_CONFIG is not None:
            kwargs["forward_ref_policy"] = _STRICT_TYPEGUARD_CONFIG.forward_ref_policy
            kwargs["collection_check_strategy"] = _STRICT_TYPEGUARD_CONFIG.collection_check_strategy
            kwargs["typecheck_fail_callback"] = _STRICT_TYPEGUARD_CONFIG.typecheck_fail_callback
            #["config"] = _STRICT_TYPEGUARD_CONFIG
        try:
            check_type(value, hint, **kwargs)
        except TypeCheckError:
            raise TypeError(
                f"'{name}' must be of type {_annotation_label(hint)}, got {type(value).__name__}"
            ) from None

    def _validate_all_fields(instance: typing.Any) -> None:
        dc_cls = type(instance)
        names = _instance_dataclass_field_names(dc_cls)
        hints = _merged_type_hints_for_dataclass(dc_cls)
        for name in names:
            if name not in hints:
                continue
            try:
                value = getattr(instance, name)
            except AttributeError:
                continue
            _validate_field(name, value, hints[name])

    def __post_init__(self: typing.Any) -> None:
        if original_post_init is not None:
            original_post_init(self)
        _validate_all_fields(self)

    cls.__post_init__ = __post_init__  # type: ignore[assignment]

    if not cls.__dataclass_params__.frozen:

        def __setattr__(self: typing.Any, name: str, value: typing.Any) -> None:
            dc_cls = type(self)
            names = _instance_dataclass_field_names(dc_cls)
            hints = _merged_type_hints_for_dataclass(dc_cls)
            if name in names and name in hints:
                _validate_field(name, value, hints[name])
            object.__setattr__(self, name, value)

        cls.__setattr__ = __setattr__  # type: ignore[assignment]

    return cls


def watchmem(verbose: bool=False) -> typing.Callable[..., typing.Any]:
    """
    Decorator to measure memory usage of a function.

    Parameters
    ----------
    verbose : bool, optional
        If True, prints detailed memory usage statistics.

    Returns
    -------
    Callable[..., Any]
        A wrapper function that measures memory usage.
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            tracemalloc.start()
            snapshot1 = tracemalloc.take_snapshot()

            result = func(*args, **kwargs)

            snapshot2 = tracemalloc.take_snapshot()
            tracemalloc.stop()

            stats = snapshot2.compare_to(snapshot1, 'lineno')
            total_memory = sum(stat.size_diff for stat in stats)

            print(f"[MEMORY] {func.__name__} used {total_memory / 1024:.2f} KiB")

            if verbose:
                print("[DETAIL]")
                for stat in stats[:10]:
                    print(stat)

            return result
        return wrapper
    return decorator


def profile(func: typing.Callable[..., typing.Any]) -> typing.Callable[..., typing.Any]:
    """
    Decorator to profile a function's performance.

    Parameters
    ----------
    func : Callable[..., Any]
        The function to be profiled.

    Returns
    -------
    Callable[..., Any]
        A wrapper function that profiles the function's performance.
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        profiler = cProfile.Profile()
        profiler.enable()
        result = func(*args, **kwargs)
        profiler.disable()

        stream = io.StringIO()
        stats = pstats.Stats(profiler, stream=stream).sort_stats('cumulative')
        stats.print_stats(10)  # print top 10
        print(stream.getvalue())

        return result
    return wrapper


def retry(retries=3, delay=1, exceptions=(Exception,)):
    """
    Decorator to retry a function call upon failure.

    Parameters
    ----------
    retries : int, optional
        The number of retry attempts. Default is 3.
    delay : int, optional
        The delay between retries in seconds. Default is 1.
    exceptions : tuple, optional
        A tuple of exception classes that trigger a retry. Default is (Exception,).

    Returns
    -------
    Callable[..., Any]
        A wrapper function that retries the function call.
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for i in range(retries):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    print(f"[RETRY] Attempt {i+1} failed: {e}")
                    time.sleep(delay)
            return func(*args, **kwargs)  # throw exception at last try.
        return wrapper
    return decorator
