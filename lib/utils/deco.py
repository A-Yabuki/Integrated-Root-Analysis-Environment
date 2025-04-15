import cProfile
import functools
import io
import inspect
import pstats
import time
import tracemalloc
import typing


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
