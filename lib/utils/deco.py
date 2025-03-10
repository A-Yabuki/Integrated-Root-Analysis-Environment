import numbers
import time
import typing
import functools

def timeit(func: typing.Callable[..., typing.Any]) -> typing.Callable[..., float]:
    """
    Measures execution time of the given function.
    
    Parameters
    ----------
    func: Callable[..., Any]

    Returns
    -------
    wrapper: Callable[..., float]
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs) -> float:

        start_time = time.perf_counter()
        func(*args, **kwargs)
        end_time = time.perf_counter()

        consumed_time = end_time - start_time

        return consumed_time
    
    return wrapper


def vrange(min_value: numbers.Real, max_value: numbers.Real) -> typing.Callable[..., typing.Any]:
    """
    Method decorator that validates whether the given value is within the range.
    
    Parameters
    ----------
    min_value: Real
        minimum value
    
    max_value: Real
        maximum value
    
    Returns
    -------
    decorated_method: Callable[..., typing.Any]
    """
    def decorate(method: typing.Callable[..., typing.Any]) -> typing.Callable[..., typing.Any]:
        @functools.wraps(method)
        def wrapper(self: typing.Any, value: numbers.Real) -> typing.Any:
            if min_value <= value <= max_value:
                return method(self, value)
        
            else:
                raise ValueError(
                    f"{method.__name__} is out of range. {method.__name__} must be between {min_value} and {max_value}")

        return wrapper
    return decorate


def vtype(dtype: type) -> typing.Callable[..., typing.Any]:
    """
    Method decorator that validates whether the given value is an instance of the specified type.
    
    Parameters
    ----------
    dtype: type
    
    Returns
    -------
    decorated_method: Callable[..., typing.Any]
    """
    def decorate(method: typing.Callable[..., typing.Any]) -> typing.Callable[..., typing.Any]:
        @functools.wraps(method)
        def wrapper(self: typing.Any, value: typing.Any) -> typing.Any:
            if isinstance(value, dtype):
                return method(self, value)
        
            else:
                raise TypeError(f"{method.__name__}: expected {dtype} instance, but {type(value)}.")

        return wrapper
    return decorate
