"""
Utility functions for parallel execution of tasks.
"""

from typing import Any, Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed


def exec_parallel(func: Callable[..., Any], arg_list: Iterable[Iterable[Any]], max_workers: int=16) -> dict[int, Any]:
    """
    Execute a function in parallel using multiple threads.
    
    Parameters
    ----------
    func : Callable[..., Any]
        Function to be executed in parallel
    arg_list : Iterable[Iterable[Any]]
        List of arguments to be passed to the function
    max_workers : int, optional
        Maximum number of threads to use, by default 16
    
    Returns
    -------
    dict[int, Any]
        Dictionary mapping the index of the argument to the result of the function
    """

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = { executor.submit(func, *args): idx for idx, args in enumerate(arg_list) }
        results = {}

        for future in as_completed(futures):
            result = future.result()
            results[futures[future]] = result
    
    return results
