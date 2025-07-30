"""
Time series analysis functions.

This module provides functions to analyze time series data.
"""

import numpy as np
import numpy.typing as npt
import cvxpy as cp
import scipy as scipy

from .exceptions import UnsuitableSolutionException


def l1_trend(y: npt.NDArray[np.float32], vlambda: float = 0.05, debug: bool=False) -> npt.NDArray[np.float32]:
    """
    l1 trend filter
    https://web.stanford.edu/~boyd/papers/pdf/l1_trend_filter.pdf

    Parameters
    ----------
    y: 'np.ndarray[np.float32] 1-dimension'
        time series data to be analyzed

    vlambda: float
        a nonnegative parameter used to control the trade-off
        between smoothness of x and size of the residual.

    debug: bool
        enable debug mode

    Returns
    -------
    solved: 'np.ndarray[np.float32] N-dimension'
        the trend of the time series data
    """
    # Load time series data.
    n = y.size

    # Form second difference matrix.
    e = np.ones((1, n))
    d = scipy.sparse.spdiags(np.vstack((e, -2*e, e)), range(3), n-2, n)

    # Solve l1 trend filtering problem.
    x = cp.Variable(shape=n)
    obj = cp.Minimize(0.5 * cp.sum_squares(y - x)
                      + vlambda * cp.norm(d @ x, 1))
    prob = cp.Problem(obj)

    # ECOS and SCS solvers fail to converge before
    # the iteration limit. Use CVXOPT instead.
    prob.solve(solver=cp.CVXOPT, verbose=True)

    if debug:
        print('Solver status: {}'.format(prob.status))

    # Check for error.
    if prob.status != cp.OPTIMAL:
        raise UnsuitableSolutionException("Solver did not converge when calculating l1 trend.")

    if debug:
        print("optimal objective value: {}".format(obj.value))
    
    return x.value
