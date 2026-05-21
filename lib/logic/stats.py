"""
Statistical computations module for online data processing.

This module provides classes and functions for computing statistical measures
in an online fashion, meaning statistics are updated as new data arrives without
storing the entire dataset in memory.
"""

import numpy as np
import numpy.typing as npt

class OnlineStats:
    """
    Online statistical computations using Welford's algorithm.
    
    This class implements Welford's online algorithm for computing running mean,
    variance, and standard deviation. It is particularly useful for large datasets
    or streaming data where storing all values in memory is impractical.
    
    Attributes
    ----------
    _count : int
        Number of samples processed
    _delta : float or ndarray
        Difference between current value and mean
    _M2 : float or ndarray
        Sum of squares of differences from the current mean
    _mu : float or ndarray
        Current mean
    _sigma : float or ndarray
        Current standard deviation
    
    Notes
    -----
    The algorithm uses a numerically stable method to compute variance and
    standard deviation that minimizes round-off error in the running computation.
    """
    
    def __init__(self):
        """
        Initialize an empty online statistics calculator.
        
        All statistics are initialized to zero and updated as new values
        are input using the input() method.
        """
        self._count = 0
        self._delta = 0
        self._M2 = 0  # sum of squares of deviations
        self._mu = 0
        self._sigma = 0

    @property
    def count(self) -> int:
        """
        Get the number of input values

        Returns
        -------
        int
            The number of input values.
        """
        return self._count

    @property
    def mean(self) -> np.floating | npt.NDArray[np.floating]:
        """
        Get the current mean of all input values.
        
        Returns
        -------
        np.floating or ndarray
            The mean value. Returns a scalar for scalar inputs or an array
            for array inputs.
        """
        return self._mu
    
    @property
    def variance(self) -> np.floating | npt.NDArray[np.floating]:
        """
        Get the current unbiased variance of all input values.
        
        Returns
        -------
        np.floating or ndarray
            The variance value. Returns a scalar for scalar inputs or an array
            for array inputs.
        
        Notes
        -----
        Uses (n-1) denominator for unbiased estimation.
        """
        return self._M2 / (self._count - 1)

    @property    
    def std(self) -> np.floating | npt.NDArray[np.floating]:
        """
        Get the current standard deviation of all input values.
        
        Returns
        -------
        np.floating or ndarray
            The standard deviation value. Returns a scalar for scalar inputs
            or an array for array inputs.
        
        Notes
        -----
        Computed as the square root of the unbiased variance.
        """
        return np.sqrt(self.variance)

    def update(self, x: np.floating | npt.NDArray[np.floating]) -> None:
        """
        Update statistics with a new input value using Welford's online algorithm.
        
        Parameters
        ----------
        x : np.floating or ndarray
            New value to include in statistical computations
        
        Notes
        -----
        The algorithm updates the statistics in the following steps:
        1. Increment count
        2. Calculate difference between new value and current mean
        3. Update mean using the difference
        4. Update sum of squared differences (M2)
        
        This method provides numerically stable updates for mean, variance,
        and standard deviation without requiring storage of previous values.
        """
        self._count += 1
        
        # update delta
        self._delta = x - self._mu

        # update mu
        self._mu = self._mu + self._delta / self._count

        # update M2
        self._M2 = self._M2 + self._delta * (x - self._mu)
