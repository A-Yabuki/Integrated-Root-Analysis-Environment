"""
Cache utilities
"""

import hashlib
import os
import pickle
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


class DiskCacheManager:
    """
    Manages disk caching to reduce memory usage.

    This class provides functionality to cache data on disk and retrieve it
    when needed, enabling memory-efficient data loading.
    """

    def __init__(self, cache_dir: os.PathLike | None = None, cleanup_on_exit: bool = False):
        """
        Initialize the disk cache manager.

        Parameters
        ----------
        cache_dir : os.PathLike | None
            Directory for cache files. If None, uses system temp directory.
        cleanup_on_exit : bool, default False
            If True, clears all cached data when the instance is destroyed.
        """
        if cache_dir is None:
            cache_dir = tempfile.gettempdir()
        else:
            cache_dir = os.fspath(cache_dir)

        self.cache_dir = Path(cache_dir) / "ml_data_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cleanup_on_exit = cleanup_on_exit

    def __del__(self):
        """Cleanup when instance is destroyed."""
        if self.cleanup_on_exit:
            try:
                self.clear_cache()
            except Exception:
                # Ignore errors during cleanup to avoid issues during garbage collection
                pass

    def _get_cache_path(self, data_hash: str) -> Path:
        """Get the cache file path for a given data hash."""
        return self.cache_dir / f"{data_hash}.pkl"

    def _compute_hash(self, data: Any) -> str:
        """Compute a hash for the data to use as cache key."""
        if isinstance(data, np.ndarray):
            return hashlib.md5(data.tobytes()).hexdigest()
        elif isinstance(data, (str, Path)):
            return hashlib.md5(str(data).encode()).hexdigest()
        else:
            return hashlib.md5(pickle.dumps(data)).hexdigest()

    def cache_data(self, data: Any, data_hash: str | None = None) -> str:
        """
        Cache data to disk.

        Parameters
        ----------
        data : Any
            Data to cache
        data_hash : str | None
            Hash to use as cache key. If None, computed automatically.

        Returns
        -------
        str
            The hash used as cache key
        """
        if data_hash is None:
            data_hash = self._compute_hash(data)

        cache_path = self._get_cache_path(data_hash)

        # Only cache if not already cached
        if not cache_path.exists():
            with open(cache_path, "wb") as f:
                pickle.dump(data, f)

        return data_hash

    def load_cached_data(self, data_hash: str) -> Any:
        """
        Load data from cache.

        Parameters
        ----------
        data_hash : str
            Hash of the data to load

        Returns
        -------
        Any
            Cached data

        Raises
        ------
        FileNotFoundError
            If cached data not found
        """
        cache_path = self._get_cache_path(data_hash)

        if not cache_path.exists():
            raise FileNotFoundError(f"Cached data not found: {data_hash}")

        with open(cache_path, "rb") as f:
            return pickle.load(f)

    def is_cached(self, data_hash: str) -> bool:
        """Check if data is cached."""
        return self._get_cache_path(data_hash).exists()

    def clear_cache(self) -> None:
        """Clear all cached data."""
        for cache_file in self.cache_dir.glob("*.pkl"):
            cache_file.unlink()

    def clear_prefix(self, prefix: str) -> int:
        """Remove cache entries whose explicit keys start with a prefix.

        Parameters
        ----------
        prefix:
            Cache-key prefix. Only files created with a matching explicit key
            are removed.

        Returns
        -------
        int
            Number of cache files removed.
        """
        removed = 0
        for cache_file in self.cache_dir.glob(f"{prefix}*.pkl"):
            cache_file.unlink()
            removed += 1
        return removed
