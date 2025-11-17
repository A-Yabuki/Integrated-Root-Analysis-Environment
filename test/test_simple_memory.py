#!/usr/bin/env python3
"""
Simple test script for memory-efficient ML data classes.

This script tests the basic functionality without external dependencies.
"""

import tempfile
from pathlib import Path
import sys
import os

# Add the lib directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'lib'))

from lib.utils.cache import DiskCacheManager


def test_disk_cache_manager():
    """Test the DiskCacheManager functionality."""
    print("Testing DiskCacheManager...")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        cache_manager = DiskCacheManager(temp_dir)
        
        # Test data
        test_data = "Hello, World!"
        test_data2 = [1, 2, 3, 4, 5]
        
        # Test caching
        hash1 = cache_manager.cache_data(test_data)
        hash2 = cache_manager.cache_data(test_data2)
        
        assert hash1 != hash2, "Different data should have different hashes"
        
        # Test loading
        loaded_data1 = cache_manager.load_cached_data(hash1)
        loaded_data2 = cache_manager.load_cached_data(hash2)
        
        assert loaded_data1 == test_data, "Loaded data should match original"
        assert loaded_data2 == test_data2, "Loaded data should match original"
        
        # Test cache existence
        assert cache_manager.is_cached(hash1), "Data should be cached"
        assert cache_manager.is_cached(hash2), "Data should be cached"
        
        print("✓ DiskCacheManager test passed")


def test_cache_directory_creation():
    """Test that cache directory is created properly."""
    print("Testing cache directory creation...")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        cache_dir = Path(temp_dir) / "test_cache"
        cache_manager = DiskCacheManager(cache_dir)
        
        assert cache_manager.cache_dir.exists(), "Cache directory should be created"
        assert cache_manager.cache_dir.is_dir(), "Cache directory should be a directory"
        
        print("✓ Cache directory creation test passed")


def main():
    """Run all tests."""
    print("Running simple memory-efficient ML data tests...\n")
    
    try:
        test_disk_cache_manager()
        print()
        
        test_cache_directory_creation()
        print()
        
        print("All tests passed! ✓")
        
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
