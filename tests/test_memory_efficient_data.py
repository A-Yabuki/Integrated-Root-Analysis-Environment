#!/usr/bin/env python3
"""
Test script for memory-efficient ML data classes.

This script demonstrates the memory usage improvements of the new
disk caching and lazy loading implementation.
"""

import numpy as np
import tempfile
from pathlib import Path
import sys
import os

# Add the lib directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'lib'))

from lib.ml.models.data import (
    MatMLData, SupervisedMLData, LazySupervisedMLDataset
)
from lib.utils.cache import DiskCacheManager
from lib.utils.mem import get_memory_usage

def create_test_data(size: tuple = (1000, 1000, 3)) -> np.ndarray:
    """Create test image data."""
    return np.random.randint(0, 255, size, dtype=np.uint8)


def test_disk_caching():
    """Test disk caching functionality."""
    print("Testing disk caching...")
    
    # Create test data
    img_data = create_test_data((500, 500, 3))
    label_data = create_test_data((500, 500))
    
    # Test with disk caching
    with tempfile.TemporaryDirectory() as temp_dir:
        cache_manager = DiskCacheManager(temp_dir)
        
        # Create MLData objects with disk caching
        img_ml = MatMLData(img_data, use_disk_cache=True, cache_manager=cache_manager)
        label_ml = MatMLData(label_data, use_disk_cache=True, cache_manager=cache_manager)
        
        # Test data access
        assert np.array_equal(img_ml.data, img_data)
        assert np.array_equal(label_ml.data, label_data)
        
        # Test compression
        img_ml.compress()
        label_ml.compress()
        
        # Data should still be accessible after compression
        assert np.array_equal(img_ml.data, img_data)
        assert np.array_equal(label_ml.data, label_data)
        
        print("✓ Disk caching test passed")


def test_memory_usage():
    """Test memory usage with and without disk caching."""
    print("Testing memory usage...")
    
    # Get initial memory usage
    initial_memory = get_memory_usage()
    print(f"Initial memory usage: {initial_memory['rss']:.2f} MB")
    
    # Create large dataset
    large_data = []
    for i in range(10):
        img_data = create_test_data((1000, 1000, 3))
        label_data = create_test_data((1000, 1000))
        
        img_ml = MatMLData(img_data, use_disk_cache=True)
        label_ml = MatMLData(label_data, use_disk_cache=True)
        supervised_data = SupervisedMLData(img_ml, label_ml, use_disk_cache=True)
        
        large_data.append(supervised_data)
    
    # Check memory after creating data
    after_creation = get_memory_usage()
    print(f"Memory after creating data: {after_creation['rss']:.2f} MB")
    
    # Compress all data
    for data in large_data:
        data.compress()
    
    # Check memory after compression
    after_compression = get_memory_usage()
    print(f"Memory after compression: {after_compression['rss']:.2f} MB")
    
    # Test data access still works
    for data in large_data:
        assert data.data is not None
        assert data.label is not None
    
    print("✓ Memory usage test passed")


def test_lazy_loading():
    """Test lazy loading functionality."""
    print("Testing lazy loading...")
    
    # Create mock data loader function
    def mock_data_loader(img_path: Path, label_path: Path):
        img_data = create_test_data((100, 100, 3))
        label_data = create_test_data((100, 100))
        
        img_ml = MatMLData(img_data, use_disk_cache=True)
        label_ml = MatMLData(label_data, use_disk_cache=True)
        return SupervisedMLData(img_ml, label_ml, use_disk_cache=True)
    
    # Create mock transform
    class MockTransform:
        def transform(self, data):
            return data.data, data.label
    
    # Create test paths
    test_paths = [(Path(f"img_{i}.png"), Path(f"label_{i}.png")) for i in range(5)]
    
    # Create lazy dataset
    lazy_dataset = LazySupervisedMLDataset(
        test_paths, MockTransform(), mock_data_loader, use_disk_cache=True
    )
    
    # Test dataset length
    assert len(lazy_dataset) == 5
    
    # Test data access
    for i in range(len(lazy_dataset)):
        img, label = lazy_dataset[i]
        assert img is not None
        assert label is not None
    
    print("✓ Lazy loading test passed")


def main():
    """Run all tests."""
    print("Running memory-efficient ML data tests...\n")
    
    try:
        test_disk_caching()
        print()
        
        test_memory_usage()
        print()
        
        test_lazy_loading()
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
