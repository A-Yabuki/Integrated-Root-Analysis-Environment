"""
Memory utilities
"""

def get_memory_usage() -> dict[str, float]:
    """
    Get current memory usage information.
    
    Returns
    -------
    dict[str, float]
        Dictionary containing memory usage information in MB.
    """
    import psutil
    import gc
    
    # Force garbage collection
    gc.collect()
    
    process = psutil.Process()
    memory_info = process.memory_info()
    
    return {
        "rss": memory_info.rss / 1024 / 1024,  # Resident Set Size in MB
        "vms": memory_info.vms / 1024 / 1024,  # Virtual Memory Size in MB
        "percent": process.memory_percent(),    # Memory usage percentage
    }
