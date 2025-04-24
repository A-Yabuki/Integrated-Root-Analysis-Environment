import os
import tempfile
import time
import logging
import pytest
from lib.logging.filehandler import DualRotatingFileHandler
from lib.logging.logger import AsyncLogger

@pytest.fixture
def temp_log_dir():
    """Create a temporary directory for log files"""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield temp_dir

@pytest.fixture
def log_file(temp_log_dir):
    """Create a log file path in the temporary directory"""
    return os.path.join(temp_log_dir, "test.log")

def test_dual_rotating_file_handler_size_rotation(log_file):
    """Test size-based rotation of DualRotatingFileHandler"""
    # Create a handler with small maxBytes for testing
    handler = DualRotatingFileHandler(
        filename=log_file,
        maxBytes=100,  # Small size for testing
        backupCount=3,
        encoding='utf-8'
    )
    
    logger = logging.getLogger('test_size_rotation')
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    
    # Write enough logs to trigger rotation
    for i in range(10):
        logger.info(f"Test message {i}" * 10)  # Make messages large enough to trigger rotation
    
    handler.close()
    
    # Check if backup files were created
    assert os.path.exists(log_file)
    for i in range(1, 4):
        backup_file = f"{log_file}.{i}"
        assert os.path.exists(backup_file)

def test_dual_rotating_file_handler_time_rotation(log_file):
    """Test time-based rotation of DualRotatingFileHandler"""
    handler = DualRotatingFileHandler(
        filename=log_file,
        when='S',  # Rotate every second for testing
        interval=1,
        backupCount=2,
        encoding='utf-8'
    )
    
    logger = logging.getLogger('test_time_rotation')
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    
    # Write logs and wait for rotation
    logger.info("First message")
    time.sleep(2)  # Wait for rotation
    logger.info("Second message")
    
    handler.close()
    
    # Check if time-based backup was created
    assert os.path.exists(log_file)
    backup_files = [f for f in os.listdir(os.path.dirname(log_file)) 
                   if f.startswith(os.path.basename(log_file))]
    assert len(backup_files) > 1

def test_async_logger_basic(log_file):
    """Test basic functionality of AsyncLogger"""
    # Create a file handler
    file_handler = DualRotatingFileHandler(
        filename=log_file,
        encoding='utf-8'
    )
    
    # Create async logger
    logger = AsyncLogger('test_async', logging.INFO, file_handler)
    
    # Log messages at different levels
    logger.log(logging.INFO, "Test info message")
    logger.log(logging.WARNING, "Test warning message")
    logger.log(logging.ERROR, "Test error message")
    
    # Stop the logger
    logger.stop()
    
    # Read the log file and verify contents
    with open(log_file, 'r', encoding='utf-8') as f:
        content = f.read()
        assert "Test info message" in content
        assert "Test warning message" in content
        assert "Test error message" in content

def test_async_logger_level_change(log_file):
    """Test changing log level in AsyncLogger"""
    file_handler = DualRotatingFileHandler(
        filename=log_file,
        encoding='utf-8'
    )
    
    logger = AsyncLogger('test_level_change', logging.WARNING, file_handler)
    
    # Log messages at different levels
    logger.log(logging.INFO, "This should not appear")
    logger.log(logging.WARNING, "This should appear")
    
    # Change level and log again
    logger.setLevel(logging.INFO)
    logger.log(logging.INFO, "This should appear now")
    
    logger.stop()
    
    # Verify log contents
    with open(log_file, 'r', encoding='utf-8') as f:
        content = f.read()
        assert "This should not appear" not in content
        assert "This should appear" in content
        assert "This should appear now" in content

def test_async_logger_multiple_handlers(log_file):
    """Test AsyncLogger with multiple handlers"""
    # Create two file handlers
    handler1 = DualRotatingFileHandler(
        filename=log_file + ".1",
        encoding='utf-8'
    )
    handler2 = DualRotatingFileHandler(
        filename=log_file + ".2",
        encoding='utf-8'
    )
    
    logger = AsyncLogger('test_multiple_handlers', logging.INFO, handler1, handler2)
    
    # Log a message
    logger.log(logging.INFO, "Test message for multiple handlers")
    
    logger.stop()
    
    # Verify both log files contain the message
    for i in range(1, 3):
        with open(f"{log_file}.{i}", 'r', encoding='utf-8') as f:
            content = f.read()
            assert "Test message for multiple handlers" in content
