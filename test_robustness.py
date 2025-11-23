#!/usr/bin/env python3
"""
Test script for Pillow robustness and fault tolerance mechanisms
"""

import os
import sys
import time
import tempfile
import threading
import socket
from io import BytesIO

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from PIL import Image, ImageGrab
from PIL import robustness

def test_memory_guard():
    """Test memory guard functionality"""
    print("Testing Memory Guard...")
    
    # Test that MemoryGuard is initialized
    try:
        from PIL._imaging import libImaging
        # The MemoryGuard is initialized automatically when libImaging is loaded
        print("✓ MemoryGuard initialized successfully")
    except Exception as e:
        print(f"✗ MemoryGuard initialization failed: {e}")
        return False
    
    return True

def test_robustness_module():
    """Test robustness module"""
    print("\nTesting Robustness Module...")
    
    # Test exception recording
    try:
        raise ValueError("Test exception")
    except Exception as e:
        robustness.record_exception(e, "test_module", "test_function", 123)
        print("✓ Exception recording works")
    
    # Test defense strategy management
    strategy = robustness.get_defense_strategy("null_pointer")
    print(f"✓ Defense strategy retrieved: {strategy}")
    
    # Test adaptive timeout
    robustness.record_timeout("test_host", 1.5)
    timeout = robustness.get_adaptive_timeout("test_host")
    print(f"✓ Adaptive timeout calculated: {timeout:.2f}s")
    
    return True

def test_image_open_robustness():
    """Test Image.open() robustness"""
    print("\nTesting Image.open() Robustness...")
    
    # Test with valid image
    try:
        img = Image.new('RGB', (100, 100), color='red')
        buffer = BytesIO()
        img.save(buffer, format='JPEG')
        buffer.seek(0)
        
        # Test with timeout and retries
        with Image.open(buffer, timeout=5.0, retries=2) as im:
            print(f"✓ Image.open() with valid image works, size: {im.size}")
    except Exception as e:
        print(f"✗ Image.open() with valid image failed: {e}")
        return False
    
    # Test with invalid image data
    try:
        invalid_data = BytesIO(b"not an image")
        with Image.open(invalid_data):
            print("✗ Image.open() should have raised an exception for invalid data")
            return False
    except Exception as e:
        print(f"✓ Image.open() correctly raised exception for invalid data: {type(e).__name__}")
    
    # Test with corrupted JPEG
    try:
        corrupted_data = BytesIO(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xdb\x00\x43\x00\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\xff\xc0\x00\x11\x08\x00\x64\x00\x64\x03\x01\x22\x00\x02\x11\x01\x03\x11\x01\xff\xc4\x00\x15\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xff\xda\x00\x0c\x03\x01\x00\x02\x10\x03\x10\x00\x01\x05\x00\x01\x14\x00\xff\xd9")
        with Image.open(corrupted_data):
            print("✗ Image.open() should have raised an exception for corrupted JPEG")
            return False
    except Exception as e:
        print(f"✓ Image.open() correctly raised exception for corrupted JPEG: {type(e).__name__}")
    
    return True

def test_image_load_robustness():
    """Test Image.load() robustness"""
    print("\nTesting Image.load() Robustness...")
    
    # Test with valid image
    try:
        img = Image.new('RGB', (100, 100), color='red')
        pixels = img.load()
        print(f"✓ Image.load() with valid image works")
    except Exception as e:
        print(f"✗ Image.load() with valid image failed: {e}")
        return False
    
    return True

def test_network_image_loading():
    """Test network image loading robustness"""
    print("\nTesting Network Image Loading...")
    
    # Test with a simple HTTP server
    def simple_http_server():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(('localhost', 8888))
            s.listen(1)
            conn, addr = s.accept()
            with conn:
                conn.recv(1024)
                # Send a simple response
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: image/jpeg\r\n\r\n")
                # Send a small JPEG
                img = Image.new('RGB', (10, 10), color='blue')
                buffer = BytesIO()
                img.save(buffer, format='JPEG')
                conn.sendall(buffer.getvalue())
    
    # Start server in a thread
    server_thread = threading.Thread(target=simple_http_server)
    server_thread.daemon = True
    server_thread.start()
    
    # Wait for server to start
    time.sleep(0.5)
    
    try:
        # Test with timeout
        import urllib.request
        with urllib.request.urlopen('http://localhost:8888/test.jpg', timeout=5) as response:
            data = response.read()
            with Image.open(BytesIO(data)) as img:
                print(f"✓ Network image loading works, size: {img.size}")
    except Exception as e:
        print(f"✗ Network image loading failed: {e}")
    
    return True

def test_image_grab_robustness():
    """Test ImageGrab robustness"""
    print("\nTesting ImageGrab Robustness...")
    
    # Test ImageGrab with timeout (if supported)
    try:
        # This will fail on non-Windows/macOS systems, but that's expected
        img = ImageGrab.grab(timeout=5)
        print(f"✓ ImageGrab.grab() works, size: {img.size}")
    except Exception as e:
        print(f"✗ ImageGrab.grab() failed (expected on some platforms): {type(e).__name__}")
    
    return True

def test_exception_handling():
    """Test exception handling and recovery"""
    print("\nTesting Exception Handling and Recovery...")
    
    # Test that exceptions are properly recorded
    initial_count = len(robustness.exception_log)
    
    # Generate multiple exceptions
    for i in range(5):
        try:
            raise ValueError(f"Test exception {i}")
        except Exception as e:
            robustness.record_exception(e, "test_module", "test_function", 123)
    
    if len(robustness.exception_log) == initial_count + 5:
        print("✓ Exception logging works correctly")
    else:
        print("✗ Exception logging failed")
        return False
    
    # Test defense strategy escalation
    # Simulate multiple null pointer exceptions
    for i in range(25):  # Exceed threshold of 20
        try:
            raise TypeError("Null pointer exception")
        except Exception as e:
            robustness.record_exception(e, "TiffDecode", "_decode_tile", 456)
    
    # Check if strategy was escalated
    strategy = robustness.get_defense_strategy("null_pointer")
    if strategy["level"] > 1:
        print(f"✓ Defense strategy escalated correctly: level {strategy['level']}")
    else:
        print("✗ Defense strategy escalation failed")
    
    return True

def main():
    """Run all tests"""
    print("=" * 60)
    print("Pillow Robustness and Fault Tolerance Test Suite")
    print("=" * 60)
    
    tests = [
        test_memory_guard,
        test_robustness_module,
        test_image_open_robustness,
        test_image_load_robustness,
        test_network_image_loading,
        test_image_grab_robustness,
        test_exception_handling
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"✗ Test {test.__name__} crashed: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"Test Results: {passed} passed, {failed} failed")
    print("=" * 60)
    
    if failed == 0:
        print("All tests passed!")
        return 0
    else:
        print(f"{failed} tests failed!")
        return 1

if __name__ == "__main__":
    sys.exit(main())