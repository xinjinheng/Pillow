from PIL import Image, ImageFile, robustness
import io
import os
import pytest

# 测试异常监控器
def test_exception_monitor():
    # 清除现有记录
    robustness.global_exception_monitor.clear_records()
    
    # 记录一个异常
    robustness.global_exception_monitor.record_exception(
        exception_type=robustness.ExceptionType.NULL_POINTER,
        module="test",
        function="test_exception_monitor",
        message="Test null pointer exception"
    )
    
    # 检查异常统计
    stats = robustness.global_exception_monitor.get_exception_stats()
    assert stats.get(robustness.ExceptionType.NULL_POINTER, 0) == 1
    
    # 测试阈值检查
    # 连续记录多个异常
    for i in range(20):
        robustness.global_exception_monitor.record_exception(
            exception_type=robustness.ExceptionType.NULL_POINTER,
            module="test",
            function="test_exception_monitor",
            message=f"Test null pointer exception {i}"
        )
    
    # 检查是否触发了防御策略
    assert robustness.global_exception_monitor.is_strategy_enabled(robustness.DefenseStrategyType.MEMORY_PAGE_LOCK)
    
    print("Exception monitor test passed")

# 测试robust装饰器
def test_robust_decorator():
    # 清除现有记录
    robustness.global_exception_monitor.clear_records()
    
    # 创建一个会抛出异常的函数
    @robustness.robust(retry=True, max_retries=3)
    def faulty_function():
        raise ValueError("Test error")
    
    # 测试重试机制
    with pytest.raises(ValueError):
        faulty_function()
    
    # 检查异常统计
    stats = robustness.global_exception_monitor.get_exception_stats()
    assert stats.get(robustness.ExceptionType.OTHER, 0) == 4  # 1 initial + 3 retries
    
    print("Robust decorator test passed")

# 测试defend_null_pointer装饰器
def test_defend_null_pointer():
    # 清除现有记录
    robustness.global_exception_monitor.clear_records()
    
    # 创建一个接受参数的函数
    @robustness.defend_null_pointer
    def function_with_null_checks(a, b=None):
        return a + 1
    
    # 测试正常调用
    assert function_with_null_checks(5) == 6
    
    # 测试空指针参数
    with pytest.raises(ValueError):
        function_with_null_checks(None)
    
    # 检查异常统计
    stats = robustness.global_exception_monitor.get_exception_stats()
    assert stats.get(robustness.ExceptionType.NULL_POINTER, 0) == 1
    
    print("Defend null pointer test passed")

# 测试资源追踪器
def test_resource_tracker():
    # 创建一个资源追踪器
    tracker = robustness.ResourceTracker()
    
    # 创建一个模拟资源
    class MockResource:
        def __init__(self):
            self.released = False
        def release(self):
            self.released = True
    
    # 添加资源到追踪器
    resource = MockResource()
    tracker.add_resource(resource, lambda r: r.release())
    
    # 释放所有资源
    tracker.release_all()
    
    # 检查资源是否被释放
    assert resource.released
    
    print("Resource tracker test passed")

# 测试Image.open的robust装饰器
def test_image_open_robust():
    # 清除现有记录
    robustness.global_exception_monitor.clear_records()
    
    # 测试打开不存在的文件
    with pytest.raises(FileNotFoundError):
        Image.open("nonexistent_file.jpg")
    
    # 检查异常统计
    stats = robustness.global_exception_monitor.get_exception_stats()
    assert stats.get(robustness.ExceptionType.OTHER, 0) >= 1
    
    print("Image.open robust test passed")

# 测试Image.load的defend_null_pointer装饰器
def test_image_load_defend_null():
    # 清除现有记录
    robustness.global_exception_monitor.clear_records()
    
    # 创建一个图像
    im = Image.new("RGB", (100, 100))
    
    # 测试正常加载
    pixels = im.load()
    assert pixels is not None
    
    print("Image.load defend null test passed")

# 测试ImageFile.load的defend_null_pointer装饰器
def test_imagefile_load_defend_null():
    # 清除现有记录
    robustness.global_exception_monitor.clear_records()
    
    # 创建一个图像文件对象
    im = Image.new("RGB", (100, 100))
    buffer = io.BytesIO()
    im.save(buffer, format="JPEG")
    buffer.seek(0)
    
    # 测试正常加载
    im_file = Image.open(buffer)
    pixels = im_file.load()
    assert pixels is not None
    
    print("ImageFile.load defend null test passed")

if __name__ == "__main__":
    test_exception_monitor()
    test_robust_decorator()
    test_defend_null_pointer()
    test_resource_tracker()
    test_image_open_robust()
    test_image_load_defend_null()
    test_imagefile_load_defend_null()
    print("All robustness tests passed!")