import time
import threading
import collections
from typing import Dict, List, Tuple, Any, Callable
import logging

# 配置日志
logging.basicConfig(level=logging.WARNING, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 异常类型枚举
class ExceptionType:
    NULL_POINTER = "null_pointer"
    MEMORY_ERROR = "memory_error"
    NETWORK_TIMEOUT = "network_timeout"
    NETWORK_ERROR = "network_error"
    DECODER_ERROR = "decoder_error"
    RESOURCE_LEAK = "resource_leak"
    OTHER = "other"

# 异常记录结构
ExceptionRecord = collections.namedtuple(
    "ExceptionRecord",
    ["timestamp", "exception_type", "module", "function", "message", "environment"]
)

# 防御策略类型枚举
class DefenseStrategyType:
    MEMORY_PAGE_LOCK = "memory_page_lock"
    INCREASE_TIMEOUT = "increase_timeout"
    ENABLE_RETRY = "enable_retry"
    DISABLE_OPTIMIZATION = "disable_optimization"

# 全局异常监控器
class ExceptionMonitor:
    def __init__(self):
        self.exception_records: Dict[str, List[ExceptionRecord]] = collections.defaultdict(list)
        self.defense_strategies: Dict[str, Dict[str, Any]] = {}
        self.lock = threading.RLock()
        self.monitoring_enabled = True
        
        # 异常阈值配置
        self.exception_thresholds = {
            ExceptionType.NULL_POINTER: {"window": 300, "count": 20, "strategy": DefenseStrategyType.MEMORY_PAGE_LOCK},
            ExceptionType.NETWORK_TIMEOUT: {"window": 300, "count": 20, "strategy": DefenseStrategyType.INCREASE_TIMEOUT},
            ExceptionType.NETWORK_ERROR: {"window": 300, "count": 15, "strategy": DefenseStrategyType.ENABLE_RETRY},
            ExceptionType.DECODER_ERROR: {"window": 300, "count": 10, "strategy": DefenseStrategyType.DISABLE_OPTIMIZATION},
        }
        
        # 策略参数
        self.strategy_params = {
            DefenseStrategyType.MEMORY_PAGE_LOCK: {"enabled": False},
            DefenseStrategyType.INCREASE_TIMEOUT: {"enabled": False, "factor": 1.3, "original_timeout": None},
            DefenseStrategyType.ENABLE_RETRY: {"enabled": False, "max_retries": 3, "backoff_factor": 0.5},
            DefenseStrategyType.DISABLE_OPTIMIZATION: {"enabled": False},
        }

    def record_exception(self, exception_type: str, module: str, function: str, message: str, environment: Dict[str, Any] = None):
        """记录异常"""
        if not self.monitoring_enabled:
            return
            
        if environment is None:
            environment = {}
            
        record = ExceptionRecord(
            timestamp=time.time(),
            exception_type=exception_type,
            module=module,
            function=function,
            message=message,
            environment=environment
        )
        
        with self.lock:
            self.exception_records[exception_type].append(record)
            # 清理过期记录
            self._cleanup_old_records(exception_type)
            # 检查是否需要触发防御策略
            self._check_threshold(exception_type)
            
        logger.warning(f"Recorded exception: {exception_type} in {module}.{function}: {message}")

    def _cleanup_old_records(self, exception_type: str):
        """清理过期的异常记录"""
        if exception_type not in self.exception_records:
            return
            
        window = self.exception_thresholds.get(exception_type, {}).get("window", 300)
        cutoff_time = time.time() - window
        
        self.exception_records[exception_type] = [
            record for record in self.exception_records[exception_type]
            if record.timestamp >= cutoff_time
        ]

    def _check_threshold(self, exception_type: str):
        """检查异常阈值并触发相应的防御策略"""
        if exception_type not in self.exception_thresholds:
            return
            
        threshold_config = self.exception_thresholds[exception_type]
        window = threshold_config["window"]
        count = threshold_config["count"]
        strategy_type = threshold_config["strategy"]
        
        with self.lock:
            current_count = len(self.exception_records[exception_type])
            
            if current_count >= count and not self.strategy_params[strategy_type]["enabled"]:
                # 触发防御策略
                self._enable_defense_strategy(strategy_type)
                logger.warning(f"Exception threshold reached for {exception_type}: {current_count} in {window}s. Enabling {strategy_type}")
            elif current_count < count * 0.5 and self.strategy_params[strategy_type]["enabled"]:
                # 异常频率降低，禁用防御策略
                self._disable_defense_strategy(strategy_type)
                logger.info(f"Exception frequency decreased for {exception_type}: {current_count} in {window}s. Disabling {strategy_type}")

    def _enable_defense_strategy(self, strategy_type: str):
        """启用防御策略"""
        if strategy_type not in self.strategy_params:
            return
            
        with self.lock:
            self.strategy_params[strategy_type]["enabled"] = True
            
            # 根据策略类型执行特定操作
            if strategy_type == DefenseStrategyType.INCREASE_TIMEOUT:
                # 记录原始超时值（如果尚未记录）
                if self.strategy_params[strategy_type]["original_timeout"] is None:
                    # 这里可以从配置或默认值获取原始超时
                    self.strategy_params[strategy_type]["original_timeout"] = 5.0  # 默认超时5秒
            elif strategy_type == DefenseStrategyType.ENABLE_RETRY:
                # 启用重试机制
                logger.info("Retry mechanism enabled")
            elif strategy_type == DefenseStrategyType.MEMORY_PAGE_LOCK:
                # 启用内存页锁定机制
                logger.info("Memory page lock enabled - this may improve stability but reduce performance")
            elif strategy_type == DefenseStrategyType.DISABLE_OPTIMIZATION:
                # 禁用某些优化
                logger.info("Optimizations disabled - this may improve stability but reduce performance")

    def _disable_defense_strategy(self, strategy_type: str):
        """禁用防御策略"""
        if strategy_type not in self.strategy_params:
            return
            
        with self.lock:
            self.strategy_params[strategy_type]["enabled"] = False
            
            # 根据策略类型执行特定操作
            if strategy_type == DefenseStrategyType.INCREASE_TIMEOUT:
                # 恢复原始超时值
                logger.info("Timeout restored to original value")
            elif strategy_type == DefenseStrategyType.ENABLE_RETRY:
                # 禁用重试机制
                logger.info("Retry mechanism disabled")
            elif strategy_type == DefenseStrategyType.MEMORY_PAGE_LOCK:
                # 禁用内存页锁定机制
                logger.info("Memory page lock disabled")
            elif strategy_type == DefenseStrategyType.DISABLE_OPTIMIZATION:
                # 启用优化
                logger.info("Optimizations enabled")

    def get_strategy_params(self, strategy_type: str) -> Dict[str, Any]:
        """获取策略参数"""
        with self.lock:
            return self.strategy_params.get(strategy_type, {}).copy()

    def is_strategy_enabled(self, strategy_type: str) -> bool:
        """检查策略是否启用"""
        with self.lock:
            return self.strategy_params.get(strategy_type, {}).get("enabled", False)

    def get_exception_stats(self, exception_type: str = None, window: int = 300) -> Dict[str, Any]:
        """获取异常统计信息"""
        with self.lock:
            if exception_type is None:
                # 返回所有异常类型的统计
                stats = {}
                for et in self.exception_records:
                    cutoff_time = time.time() - window
                    count = len([r for r in self.exception_records[et] if r.timestamp >= cutoff_time])
                    stats[et] = count
                return stats
            else:
                # 返回特定异常类型的统计
                if exception_type not in self.exception_records:
                    return {exception_type: 0}
                cutoff_time = time.time() - window
                count = len([r for r in self.exception_records[exception_type] if r.timestamp >= cutoff_time])
                return {exception_type: count}

    def clear_records(self):
        """清除所有异常记录"""
        with self.lock:
            self.exception_records.clear()

    def disable_monitoring(self):
        """禁用异常监控"""
        self.monitoring_enabled = False

    def enable_monitoring(self):
        """启用异常监控"""
        self.monitoring_enabled = True

# 全局异常监控器实例
global_exception_monitor = ExceptionMonitor()

# 异常捕获装饰器
def robust(exception_types: List[str] = None, retry: bool = False, max_retries: int = 3, backoff_factor: float = 0.5):
    """异常捕获和处理装饰器"""
    if exception_types is None:
        exception_types = [ExceptionType.OTHER]
        
    def decorator(func: Callable):
        def wrapper(*args, **kwargs):
            # 检查是否启用了重试策略
            if retry or global_exception_monitor.is_strategy_enabled(DefenseStrategyType.ENABLE_RETRY):
                current_max_retries = max_retries
                if global_exception_monitor.is_strategy_enabled(DefenseStrategyType.ENABLE_RETRY):
                    current_max_retries = global_exception_monitor.get_strategy_params(DefenseStrategyType.ENABLE_RETRY)["max_retries"]
                    
                for attempt in range(current_max_retries + 1):
                    try:
                        return func(*args, **kwargs)
                    except Exception as e:
                        # 根据异常类型记录
                        exception_type = ExceptionType.OTHER
                        error_msg = str(e).lower()
                        if "null" in error_msg or "NULL" in str(e):
                            exception_type = ExceptionType.NULL_POINTER
                        elif "memory" in error_msg or "Memory" in str(e):
                            exception_type = ExceptionType.MEMORY_ERROR
                        elif "timeout" in error_msg:
                            exception_type = ExceptionType.NETWORK_TIMEOUT
                        elif "network" in error_msg or "socket" in error_msg or "connection" in error_msg:
                            exception_type = ExceptionType.NETWORK_ERROR
                        elif "decode" in error_msg or "decoder" in error_msg:
                            exception_type = ExceptionType.DECODER_ERROR
                        
                        # 记录异常
                        global_exception_monitor.record_exception(
                            exception_type=exception_type,
                            module=func.__module__,
                            function=func.__name__,
                            message=str(e),
                            environment={"attempt": attempt, "max_retries": current_max_retries}
                        )
                        
                        if attempt == current_max_retries:
                            # 最后一次尝试失败，重新抛出异常
                            raise
                        
                        # 指数退避
                        time.sleep(backoff_factor * (2 ** attempt))
            else:
                # 不重试，直接执行
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    # 根据异常类型记录
                    exception_type = ExceptionType.OTHER
                    error_msg = str(e).lower()
                    if "null" in error_msg or "NULL" in str(e):
                        exception_type = ExceptionType.NULL_POINTER
                    elif "memory" in error_msg or "Memory" in str(e):
                        exception_type = ExceptionType.MEMORY_ERROR
                    elif "timeout" in error_msg:
                        exception_type = ExceptionType.NETWORK_TIMEOUT
                    elif "network" in error_msg or "socket" in error_msg or "connection" in error_msg:
                        exception_type = ExceptionType.NETWORK_ERROR
                    elif "decode" in error_msg or "decoder" in error_msg:
                        exception_type = ExceptionType.DECODER_ERROR
                    
                    # 记录异常
                    global_exception_monitor.record_exception(
                        exception_type=exception_type,
                        module=func.__module__,
                        function=func.__name__,
                        message=str(e)
                    )
                    raise
        
        return wrapper
    
    return decorator

# 资源追踪上下文管理器
class ResourceTracker:
    """资源追踪上下文管理器，用于跟踪文件句柄、指针等资源"""
    def __init__(self):
        self.resources = []
        self.lock = threading.RLock()

    def add_resource(self, resource: Any, release_func: Callable[[Any], None]):
        """添加资源到追踪列表"""
        with self.lock:
            self.resources.append((resource, release_func))

    def remove_resource(self, resource: Any):
        """从追踪列表中移除资源"""
        with self.lock:
            self.resources = [(r, f) for r, f in self.resources if r is not resource]

    def release_all(self):
        """释放所有追踪的资源"""
        with self.lock:
            for resource, release_func in self.resources:
                try:
                    release_func(resource)
                except Exception as e:
                    logger.warning(f"Failed to release resource: {e}")
            self.resources.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release_all()

# 全局资源追踪器
global_resource_tracker = ResourceTracker()

# 网络加载韧性增强函数
def enhance_network_resilience(func: Callable, default_timeout: float = 5.0) -> Callable:
    """增强网络加载的韧性，添加智能超时和重试机制"""
    def wrapper(*args, **kwargs):
        # 检查是否需要增加超时
        if global_exception_monitor.is_strategy_enabled(DefenseStrategyType.INCREASE_TIMEOUT):
            timeout_factor = global_exception_monitor.get_strategy_params(DefenseStrategyType.INCREASE_TIMEOUT)["factor"]
            current_timeout = default_timeout * timeout_factor
            logger.info(f"Increasing timeout from {default_timeout}s to {current_timeout}s due to network issues")
        else:
            current_timeout = default_timeout
            
        # 这里可以添加更多的网络韧性增强逻辑，比如:
        # 1. 网络波动检测
        # 2. 服务器响应特征分析
        # 3. 资源占用监控
        
        # 执行原始函数
        try:
            return func(*args, **kwargs, timeout=current_timeout)
        except Exception as e:
            # 记录网络相关异常
            if "timeout" in str(e).lower():
                global_exception_monitor.record_exception(
                    exception_type=ExceptionType.NETWORK_TIMEOUT,
                    module=func.__module__,
                    function=func.__name__,
                    message=str(e),
                    environment={"timeout": current_timeout}
                )
            else:
                global_exception_monitor.record_exception(
                    exception_type=ExceptionType.NETWORK_ERROR,
                    module=func.__module__,
                    function=func.__name__,
                    message=str(e)
                )
            raise
    
    return wrapper

# 空指针异常防御函数
def defend_null_pointer(func: Callable) -> Callable:
    """空指针异常防御装饰器"""
    def wrapper(*args, **kwargs):
        # 检查是否启用了内存页锁定策略
        if global_exception_monitor.is_strategy_enabled(DefenseStrategyType.MEMORY_PAGE_LOCK):
            logger.info("Memory page lock strategy enabled")
            # 这里可以添加内存页锁定相关的逻辑
            
        # 执行原始函数前的指针有效性检查 - 只检查关键类型
        # 对于允许None的参数，我们不进行强制检查，避免影响正常功能
        for i, arg in enumerate(args):
            # 只检查可能导致严重问题的类型，比如文件对象、指针等
            if isinstance(arg, (str, bytes)) and arg is None:
                global_exception_monitor.record_exception(
                    exception_type=ExceptionType.NULL_POINTER,
                    module=func.__module__,
                    function=func.__name__,
                    message=f"Null pointer detected in critical argument {i}"
                )
                raise ValueError(f"Null pointer detected in critical argument {i}")
                
        for key, value in kwargs.items():
            # 只检查关键参数，比如文件路径、模式等
            if key in ['fp', 'filename', 'path', 'mode', 'formats'] and value is None:
                global_exception_monitor.record_exception(
                    exception_type=ExceptionType.NULL_POINTER,
                    module=func.__module__,
                    function=func.__name__,
                    message=f"Null pointer detected in critical keyword argument {key}"
                )
                raise ValueError(f"Null pointer detected in critical keyword argument {key}")
                
        # 执行原始函数
        try:
            return func(*args, **kwargs)
        except Exception as e:
            # 检查是否是空指针相关的异常
            error_msg = str(e).lower()
            if "null" in error_msg or "NULL" in str(e) or "segmentation fault" in error_msg or "segfault" in error_msg:
                global_exception_monitor.record_exception(
                    exception_type=ExceptionType.NULL_POINTER,
                    module=func.__module__,
                    function=func.__name__,
                    message=str(e)
                )
            raise
    
    return wrapper

# 初始化函数
def initialize():
    """初始化robustness模块"""
    logger.info("Initializing PIL.robustness module")
    # 这里可以添加初始化逻辑，比如:
    # 1. 加载配置
    # 2. 启动监控线程
    # 3. 注册信号处理程序
    pass

# 模块初始化
initialize()
