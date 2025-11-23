import os
import sys
import time
import threading
import psutil
from collections import deque, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Deque, Callable, Any, Optional
import logging

# 配置日志
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


@dataclass
class ExceptionRecord:
    """异常记录数据类"""
    timestamp: float
    exception_type: str
    module: str
    function: str
    line_number: int
    message: str
    environment: Dict[str, Any]


@dataclass
class DefenseStrategy:
    """防御策略数据类"""
    name: str
    enabled: bool
    activation_threshold: int
    activation_window: int  # 分钟
    action: Callable[[], None]
    deactivation_action: Optional[Callable[[], None]] = None


class ExceptionMonitor:
    """异常监控与自愈闭环体系"""
    
    def __init__(self):
        self.exception_history: Deque[ExceptionRecord] = deque(maxlen=1000)
        self.exception_counts: Dict[str, int] = defaultdict(int)
        self.recent_exceptions: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=100))
        self.defense_strategies: Dict[str, DefenseStrategy] = {}
        self.monitoring_enabled = True
        self.lock = threading.RLock()
        
        # 默认防御策略
        self._register_default_strategies()
        
        # 启动监控线程
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
    
    def _register_default_strategies(self):
        """注册默认防御策略"""
        
        # 空指针异常防御策略
        def null_pointer_defense():
            """启用内存页锁定机制"""
            logger.warning("启用空指针异常防御策略: 内存页锁定机制")
            # 这里可以添加调用C扩展的内存页锁定功能
            
        def null_pointer_deactivate():
            """禁用内存页锁定机制"""
            logger.warning("禁用空指针异常防御策略: 内存页锁定机制")
            # 这里可以添加调用C扩展的内存页解锁功能
        
        # 网络超时异常防御策略
        def network_timeout_defense():
            """临时提升网络超时阈值30%"""
            logger.warning("启用网络超时异常防御策略: 临时提升超时阈值30%")
            # 这里可以添加修改全局超时设置的逻辑
            
        def network_timeout_deactivate():
            """恢复默认网络超时阈值"""
            logger.warning("禁用网络超时异常防御策略: 恢复默认超时阈值")
            # 这里可以添加恢复全局超时设置的逻辑
        
        # 注册策略
        self.register_strategy(
            "null_pointer",
            DefenseStrategy(
                name="null_pointer",
                enabled=True,
                activation_threshold=20,
                activation_window=5,
                action=null_pointer_defense,
                deactivation_action=null_pointer_deactivate
            )
        )
        
        self.register_strategy(
            "network_timeout",
            DefenseStrategy(
                name="network_timeout",
                enabled=True,
                activation_threshold=20,
                activation_window=5,
                action=network_timeout_defense,
                deactivation_action=network_timeout_deactivate
            )
        )
    
    def register_strategy(self, name: str, strategy: DefenseStrategy):
        """注册防御策略"""
        with self.lock:
            self.defense_strategies[name] = strategy
    
    def unregister_strategy(self, name: str):
        """注销防御策略"""
        with self.lock:
            self.defense_strategies.pop(name, None)
    
    def record_exception(self, exception: Exception, module: str, function: str, line_number: int):
        """记录异常信息"""
        if not self.monitoring_enabled:
            return
        
        timestamp = time.time()
        exception_type = type(exception).__name__
        message = str(exception)
        
        # 收集环境信息
        environment = {
            "pid": os.getpid(),
            "thread_id": threading.get_ident(),
            "memory_usage": psutil.Process(os.getpid()).memory_info().rss,
            "cpu_usage": psutil.cpu_percent(),
            "python_version": sys.version,
            "platform": sys.platform
        }
        
        # 创建异常记录
        record = ExceptionRecord(
            timestamp=timestamp,
            exception_type=exception_type,
            module=module,
            function=function,
            line_number=line_number,
            message=message,
            environment=environment
        )
        
        with self.lock:
            # 添加到历史记录
            self.exception_history.append(record)
            
            # 更新异常计数
            key = f"{exception_type}:{module}"
            self.exception_counts[key] += 1
            self.recent_exceptions[key].append(timestamp)
            
            # 检查是否需要激活防御策略
            self._check_strategy_activation(key, exception_type)
    
    def _check_strategy_activation(self, key: str, exception_type: str):
        """检查是否需要激活防御策略"""
        # 根据异常类型选择对应的防御策略
        strategy_name = None
        if exception_type == "NullPointerException":
            strategy_name = "null_pointer"
        elif exception_type == "NetworkTimeoutError":
            strategy_name = "network_timeout"
        
        if not strategy_name or strategy_name not in self.defense_strategies:
            return
        
        strategy = self.defense_strategies[strategy_name]
        if not strategy.enabled:
            return
        
        # 检查最近窗口内的异常次数
        window_start = time.time() - strategy.activation_window * 60
        recent_count = sum(1 for t in self.recent_exceptions[key] if t >= window_start)
        
        if recent_count >= strategy.activation_threshold:
            # 激活防御策略
            try:
                strategy.action()
            except Exception as e:
                logger.error(f"激活防御策略 {strategy_name} 失败: {e}")
    
    def _monitor_loop(self):
        """监控循环，定期检查异常状态"""
        while True:
            time.sleep(60)  # 每分钟检查一次
            
            with self.lock:
                # 清理过期的异常记录
                current_time = time.time()
                while self.exception_history and current_time - self.exception_history[0].timestamp > 3600:
                    self.exception_history.popleft()
                
                # 检查是否需要停用防御策略
                for strategy_name, strategy in self.defense_strategies.items():
                    if strategy.enabled and strategy.deactivation_action:
                        # 检查最近窗口内是否没有异常
                        window_start = current_time - strategy.activation_window * 60
                        
                        # 找到与该策略相关的所有异常类型
                        relevant_keys = []
                        if strategy_name == "null_pointer":
                            relevant_keys = [k for k in self.recent_exceptions if k.startswith("NullPointerException:")]
                        elif strategy_name == "network_timeout":
                            relevant_keys = [k for k in self.recent_exceptions if k.startswith("NetworkTimeoutError:")]
                        
                        # 检查是否所有相关异常类型在最近窗口内都没有发生
                        all_quiet = True
                        for key in relevant_keys:
                            recent_count = sum(1 for t in self.recent_exceptions[key] if t >= window_start)
                            if recent_count > 0:
                                all_quiet = False
                                break
                        
                        if all_quiet:
                            # 停用防御策略
                            try:
                                strategy.deactivation_action()
                            except Exception as e:
                                logger.error(f"停用防御策略 {strategy_name} 失败: {e}")
    
    def get_exception_summary(self) -> Dict[str, Any]:
        """获取异常摘要"""
        with self.lock:
            summary = {
                "total_exceptions": len(self.exception_history),
                "exception_counts": dict(self.exception_counts),
                "active_strategies": [name for name, strategy in self.defense_strategies.items() if strategy.enabled]
            }
            return summary
    
    def enable_monitoring(self):
        """启用监控"""
        with self.lock:
            self.monitoring_enabled = True
    
    def disable_monitoring(self):
        """禁用监控"""
        with self.lock:
            self.monitoring_enabled = False
    
    def reset(self):
        """重置监控状态"""
        with self.lock:
            self.exception_history.clear()
            self.exception_counts.clear()
            self.recent_exceptions.clear()
            
            # 停用所有防御策略
            for strategy in self.defense_strategies.values():
                if strategy.enabled and strategy.deactivation_action:
                    try:
                        strategy.deactivation_action()
                    except Exception as e:
                        logger.error(f"重置时停用防御策略 {strategy.name} 失败: {e}")


# 创建全局异常监控实例
global_monitor = ExceptionMonitor()


def record_exception(exception: Exception, module: str, function: str, line_number: int):
    """记录异常的便捷函数"""
    global_monitor.record_exception(exception, module, function, line_number)


def get_exception_summary() -> Dict[str, Any]:
    """获取异常摘要的便捷函数"""
    return global_monitor.get_exception_summary()


def enable_monitoring():
    """启用监控的便捷函数"""
    global_monitor.enable_monitoring()


def disable_monitoring():
    """禁用监控的便捷函数"""
    global_monitor.disable_monitoring()


def reset_monitor():
    """重置监控的便捷函数"""
    global_monitor.reset()


# 上下文管理器用于资源追踪
class ResourceTracker:
    """资源追踪上下文管理器"""
    
    def __init__(self):
        self.resources = []
    
    def track(self, resource: Any, cleanup_func: Callable[[Any], None]):
        """追踪资源"""
        self.resources.append((resource, cleanup_func))
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """清理所有追踪的资源"""
        for resource, cleanup_func in reversed(self.resources):
            try:
                cleanup_func(resource)
            except Exception as e:
                logger.error(f"清理资源时发生错误: {e}")
        self.resources.clear()


# 网络图像加载韧性增强
def robust_image_open(fp, mode="r", formats=None, timeout=None, retries=3, backoff_factor=0.5):
    """增强版的Image.open，支持超时、重试和智能熔断"""
    from PIL import Image
    
    # 使用默认超时设置，如果没有提供的话
    if timeout is None:
        timeout = 10.0  # 默认10秒
    
    # 记录开始时间
    start_time = time.time()
    
    for attempt in range(retries + 1):
        try:
            # 设置超时
            if hasattr(fp, "read"):
                # 如果是文件对象，检查是否支持超时设置
                if hasattr(fp, "timeout"):
                    original_timeout = fp.timeout
                    fp.timeout = timeout
            
            # 尝试打开图像
            im = Image.open(fp, mode, formats)
            
            # 恢复原始超时设置
            if hasattr(fp, "read") and hasattr(fp, "timeout"):
                fp.timeout = original_timeout
            
            return im
            
        except Exception as e:
            # 计算已用时间
            elapsed_time = time.time() - start_time
            
            # 如果是最后一次尝试，或者已用时间超过总超时时间，抛出异常
            if attempt == retries or elapsed_time >= timeout:
                # 记录异常
                record_exception(e, "PIL.robustness", "robust_image_open", sys._getframe().f_lineno)
                raise
            
            # 计算退避时间
            backoff_time = backoff_factor * (2 ** attempt)
            
            # 等待退避时间
            time.sleep(backoff_time)
    
    # 理论上不会到达这里
    raise TimeoutError(f"打开图像超时，总超时时间: {timeout}秒")


# 自适应超时计算器
class AdaptiveTimeoutCalculator:
    """基于滑动窗口的自适应超时计算器"""
    
    def __init__(self, window_size=20, base_timeout=10.0, max_timeout=60.0, min_timeout=5.0):
        self.window_size = window_size
        self.base_timeout = base_timeout
        self.max_timeout = max_timeout
        self.min_timeout = min_timeout
        self.response_times: Deque[float] = deque(maxlen=window_size)
        self.network_conditions: Deque[float] = deque(maxlen=window_size)
        self.server_responses: Deque[float] = deque(maxlen=window_size)
    
    def add_observation(self, response_time: float, network_condition: float = 1.0, server_response: float = 1.0):
        """添加观察数据
        
        :param response_time: 实际响应时间（秒）
        :param network_condition: 网络条件（0.0-2.0，1.0为正常）
        :param server_response: 服务器响应特征（0.0-2.0，1.0为正常）
        """
        self.response_times.append(response_time)
        self.network_conditions.append(network_condition)
        self.server_responses.append(server_response)
    
    def calculate_timeout(self) -> float:
        """计算自适应超时时间"""
        if not self.response_times:
            return self.base_timeout
        
        # 计算平均响应时间
        avg_response_time = sum(self.response_times) / len(self.response_times)
        
        # 计算网络波动系数
        if len(self.network_conditions) > 1:
            network_variance = max(self.network_conditions) - min(self.network_conditions)
            network_factor = 1.0 + network_variance * 0.5
        else:
            network_factor = 1.0
        
        # 计算服务器响应特征值
        avg_server_response = sum(self.server_responses) / len(self.server_responses)
        
        # 三维阈值模型计算超时时间
        timeout = avg_response_time * network_factor * avg_server_response
        
        # 确保超时时间在合理范围内
        timeout = max(self.min_timeout, min(self.max_timeout, timeout))
        
        return timeout


# 全局自适应超时计算器
global_timeout_calculator = AdaptiveTimeoutCalculator()


def get_adaptive_timeout() -> float:
    """获取全局自适应超时时间"""
    return global_timeout_calculator.calculate_timeout()


def update_timeout_observation(response_time: float, network_condition: float = 1.0, server_response: float = 1.0):
    """更新超时观察数据"""
    global_timeout_calculator.add_observation(response_time, network_condition, server_response)