# The Python Imaging Library
# $Id$
#
# Robustness module for Pillow
#
# Copyright (c) 2023 by Pillow contributors
#
# See the README file for information on usage and redistribution.

import time
import logging
import threading
from collections import deque
from typing import Dict, List, Tuple, Any, Callable, Optional

logger = logging.getLogger(__name__)


class ExceptionStats:
    """Exception statistics tracker"""
    def __init__(self):
        self.count = 0
        self.first_occurrence = time.time()
        self.last_occurrence = time.time()
        self.environments = set()  # Set of environment signatures
        self.stack_traces = set()  # Set of stack trace hashes


class RobustnessManager:
    """Main robustness manager"""
    def __init__(self):
        self.exception_stats: Dict[str, ExceptionStats] = {}
        self.lock = threading.RLock()
        self.window_size = 20  # Sliding window size for network metrics
        self.network_metrics = deque(maxlen=self.window_size)
        self.defense_strategies: Dict[str, Dict[str, Any]] = {
            "null_pointer": {
                "enabled": False,
                "threshold": 20,
                "time_window": 300,  # 5 minutes
                "action": self._enable_memory_page_lock
            },
            "network_timeout": {
                "enabled": False,
                "threshold": 20,
                "time_window": 300,  # 5 minutes
                "action": self._increase_network_timeout
            }
        }
        # Default configuration
        self.config = {
            "network": {
                "base_timeout": 30.0,
                "current_timeout": 30.0,
                "max_timeout": 60.0,
                "timeout_increase_factor": 1.3,
                "timeout_decrease_factor": 0.9
            },
            "memory": {
                "page_lock_enabled": False
            }
        }

    def track_exception(self, exception_type: str, environment: str = "", stack_trace: str = ""):
        """Track an exception occurrence"""
        with self.lock:
            if exception_type not in self.exception_stats:
                self.exception_stats[exception_type] = ExceptionStats()
            stats = self.exception_stats[exception_type]
            stats.count += 1
            stats.last_occurrence = time.time()
            stats.environments.add(environment)
            if stack_trace:
                stats.stack_traces.add(hash(stack_trace))

            # Check if we need to activate defense strategy
            self._check_defense_strategy(exception_type, stats)

    def _check_defense_strategy(self, exception_type: str, stats: ExceptionStats):
        """Check if defense strategy should be activated"""
        if exception_type not in self.defense_strategies:
            return

        strategy = self.defense_strategies[exception_type]
        if not strategy["enabled"]:
            # Check if threshold is reached within time window
            time_since_first = time.time() - stats.first_occurrence
            if time_since_first <= strategy["time_window"] and stats.count >= strategy["threshold"]:
                logger.warning(f"Activating defense strategy for {exception_type}: count={stats.count} in {time_since_first:.0f}s")
                strategy["enabled"] = True
                strategy["action"]()

    def _enable_memory_page_lock(self):
        """Enable memory page lock strategy"""
        self.config["memory"]["page_lock_enabled"] = True
        logger.info("Memory page lock enabled")

    def _increase_network_timeout(self):
        """Increase network timeout strategy"""
        new_timeout = min(
            self.config["network"]["current_timeout"] * self.config["network"]["timeout_increase_factor"],
            self.config["network"]["max_timeout"]
        )
        self.config["network"]["current_timeout"] = new_timeout
        logger.info(f"Network timeout increased to {new_timeout:.1f}s")

    def record_network_metric(self, success: bool, duration: float, bytes_transferred: int = 0):
        """Record network transfer metric"""
        with self.lock:
            self.network_metrics.append({
                "timestamp": time.time(),
                "success": success,
                "duration": duration,
                "bytes_transferred": bytes_transferred
            })

    def get_adaptive_timeout(self) -> float:
        """Calculate adaptive network timeout based on recent metrics"""
        with self.lock:
            if not self.network_metrics:
                return self.config["network"]["current_timeout"]

            # Calculate success rate and average duration
            successful = [m for m in self.network_metrics if m["success"]]
            if not successful:
                # All recent requests failed, use max timeout
                return self.config["network"]["max_timeout"]

            success_rate = len(successful) / len(self.network_metrics)
            avg_duration = sum(m["duration"] for m in successful) / len(successful)

            # Adjust timeout based on success rate
            if success_rate > 0.9:
                # High success rate, decrease timeout slightly
                new_timeout = max(
                    self.config["network"]["base_timeout"],
                    avg_duration * 2  # 2x average for safety
                )
            elif success_rate > 0.7:
                # Moderate success rate, use 3x average
                new_timeout = avg_duration * 3
            else:
                # Low success rate, use max timeout
                new_timeout = self.config["network"]["max_timeout"]

            # Clamp timeout within bounds
            new_timeout = max(self.config["network"]["base_timeout"], new_timeout)
            new_timeout = min(self.config["network"]["max_timeout"], new_timeout)

            # Gradually adjust current timeout
            self.config["network"]["current_timeout"] = (
                self.config["network"]["current_timeout"] * 0.7 + new_timeout * 0.3
            )

            return self.config["network"]["current_timeout"]

    def reset_strategy(self, exception_type: str):
        """Reset a defense strategy"""
        with self.lock:
            if exception_type in self.defense_strategies:
                self.defense_strategies[exception_type]["enabled"] = False
                logger.info(f"Defense strategy for {exception_type} reset")
            if exception_type in self.exception_stats:
                del self.exception_stats[exception_type]

    def reset_all(self):
        """Reset all robustness settings"""
        with self.lock:
            self.exception_stats.clear()
            self.network_metrics.clear()
            for strategy in self.defense_strategies.values():
                strategy["enabled"] = False
            # Reset configuration to defaults
            self.config = {
                "network": {
                    "base_timeout": 30.0,
                    "current_timeout": 30.0,
                    "max_timeout": 60.0,
                    "timeout_increase_factor": 1.3,
                    "timeout_decrease_factor": 0.9
                },
                "memory": {
                    "page_lock_enabled": False
                }
            }
            logger.info("All robustness settings reset")


# Global robustness manager instance
robustness_manager = RobustnessManager()


def track_exception(exception_type: str, environment: str = "", stack_trace: str = ""):
    """Track an exception occurrence (global function)"""
    robustness_manager.track_exception(exception_type, environment, stack_trace)


def record_network_metric(success: bool, duration: float, bytes_transferred: int = 0):
    """Record network transfer metric (global function)"""
    robustness_manager.record_network_metric(success, duration, bytes_transferred)


def get_adaptive_timeout() -> float:
    """Get adaptive network timeout (global function)"""
    return robustness_manager.get_adaptive_timeout()


def reset_strategy(exception_type: str):
    """Reset a defense strategy (global function)"""
    robustness_manager.reset_strategy(exception_type)


def reset_all():
    """Reset all robustness settings (global function)"""
    robustness_manager.reset_all()


def with_robustness(exception_types: List[str] = None, retry_count: int = 3,
                    retry_delay: float = 1.0, exponential_backoff: bool = True):
    """Decorator to add robustness to functions"""
    if exception_types is None:
        exception_types = ["general"]

    def decorator(func: Callable):
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(retry_count + 1):
                try:
                    result = func(*args, **kwargs)
                    # Record successful execution
                    if "network" in exception_types:
                        # Assume this is a network operation
                        record_network_metric(True, 0.0)
                    return result
                except Exception as e:
                    last_exception = e
                    # Track the exception
                    for et in exception_types:
                        track_exception(et, stack_trace=str(e))
                    # Retry if not last attempt
                    if attempt < retry_count:
                        delay = retry_delay * (2 ** attempt) if exponential_backoff else retry_delay
                        time.sleep(delay)
                    else:
                        # Last attempt failed
                        if "network" in exception_types:
                            record_network_metric(False, 0.0)
                        raise
            return None  # This line is unreachable
        return wrapper
    return decorator
