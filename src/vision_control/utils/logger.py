"""Logging utilities with structured output and performance tracking."""
import logging
import sys
from typing import Optional, Dict, Any
from datetime import datetime
import time
from contextlib import contextmanager


class Logger:
    """Structured logger with performance tracking and configurable output levels."""

    LEVELS = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
    }

    def __init__(self, name: str, level: str = "INFO", log_file: Optional[str] = None):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(self.LEVELS.get(level, logging.INFO))
        self.logger.handlers.clear()

        formatter = logging.Formatter(
            "[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)

        if log_file:
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)

    def debug(self, msg: str, **kwargs: Any):
        """Log debug message with optional structured data."""
        if kwargs:
            extra_info = " | ".join(f"{k}={v}" for k, v in kwargs.items())
            self.logger.debug(f"{msg} | {extra_info}")
        else:
            self.logger.debug(msg)

    def info(self, msg: str, **kwargs: Any):
        """Log info message with optional structured data."""
        if kwargs:
            extra_info = " | ".join(f"{k}={v}" for k, v in kwargs.items())
            self.logger.info(f"{msg} | {extra_info}")
        else:
            self.logger.info(msg)

    def warning(self, msg: str, **kwargs: Any):
        """Log warning message."""
        if kwargs:
            extra_info = " | ".join(f"{k}={v}" for k, v in kwargs.items())
            self.logger.warning(f"{msg} | {extra_info}")
        else:
            self.logger.warning(msg)

    def error(self, msg: str, **kwargs: Any):
        """Log error message."""
        if kwargs:
            extra_info = " | ".join(f"{k}={v}" for k, v in kwargs.items())
            self.logger.error(f"{msg} | {extra_info}")
        else:
            self.logger.error(msg)

    def critical(self, msg: str, **kwargs: Any):
        """Log critical message."""
        if kwargs:
            extra_info = " | ".join(f"{k}={v}" for k, v in kwargs.items())
            self.logger.critical(f"{msg} | {extra_info}")
        else:
            self.logger.critical(msg)

    @contextmanager
    def timer(self, operation: str, log_level: str = "INFO"):
        """Context manager for timing operations."""
        start_time = time.time()
        level = self.LEVELS.get(log_level.upper(), logging.INFO)

        try:
            yield
        finally:
            duration = (time.time() - start_time) * 1000  # ms
            log_method = {
                logging.DEBUG: self.logger.debug,
                logging.INFO: self.logger.info,
                logging.WARNING: self.logger.warning,
                logging.ERROR: self.logger.error,
                logging.CRITICAL: self.logger.critical,
            }.get(level, self.logger.info)

            log_method(f"{operation} took {duration:.2f}ms")

    def performance(self, operation: str, duration: float, **metrics: float):
        """Log performance metrics with standardized format."""
        metric_str = " | ".join(f"{k}={v:.4f}" for k, v in metrics.items())
        self.logger.info(f"[PERF] {operation} | duration={duration:.4f}s | {metric_str}")


def get_logger(name: str, level: str = "INFO", log_file: Optional[str] = None) -> Logger:
    """Factory function to get a configured logger instance."""
    return Logger(name, level, log_file)
