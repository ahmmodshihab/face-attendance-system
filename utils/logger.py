"""
utils/logger.py - Centralized logging using Loguru
Provides a pre-configured logger instance for the entire project.
"""

import sys
from loguru import logger
from config import LOG_FILE, LOG_LEVEL, LOG_ROTATION, LOG_RETENTION


def setup_logger() -> None:
    """Configure Loguru logger with console + file output."""

    # Remove default Loguru handler
    logger.remove()

    # Console handler — colored, human-readable
    logger.add(
        sys.stderr,
        level=LOG_LEVEL,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> - <level>{message}</level>",
        colorize=True,
    )

    # File handler — rotated, with full timestamps
    logger.add(
        str(LOG_FILE),
        level=LOG_LEVEL,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        rotation=LOG_ROTATION,
        retention=LOG_RETENTION,
        encoding="utf-8",
    )

    logger.info("Logger initialized successfully.")


# Initialize on import
setup_logger()

# Export the configured logger
__all__ = ["logger"]
