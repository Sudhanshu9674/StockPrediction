"""
Logging configuration for the stock analysis pipeline.
Call setup_logging() once at application startup (in main.py).
"""
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from config import LOG_CFG, LOG_FILE

# 5 MB per file, keep 3 backups
_MAX_BYTES = 5 * 1024 * 1024
_BACKUP_COUNT = 3


def setup_logging() -> None:
    """Configure root logger with console + rotating file handlers."""
    level_str = LOG_CFG.get("level", "INFO")
    level = getattr(logging, level_str.upper(), logging.INFO)
    fmt = LOG_CFG.get("format", "%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=level,
        format=fmt,
        handlers=[
            logging.StreamHandler(),
            RotatingFileHandler(
                LOG_FILE,
                maxBytes=_MAX_BYTES,
                backupCount=_BACKUP_COUNT,
                encoding="utf-8",
            ),
        ],
        force=True,
    )


def get_logger(name: str) -> logging.Logger:
    """Return a named logger. Call setup_logging() first."""
    return logging.getLogger(name)
