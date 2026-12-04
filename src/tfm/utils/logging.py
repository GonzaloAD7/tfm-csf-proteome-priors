"""Logging helpers for scripts and notebooks."""

from __future__ import annotations

import logging as logging_module
import os
import re
import sys
from datetime import datetime
from pathlib import Path

from tfm.utils.io import ensure_dir, project_root

_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_CONFIGURED_LOGGERS: set[str] = set()

#: Environment variable that, when set, replaces ``reports/logs`` as the folder
#: of the timestamped log files (unset: today's behaviour).
LOG_DIR_ENV: str = "TFM_LOG_DIR"


def get_logger(name: str) -> logging_module.Logger:
    """Return a logger configured for stdout and file output.

    Args:
        name: Logger name, typically ``__name__``.

    Returns:
        A configured logger instance.
    """
    logger = logging_module.getLogger(name)

    if name in _CONFIGURED_LOGGERS:
        return logger

    logger.setLevel(logging_module.INFO)
    logger.propagate = False

    formatter = logging_module.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)
    log_path = _build_log_path(name)

    stream_handler = logging_module.StreamHandler(sys.stdout)
    stream_handler.setLevel(logging_module.INFO)
    stream_handler.setFormatter(formatter)

    file_handler = logging_module.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging_module.INFO)
    file_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)

    _CONFIGURED_LOGGERS.add(name)
    return logger


def _build_log_path(name: str) -> Path:
    """Build a timestamped log file path for a logger name.

    The folder is ``reports/logs`` under the project root, unless the
    environment variable named by :data:`LOG_DIR_ENV` is set: then it is that
    folder. The toy pipeline sets it so that its logs stay out of
    ``reports/``; worker processes inherit it.
    """
    override = os.environ.get(LOG_DIR_ENV, "").strip()
    default_dir = project_root() / "reports" / "logs"
    log_dir = ensure_dir(Path(override) if override else default_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._") or "root"
    return log_dir / f"{timestamp}_{safe_name}.log"
