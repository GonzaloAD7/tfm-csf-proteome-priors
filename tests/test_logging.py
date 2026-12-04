"""Tests for logger configuration utilities."""

from __future__ import annotations

import logging as logging_module

import tfm.utils.logging as logging_utils


def test_get_logger_creates_log_file_without_duplicate_handlers(
    tmp_path,
    monkeypatch,
) -> None:
    """Logger setup should be idempotent and create a file on disk."""
    monkeypatch.setattr(logging_utils, "project_root", lambda: tmp_path)

    logger_name = f"tests.logging.{tmp_path.name}"
    logger = logging_utils.get_logger(logger_name)
    initial_handler_count = len(logger.handlers)

    same_logger = logging_utils.get_logger(logger_name)

    assert same_logger is logger
    assert logger.propagate is False
    assert initial_handler_count == 2
    assert len(logger.handlers) == initial_handler_count

    logger.info("logging smoke test")

    for handler in logger.handlers:
        handler.flush()

    log_files = list((tmp_path / "reports" / "logs").glob("*.log"))

    assert len(log_files) == 1
    assert "logging smoke test" in log_files[0].read_text(encoding="utf-8")
    assert any(
        isinstance(handler, logging_module.FileHandler) for handler in logger.handlers
    )
