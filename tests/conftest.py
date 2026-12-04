"""Test-suite-wide fixtures and environment setup.

Loads the project ``.env`` (when present) so integration-style tests that
guard on ``ADNI_DATA_DIR`` (and similar) run automatically on any machine
where the file is configured, without needing per-session manual exports.
"""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(_PROJECT_ROOT / ".env")
