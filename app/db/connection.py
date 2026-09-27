"""
Canonical SQLite Database Connection Factory for FixO Native.

Configures thread-safe WAL journal mode, busy timeout, and foreign keys.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Optional

log = logging.getLogger("fixo.db")

DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "jarvis.db"


def get_connection(db_path: Optional[Path | str] = None) -> sqlite3.Connection:
    """Get a thread-safe SQLite connection configured for concurrent WAL access."""
    target = Path(db_path) if db_path else DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(target), timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn
