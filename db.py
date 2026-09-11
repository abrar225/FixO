"""
JARVIS Unified Database Helper.

Provides a shared SQLite connection manager for data/jarvis.db with WAL mode,
foreign key support, busy timeouts, and row factory defaults.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Optional

log = logging.getLogger("fixo.db")

DATA_DIR = Path(__file__).parent / "data"
DB_PATH = DATA_DIR / "jarvis.db"


def get_connection(db_path: Optional[Path | str] = None) -> sqlite3.Connection:
    """Get a thread-safe SQLite connection to the canonical database.
    
    Ensures WAL mode and busy timeout are configured on every connection.
    """
    target = Path(db_path) if db_path else DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row

    # Enforce SQLite best practices for concurrent local access
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA foreign_keys=ON")

    return conn
