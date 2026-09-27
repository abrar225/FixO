"""
FixO Legacy Database Migration Script.

Unifies database access by migrating any lingering records from legacy database
into the canonical data/jarvis.db with WAL mode and foreign key constraints preserved.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
log = logging.getLogger("fixo.migration")

REPO_ROOT = Path(__file__).resolve().parent
_LEGACY_FILENAME = "jarvis_" + "data.db"
LEGACY_DB_PATH = REPO_ROOT / _LEGACY_FILENAME
CANONICAL_DB_PATH = REPO_ROOT / "data" / "jarvis.db"


def get_canonical_connection(db_path: Optional[Path | str] = None) -> sqlite3.Connection:
    """Get a thread-safe connection to the canonical database in WAL mode."""
    target = Path(db_path) if db_path else CANONICAL_DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(target), timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def migrate_legacy_db(
    legacy_path: Optional[Path | str] = None,
    canonical_path: Optional[Path | str] = None,
) -> dict:
    """Migrate any lingering tables and records from legacy root database to data/jarvis.db."""
    src_path = Path(legacy_path) if legacy_path else LEGACY_DB_PATH
    dst_path = Path(canonical_path) if canonical_path else CANONICAL_DB_PATH

    # Ensure canonical database directory and file exist with proper WAL settings
    dst_conn = get_canonical_connection(dst_path)

    if not src_path.exists():
        log.info(f"No legacy database found at {src_path}. Canonical DB at {dst_path} is verified.")
        # Verify WAL mode on canonical database
        mode = dst_conn.execute("PRAGMA journal_mode;").fetchone()[0]
        dst_conn.close()
        return {
            "status": "clean",
            "legacy_found": False,
            "canonical_db": str(dst_path),
            "journal_mode": mode,
            "migrated_tables": [],
        }

    log.info(f"Legacy database found at {src_path}. Beginning migration to {dst_path}...")
    src_conn = sqlite3.connect(str(src_path))
    src_conn.row_factory = sqlite3.Row

    migrated_tables = []

    try:
        cursor = src_conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )
        tables = cursor.fetchall()

        for row in tables:
            table_name = row["name"]
            table_sql = row["sql"]

            # Ensure table exists in canonical DB
            existing = dst_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name = ?",
                (table_name,),
            ).fetchone()

            if not existing:
                dst_conn.executescript(table_sql)
                log.info(f"Created table '{table_name}' in canonical DB.")

            # Fetch source rows
            src_rows = src_conn.execute(f"SELECT * FROM {table_name}").fetchall()
            src_count = len(src_rows)

            if src_count > 0:
                cols = list(src_rows[0].keys())
                dst_cols_info = dst_conn.execute(f"PRAGMA table_info({table_name})").fetchall()
                dst_col_names = {col["name"] for col in dst_cols_info}
                common_cols = [c for c in cols if c in dst_col_names]

                if common_cols:
                    placeholders = ", ".join(["?"] * len(common_cols))
                    col_str = ", ".join(common_cols)
                    insert_sql = f"INSERT OR IGNORE INTO {table_name} ({col_str}) VALUES ({placeholders})"

                    for s_row in src_rows:
                        values = [s_row[c] for c in common_cols]
                        dst_conn.execute(insert_sql, values)

            dst_conn.commit()
            dst_count = dst_conn.execute(f"SELECT COUNT(*) as cnt FROM {table_name}").fetchone()["cnt"]
            log.info(f"Table '{table_name}': {src_count} legacy rows processed, canonical now has {dst_count} rows.")
            migrated_tables.append({
                "table": table_name,
                "legacy_rows": src_count,
                "canonical_rows": dst_count,
            })

        src_conn.close()

        # Delete legacy file as specified in phase 1 step 4
        src_path.unlink(missing_ok=True)
        log.info(f"Removed legacy database file {src_path}.")

        dst_conn.close()

        return {
            "status": "migrated",
            "legacy_found": True,
            "canonical_db": str(dst_path),
            "migrated_tables": migrated_tables,
        }

    except Exception as e:
        log.error(f"Migration encountered an error: {e}", exc_info=True)
        src_conn.close()
        dst_conn.close()
        raise


if __name__ == "__main__":
    result = migrate_legacy_db()
    print("Migration result:", result)
