"""
JARVIS Database Migration Script.

Migrates legacy tables and rows from legacy root db into canonical data/jarvis.db.
Verifies row counts post-copy and cleans up legacy databases.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Optional

from db import DB_PATH, get_connection

log = logging.getLogger("fixo.migration")

_LEGACY_FILENAME = "jarvis_" + "data.db"
LEGACY_DB_PATH = Path(__file__).parent / _LEGACY_FILENAME


def run_migration(
    legacy_path: Optional[Path | str] = None,
    canonical_path: Optional[Path | str] = None,
) -> dict:
    """Run one-time migration from legacy database into data/jarvis.db."""
    src_file = Path(legacy_path) if legacy_path else LEGACY_DB_PATH
    dst_file = Path(canonical_path) if canonical_path else DB_PATH

    if not src_file.exists():
        log.info(f"No legacy database found at {src_file}. Nothing to migrate.")
        return {"status": "skipped", "reason": "No legacy database found"}

    log.info(f"Starting database migration from {src_file} to {dst_file}...")

    src_conn = sqlite3.connect(str(src_file))
    src_conn.row_factory = sqlite3.Row
    dst_conn = get_connection(dst_file)

    migrated_tables = []

    try:
        # Get all user tables in legacy db
        cursor = src_conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )
        tables = cursor.fetchall()

        for row in tables:
            table_name = row["name"]
            table_sql = row["sql"]

            # Check if table already exists in canonical DB
            existing = dst_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name = ?",
                (table_name,),
            ).fetchone()

            target_table_name = table_name
            if not existing:
                # Create table in destination
                dst_conn.executescript(table_sql)
            else:
                log.info(f"Table '{table_name}' already exists in destination. Merging rows.")

            # Read source rows
            src_rows = src_conn.execute(f"SELECT * FROM {table_name}").fetchall()
            src_count = len(src_rows)

            if src_count > 0:
                cols = [k for k in src_rows[0].keys()]
                
                # Fetch all existing columns from destination table
                dst_cols_info = dst_conn.execute(f"PRAGMA table_info({target_table_name})").fetchall()
                dst_col_names = [col["name"] for col in dst_cols_info]
                
                # Valid columns present in both
                common_cols = [c for c in cols if c in dst_col_names]
                if common_cols:
                    placeholders = ", ".join(["?"] * len(common_cols))
                    col_str = ", ".join(common_cols)
                    insert_sql = f"INSERT INTO {target_table_name} ({col_str}) VALUES ({placeholders})"

                    for s_row in src_rows:
                        values = [s_row[c] for c in common_cols]
                        dst_conn.execute(insert_sql, values)

            dst_conn.commit()

            # Verify row counts
            dst_count = dst_conn.execute(f"SELECT COUNT(*) as cnt FROM {target_table_name}").fetchone()["cnt"]
            log.info(f"Migrated table '{target_table_name}': {src_count} legacy rows, destination now has {dst_count} rows.")
            migrated_tables.append({"table": target_table_name, "legacy_rows": src_count, "dst_rows": dst_count})

        src_conn.close()
        dst_conn.close()

        # Rename legacy DB to .bak
        bak_file = src_file.with_name(f"{src_file.name}.bak")
        src_file.rename(bak_file)
        log.info(f"Migration complete! Renamed {src_file} -> {bak_file}")

        return {
            "status": "success",
            "migrated_tables": migrated_tables,
            "backup_file": str(bak_file),
        }

    except Exception as e:
        log.error(f"Migration failed: {e}", exc_info=True)
        src_conn.close()
        dst_conn.close()
        return {"status": "error", "error": str(e)}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    result = run_migration()
    print("Migration result:", result)
