"""Reusable SQLite connection helper."""

import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DB_PATH = PROJECT_ROOT / "data" / "mimic_iv.db"


def get_connection() -> sqlite3.Connection:
    """Return a sqlite3 connection to the MIMIC-IV database."""
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found at {DB_PATH}. "
            "Run scripts/load_mimic_to_sqlite.py first."
        )
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn
