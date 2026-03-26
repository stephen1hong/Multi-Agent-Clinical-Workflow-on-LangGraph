"""DDL introspection helpers for the MIMIC-IV SQLite database."""

from src.db.connection import get_connection


def get_ddl() -> str:
    """Return all CREATE TABLE and CREATE INDEX statements from the database."""
    conn = get_connection()
    try:
        cursor = conn.execute(
            "SELECT sql FROM sqlite_master "
            "WHERE sql IS NOT NULL AND type IN ('table', 'index') "
            "ORDER BY type DESC, name"
        )
        statements = [row[0] for row in cursor.fetchall()]
        return "\n\n".join(statements)
    finally:
        conn.close()


def get_table_row_counts() -> dict[str, int]:
    """Return {table_name: row_count} for every user table."""
    conn = get_connection()
    try:
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
        ).fetchall()
        return {
            row[0]: conn.execute(f"SELECT COUNT(*) FROM [{row[0]}]").fetchone()[0]
            for row in tables
        }
    finally:
        conn.close()
