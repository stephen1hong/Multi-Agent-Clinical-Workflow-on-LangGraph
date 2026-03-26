"""QueryEngine tool definition and SQL executor for the SQL agent."""

import json

from src.db.connection import get_connection

# Anthropic tool schema for the QueryEngine tool
QUERY_ENGINE_TOOL: dict = {
    "name": "QueryEngine",
    "description": (
        "Execute a read-only SQL query against the MIMIC-IV SQLite database. "
        "Only SELECT statements are allowed. Returns JSON with columns, rows, "
        "and row_count."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "sql": {
                "type": "string",
                "description": "A read-only SQL SELECT statement to execute.",
            }
        },
        "required": ["sql"],
    },
}

MAX_ROWS = 50


def execute_query(sql: str) -> str:
    """Execute a SQL query and return results as a JSON string.

    Only SELECT statements are permitted. Results are truncated to 50 rows.
    """
    # Safety: reject non-SELECT statements
    stripped = sql.strip().rstrip(";").strip()
    if not stripped.upper().startswith("SELECT"):
        return json.dumps({"error": "Only SELECT statements are allowed."})

    conn = get_connection()
    try:
        cursor = conn.execute(sql)
        columns = [desc[0] for desc in cursor.description]
        all_rows = cursor.fetchall()
        total = len(all_rows)

        # Convert sqlite3.Row objects to plain lists
        rows = [list(row) for row in all_rows[:MAX_ROWS]]

        result: dict = {
            "columns": columns,
            "rows": rows,
            "row_count": min(total, MAX_ROWS),
        }

        if total > MAX_ROWS:
            result["truncated"] = True
            result["total_rows"] = total

        return json.dumps(result, default=str)
    except Exception as e:
        return json.dumps({"error": str(e)})
    finally:
        conn.close()
