"""Fetch discharge notes from the database."""

from src.db.connection import get_connection


def fetch_note(
    subject_id: int,
    hadm_id: int | None = None,
    note_id: str | None = None,
) -> str | None:
    """Retrieve a discharge note with lookup priority:
    note_id -> subject_id + hadm_id -> subject_id only.

    Returns the note text, or None if no matching note is found.
    """
    conn = get_connection()
    try:
        # Check if discharge table exists
        exists = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='discharge'"
        ).fetchone()
        if not exists:
            return None

        # Priority 1: exact note_id
        if note_id is not None:
            row = conn.execute(
                "SELECT text FROM discharge WHERE note_id = ?",
                (note_id,),
            ).fetchone()
            if row:
                return row["text"]

        # Priority 2: subject_id + hadm_id
        if hadm_id is not None:
            row = conn.execute(
                "SELECT text FROM discharge "
                "WHERE subject_id = ? AND hadm_id = ? "
                "ORDER BY note_seq DESC LIMIT 1",
                (subject_id, hadm_id),
            ).fetchone()
            if row:
                return row["text"]

        # Priority 3: subject_id only (most recent)
        row = conn.execute(
            "SELECT text FROM discharge "
            "WHERE subject_id = ? "
            "ORDER BY charttime DESC LIMIT 1",
            (subject_id,),
        ).fetchone()
        if row:
            return row["text"]

        return None
    finally:
        conn.close()
