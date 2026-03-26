"""Load MIMIC-IV demo CSVs into a local SQLite database."""

import sqlite3
from pathlib import Path

import pandas as pd

# Paths
CSV_DIR = Path(r"C:\Users\steph\datasets\mimic-iv-demo")
NOTE_CSV_DIR = Path(r"C:\Users\steph\datasets\mimic-iv-note")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "mimic_iv.db"

# Tables to load: (csv filename, date columns to parse)
TABLES = {
    "patients": {
        "file": "patients.csv",
        "date_cols": ["dod"],
    },
    "admissions": {
        "file": "admissions.csv",
        "date_cols": ["admittime", "dischtime", "deathtime", "edregtime", "edouttime"],
    },
    "diagnoses_icd": {
        "file": "diagnoses_icd.csv",
        "date_cols": [],
    },
    "d_icd_diagnoses": {
        "file": "d_icd_diagnoses.csv",
        "date_cols": [],
    },
    "prescriptions": {
        "file": "prescriptions.csv",
        "date_cols": ["starttime", "stoptime"],
    },
}

# Discharge notes table (from MIMIC-IV-Note or synthetic generator)
DISCHARGE_TABLE = {
    "file": "discharge.csv",
    "date_cols": ["charttime", "storetime"],
}

# Indexes to create on foreign keys
INDEXES = [
    ("idx_admissions_subject_id", "admissions", "subject_id"),
    ("idx_admissions_hadm_id", "admissions", "hadm_id"),
    ("idx_diagnoses_icd_subject_id", "diagnoses_icd", "subject_id"),
    ("idx_diagnoses_icd_hadm_id", "diagnoses_icd", "hadm_id"),
    ("idx_prescriptions_subject_id", "prescriptions", "subject_id"),
    ("idx_prescriptions_hadm_id", "prescriptions", "hadm_id"),
    ("idx_discharge_subject_id", "discharge", "subject_id"),
    ("idx_discharge_hadm_id", "discharge", "hadm_id"),
    ("idx_discharge_note_id", "discharge", "note_id"),
]


def load_tables(conn: sqlite3.Connection) -> None:
    for table_name, meta in TABLES.items():
        csv_path = CSV_DIR / meta["file"]
        parse_dates = meta["date_cols"] if meta["date_cols"] else False
        df = pd.read_csv(csv_path, parse_dates=parse_dates)
        df.to_sql(table_name, conn, if_exists="replace", index=False)
        print(f"  {table_name}: {len(df)} rows loaded")


def load_discharge(conn: sqlite3.Connection) -> None:
    """Load discharge notes from MIMIC-IV-Note CSV or synthetic fallback."""
    # Try MIMIC-IV-Note directory first
    csv_path = NOTE_CSV_DIR / DISCHARGE_TABLE["file"]
    if not csv_path.exists():
        # Fall back to project data directory (synthetic notes)
        csv_path = DB_PATH.parent / DISCHARGE_TABLE["file"]

    if not csv_path.exists():
        print(
            "  discharge: CSV not found. Run the synthetic generator first:\n"
            "    python scripts/generate_synthetic_notes.py"
        )
        return

    parse_dates = DISCHARGE_TABLE["date_cols"]
    df = pd.read_csv(csv_path, parse_dates=parse_dates if parse_dates else False)
    df.to_sql("discharge", conn, if_exists="replace", index=False)
    print(f"  discharge: {len(df)} rows loaded")


def create_indexes(conn: sqlite3.Connection) -> None:
    for idx_name, table, column in INDEXES:
        # Only create index if the table exists
        exists = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (table,),
        ).fetchone()
        if exists:
            conn.execute(
                f"CREATE INDEX IF NOT EXISTS {idx_name} ON {table}({column})"
            )
    conn.commit()


def main() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Database: {DB_PATH}")

    conn = sqlite3.connect(DB_PATH)
    try:
        print("Loading tables...")
        load_tables(conn)
        print("Loading discharge notes...")
        load_discharge(conn)
        print("Creating indexes...")
        create_indexes(conn)
        print("Done.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
