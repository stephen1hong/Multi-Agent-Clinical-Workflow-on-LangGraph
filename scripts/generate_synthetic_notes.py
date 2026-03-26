"""Generate synthetic discharge notes from MIMIC-IV demo structured data.

The MIMIC-IV demo dataset does not include discharge.csv (that's in the
separate MIMIC-IV-Note module). This script creates realistic synthetic
discharge notes by joining admissions, prescriptions, and diagnoses data.

Each note includes explicit indication phrases ("for [condition]") to
exercise the medication-indication extraction pipeline.

Output: data/discharge.csv matching the MIMIC-IV-Note schema:
  note_id, subject_id, hadm_id, note_type, note_seq, charttime, storetime, text
"""

import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "mimic_iv.db"
OUTPUT_CSV = PROJECT_ROOT / "data" / "discharge.csv"

# Mapping from ICD-9/10 categories to plain-language indication phrases.
# Used to link medications to diagnoses in generated notes.
ICD_CATEGORY_INDICATIONS = {
    "hypertens": "hypertension",
    "diabetes": "diabetes mellitus",
    "heart failure": "heart failure",
    "atrial fibrillation": "atrial fibrillation",
    "pneumonia": "pneumonia",
    "sepsis": "sepsis",
    "urinary tract": "urinary tract infection",
    "chronic kidney": "chronic kidney disease",
    "anemia": "anemia",
    "pain": "pain management",
    "anxiety": "anxiety",
    "depression": "depression",
    "hypothyroid": "hypothyroidism",
    "asthma": "asthma",
    "copd": "COPD",
    "chronic obstructive": "COPD",
    "deep vein": "DVT prophylaxis",
    "thrombo": "DVT prophylaxis",
    "anticoag": "anticoagulation",
    "cholecyst": "cholecystitis",
    "gastro": "gastrointestinal disorder",
    "nausea": "nausea",
    "infection": "infection",
    "fever": "fever",
}


def _get_indication(drug_name: str, diagnoses: list[str]) -> str:
    """Infer an indication phrase from drug name and diagnoses list."""
    drug_lower = drug_name.lower()

    # Direct drug-to-indication heuristics
    drug_indications = {
        "heparin": "DVT prophylaxis",
        "enoxaparin": "DVT prophylaxis",
        "metoprolol": "hypertension",
        "lisinopril": "hypertension",
        "amlodipine": "hypertension",
        "atorvastatin": "hyperlipidemia",
        "simvastatin": "hyperlipidemia",
        "metformin": "diabetes mellitus",
        "insulin": "diabetes mellitus",
        "acetaminophen": "pain management",
        "morphine": "pain management",
        "hydromorphone": "pain management",
        "oxycodone": "pain management",
        "fentanyl": "pain management",
        "ondansetron": "nausea",
        "pantoprazole": "GI prophylaxis",
        "omeprazole": "GI prophylaxis",
        "vancomycin": "infection",
        "piperacillin": "infection",
        "cefazolin": "infection",
        "meropenem": "infection",
        "ciprofloxacin": "infection",
        "levofloxacin": "infection",
        "furosemide": "fluid overload",
        "warfarin": "anticoagulation",
        "aspirin": "cardiovascular prophylaxis",
        "albuterol": "bronchospasm",
        "ipratropium": "bronchospasm",
        "docusate": "constipation prophylaxis",
        "senna": "constipation prophylaxis",
    }

    for drug_key, indication in drug_indications.items():
        if drug_key in drug_lower:
            return indication

    # Try to match against diagnoses
    for dx in diagnoses:
        dx_lower = dx.lower()
        for pattern, indication in ICD_CATEGORY_INDICATIONS.items():
            if pattern in dx_lower:
                return indication

    return "as clinically indicated"


def generate_notes() -> pd.DataFrame:
    """Generate one synthetic discharge note per admission."""
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found at {DB_PATH}. "
            "Run scripts/load_mimic_to_sqlite.py first."
        )

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        # Fetch all admissions
        admissions = conn.execute(
            "SELECT subject_id, hadm_id, admittime, dischtime, admission_type "
            "FROM admissions ORDER BY subject_id, admittime"
        ).fetchall()

        records = []
        for i, adm in enumerate(admissions):
            subject_id = adm["subject_id"]
            hadm_id = adm["hadm_id"]

            # Fetch prescriptions for this admission
            meds = conn.execute(
                "SELECT drug, dose_val_rx, dose_unit_rx, route "
                "FROM prescriptions "
                "WHERE subject_id = ? AND hadm_id = ?",
                (subject_id, hadm_id),
            ).fetchall()

            # Fetch diagnoses with descriptions
            diagnoses = conn.execute(
                "SELECT d.icd_code, dd.long_title "
                "FROM diagnoses_icd d "
                "LEFT JOIN d_icd_diagnoses dd "
                "  ON d.icd_code = dd.icd_code AND d.icd_version = dd.icd_version "
                "WHERE d.subject_id = ? AND d.hadm_id = ? "
                "ORDER BY d.seq_num",
                (subject_id, hadm_id),
            ).fetchall()

            # Build the note
            note_text = _build_note(adm, meds, diagnoses)

            records.append(
                {
                    "note_id": f"SYN-{i + 1:05d}",
                    "subject_id": subject_id,
                    "hadm_id": hadm_id,
                    "note_type": "DS",
                    "note_seq": 1,
                    "charttime": adm["dischtime"],
                    "storetime": adm["dischtime"],
                    "text": note_text,
                }
            )

        return pd.DataFrame(records)
    finally:
        conn.close()


def _build_note(adm, meds, diagnoses) -> str:
    """Build a synthetic discharge note from structured data."""
    sections = []

    # Header
    sections.append(
        f"DISCHARGE SUMMARY\n"
        f"Subject ID: {adm['subject_id']}  |  Admission ID: {adm['hadm_id']}\n"
        f"Admission Type: {adm['admission_type']}\n"
        f"Admitted: {adm['admittime']}  |  Discharged: {adm['dischtime']}"
    )

    # Diagnoses
    dx_titles = []
    if diagnoses:
        sections.append("\nDIAGNOSES:")
        for j, dx in enumerate(diagnoses):
            title = dx["long_title"] or f"ICD {dx['icd_code']}"
            dx_titles.append(title)
            marker = " (principal)" if j == 0 else ""
            sections.append(f"  {j + 1}. {title}{marker}")

    # Medications with indications
    if meds:
        sections.append("\nMEDICATIONS ON DISCHARGE:")
        # Deduplicate by drug name (keep first occurrence)
        seen_drugs = set()
        for med in meds:
            drug = med["drug"]
            if drug.lower() in seen_drugs:
                continue
            seen_drugs.add(drug.lower())

            dose = med["dose_val_rx"] or "unknown"
            unit = med["dose_unit_rx"] or ""
            route = med["route"] or "unknown"
            indication = _get_indication(drug, dx_titles)

            dose_str = f"{dose} {unit}".strip() if dose != "unknown" else "dose unknown"
            sections.append(
                f"  - {drug} {dose_str} {route} for {indication}"
            )

    # Brief course
    sections.append(
        "\nHOSPITAL COURSE:\n"
        f"Patient was admitted for {dx_titles[0] if dx_titles else 'evaluation'}. "
        "Hospital course was uncomplicated. "
        "Patient is discharged in stable condition with the above medications."
    )

    return "\n".join(sections)


def main() -> None:
    print("Generating synthetic discharge notes...")
    df = generate_notes()

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Wrote {len(df)} notes to {OUTPUT_CSV}")

    # Also load into the database
    conn = sqlite3.connect(DB_PATH)
    try:
        df.to_sql("discharge", conn, if_exists="replace", index=False)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_discharge_subject_id "
            "ON discharge(subject_id)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_discharge_hadm_id "
            "ON discharge(hadm_id)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_discharge_note_id "
            "ON discharge(note_id)"
        )
        conn.commit()
        print(f"Loaded {len(df)} notes into discharge table in {DB_PATH}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
