"""Node functions for the clinical workflow graph."""

import json
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from langgraph.types import interrupt
from pydantic import ValidationError

from src.db.connection import get_connection
from src.graph.state import ClinicalWorkflowState
from src.models.medication import MedicationRelationship

# Load .env from project root
load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")

MODEL = "claude-sonnet-4-5-20250929"
MAX_REVISIONS = 2

# Lazy singleton client
_client: anthropic.Anthropic | None = None


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


def _parse_json_response(text: str) -> dict | list:
    """Strip markdown fences and parse JSON from Claude's response."""
    text = text.strip()
    if text.startswith("```"):
        # Remove opening fence (```json or ```)
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return json.loads(text.strip())


def _validate_medications(raw: list) -> list[dict]:
    """Validate each raw medication dict through MedicationRelationship.

    On validation failure for an item, produces a fallback dict with
    drug='PARSE_ERROR' so the critic node can flag it.
    """
    validated = []
    for item in raw:
        try:
            med = MedicationRelationship.model_validate(item)
            validated.append(med.model_dump())
        except (ValidationError, Exception):
            validated.append(
                {
                    "drug": "PARSE_ERROR",
                    "dosage": str(item),
                    "route": "unknown",
                    "indication": "unknown",
                }
            )
    return validated


# ---------------------------------------------------------------------------
# Triage node
# ---------------------------------------------------------------------------

TRIAGE_SYSTEM = """\
You are a clinical triage classifier. Given a clinical note, classify the
patient encounter into exactly one category: Surgical, Medical, or ICU.

Respond with JSON only, no extra text:
{"classification": "<Surgical|Medical|ICU>", "reasoning": "<one sentence>"}
"""


def triage_node(state: ClinicalWorkflowState) -> dict:
    """Classify the clinical note as Surgical, Medical, or ICU."""
    client = _get_client()
    response = client.messages.create(
        model=MODEL,
        max_tokens=256,
        system=TRIAGE_SYSTEM,
        messages=[{"role": "user", "content": state["clinical_note"]}],
    )
    result = _parse_json_response(response.content[0].text)
    return {"triage": result}


# ---------------------------------------------------------------------------
# Extraction node
# ---------------------------------------------------------------------------

EXTRACTION_SYSTEM = """\
You are a clinical NLP extraction specialist. Given a clinical note, extract
every medication mentioned as a relationship triplet:
  [Subject: Drug] -> [Predicate: Dose/Route/Indication] -> [Object: value]

For each medication, extract:
- drug: generic or brand name
- dosage: dose amount + frequency (e.g., "500mg q8h")
- route: standardized abbreviation matching MIMIC conventions:
  PO (oral), IV (intravenous), SC (subcutaneous), IM (intramuscular),
  IH (inhalation), TP (topical), PR (rectal), SL (sublingual),
  NEB (nebulizer), NG (nasogastric)
- indication: the clinical reason for the medication as stated or implied
  in the note (e.g., "pain management", "DVT prophylaxis", "infection",
  "hypertension"). Use the surrounding clinical context to infer the reason.

If dosage, route, or indication is not stated or inferable, use "unknown".

Respond with a JSON array only, no extra text:
[{"drug": "...", "dosage": "...", "route": "...", "indication": "..."}]
"""


def extraction_node(state: ClinicalWorkflowState) -> dict:
    """Extract medications from the clinical note via Claude + Pydantic."""
    client = _get_client()
    response = client.messages.create(
        model=MODEL,
        max_tokens=4096,
        system=EXTRACTION_SYSTEM,
        messages=[{"role": "user", "content": state["clinical_note"]}],
    )
    raw = _parse_json_response(response.content[0].text)
    medications = _validate_medications(raw)
    return {"medications": medications}


# ---------------------------------------------------------------------------
# Grounding node
# ---------------------------------------------------------------------------


def grounding_node(state: ClinicalWorkflowState) -> dict:
    """Match extracted medications against the prescriptions table."""
    medications = state["medications"]
    subject_id = state["subject_id"]
    hadm_id = state.get("hadm_id")

    conn = get_connection()
    try:
        # Build query based on available identifiers
        if hadm_id is not None:
            query = (
                "SELECT drug, dose_val_rx, dose_unit_rx, route "
                "FROM prescriptions "
                "WHERE subject_id = ? AND hadm_id = ?"
            )
            params = (subject_id, hadm_id)
        else:
            query = (
                "SELECT drug, dose_val_rx, dose_unit_rx, route "
                "FROM prescriptions "
                "WHERE subject_id = ?"
            )
            params = (subject_id,)

        rows = conn.execute(query, params).fetchall()
        db_drugs = [dict(row) for row in rows]
    finally:
        conn.close()

    grounding_results = []
    for med in medications:
        match = _find_match(med["drug"], db_drugs)
        grounding_results.append(
            {
                "drug": med["drug"],
                "dosage": med["dosage"],
                "route": med["route"],
                "indication": med.get("indication", "unknown"),
                "found_in_db": match is not None,
                "db_match": match,
            }
        )

    return {"grounding": grounding_results}


def _find_match(extracted_drug: str, db_drugs: list[dict]) -> dict | None:
    """Case-insensitive bidirectional substring match."""
    extracted_lower = extracted_drug.lower()
    for row in db_drugs:
        db_lower = row["drug"].lower()
        if extracted_lower in db_lower or db_lower in extracted_lower:
            return row
    return None


# ---------------------------------------------------------------------------
# Critic node
# ---------------------------------------------------------------------------

CRITIC_SYSTEM = """\
You are a clinical data quality critic. You receive:
1. The original clinical note
2. Extracted medications (drug, dosage, route, indication)
3. Grounding results (whether each medication was found in the prescriptions DB)

Compare the extracted medications and grounding results against the original
clinical note. Identify any discrepancies:
- "high" severity: drug name mismatch (e.g. note says one drug but extraction
  or DB shows a different drug), or a medication clearly mentioned in the note
  is completely missing from extraction, or drug is "PARSE_ERROR"
- "medium" severity: dosage or route mismatch between note and extraction/DB
- "medium" severity: indication_mismatch — the extracted indication does not
  match the clinical context in the note (e.g., antibiotic listed as "pain
  management" instead of "infection")
- "low" severity: minor formatting differences, indication is "unknown" when
  it could reasonably be inferred

Respond with a JSON array only, no extra text. Each item:
{"type": "<drug_mismatch|dosage_mismatch|route_mismatch|missing_drug|extra_drug|indication_mismatch>",
 "severity": "high|medium|low",
 "description": "<what is wrong>",
 "suggestion": "<how to fix it>"}

If there are no discrepancies, respond with an empty array: []
"""


def critic_node(state: ClinicalWorkflowState) -> dict:
    """Detect discrepancies between extracted meds, grounding, and the note."""
    client = _get_client()
    user_content = (
        f"=== Clinical Note ===\n{state['clinical_note']}\n\n"
        f"=== Extracted Medications ===\n{json.dumps(state['medications'], indent=2)}\n\n"
        f"=== Grounding Results ===\n{json.dumps(state['grounding'], indent=2)}"
    )
    response = client.messages.create(
        model=MODEL,
        max_tokens=4096,
        system=CRITIC_SYSTEM,
        messages=[{"role": "user", "content": user_content}],
    )
    result = _parse_json_response(response.content[0].text)
    revision_count = state.get("revision_count", 0) + 1
    return {"critic_result": result, "revision_count": revision_count}


# ---------------------------------------------------------------------------
# Refiner node
# ---------------------------------------------------------------------------

REFINER_SYSTEM = """\
You are a clinical NLP extraction specialist performing a correction pass.
You receive:
1. The original clinical note
2. The current extracted medications (drug, dosage, route, indication)
3. Grounding results from the prescriptions DB
4. Critic feedback listing discrepancies

Re-analyze the original clinical note and produce a corrected medication list
that addresses every issue raised by the critic. Keep medications that are
correct, fix those that have errors, and add any that were missed.

For each medication, provide all four fields:
- drug: generic or brand name
- dosage: dose + frequency
- route: standardized abbreviation (PO, IV, SC, IM, IH, TP, PR, SL, NEB, NG)
- indication: clinical reason from the note context

If dosage, route, or indication is not stated or inferable, use "unknown".

Respond with a JSON array only, no extra text:
[{"drug": "...", "dosage": "...", "route": "...", "indication": "..."}]
"""


def refiner_node(state: ClinicalWorkflowState) -> dict:
    """Re-extract medications using critic feedback to correct discrepancies."""
    client = _get_client()
    user_content = (
        f"=== Clinical Note ===\n{state['clinical_note']}\n\n"
        f"=== Current Medications ===\n{json.dumps(state['medications'], indent=2)}\n\n"
        f"=== Grounding Results ===\n{json.dumps(state['grounding'], indent=2)}\n\n"
        f"=== Critic Feedback ===\n{json.dumps(state['critic_result'], indent=2)}"
    )
    response = client.messages.create(
        model=MODEL,
        max_tokens=4096,
        system=REFINER_SYSTEM,
        messages=[{"role": "user", "content": user_content}],
    )
    raw = _parse_json_response(response.content[0].text)
    medications = _validate_medications(raw)
    return {"medications": medications}


# ---------------------------------------------------------------------------
# Human review node (HITL interrupt)
# ---------------------------------------------------------------------------


def human_review_node(state: ClinicalWorkflowState) -> dict:
    """Pause execution and wait for human review via interrupt()."""
    review_payload = {
        "medications": state.get("medications", []),
        "grounding": state.get("grounding", []),
        "critic_result": state.get("critic_result", []),
    }
    human_decision = interrupt(review_payload)
    result = {"human_decision": human_decision}
    if human_decision.get("action") == "modify":
        result["medications"] = human_decision.get(
            "modified_medications", state["medications"]
        )
    return result
