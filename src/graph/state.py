"""Shared state definitions for the clinical workflow graph."""

from typing import TypedDict


class Medication(TypedDict):
    drug: str
    dosage: str
    route: str
    indication: str


class GroundingResult(TypedDict):
    drug: str
    dosage: str
    route: str
    indication: str
    found_in_db: bool
    db_match: dict | None


class HumanDecision(TypedDict, total=False):
    action: str  # "approve" | "modify" | "re-extract"
    modified_medications: list[Medication]  # only if action == "modify"
    reviewer_notes: str


class ClinicalWorkflowState(TypedDict):
    # Inputs
    clinical_note: str
    subject_id: int
    hadm_id: int | None
    note_id: str | None
    # Outputs
    triage: dict
    medications: list[Medication]
    grounding: list[GroundingResult]
    # Critic / Refiner loop
    critic_result: list[dict]
    revision_count: int
    # Human-in-the-loop
    human_decision: HumanDecision
