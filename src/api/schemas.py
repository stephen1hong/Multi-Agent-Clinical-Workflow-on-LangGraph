"""Pydantic request/response models for the HITL API."""

from pydantic import BaseModel


class MedicationSchema(BaseModel):
    drug: str
    dosage: str = "unknown"
    route: str = "unknown"
    indication: str = "unknown"


class StartRunRequest(BaseModel):
    subject_id: int | None = None
    hadm_id: int | None = None


class StartRunResponse(BaseModel):
    thread_id: str
    subject_id: int
    hadm_id: int | None = None


class ResumeRequest(BaseModel):
    action: str  # "approve" | "modify" | "re-extract"
    modified_medications: list[MedicationSchema] | None = None
    reviewer_notes: str = ""


class RunStateResponse(BaseModel):
    thread_id: str
    status: str  # "interrupted" | "completed" | "error"
    clinical_note: str | None = None
    subject_id: int | None = None
    hadm_id: int | None = None
    triage: dict | None = None
    medications: list[dict] | None = None
    grounding: list[dict] | None = None
    critic_result: list[dict] | None = None
    revision_count: int = 0
    human_decision: dict | None = None
    next_nodes: list[str] = []


class RunSummary(BaseModel):
    thread_id: str
    subject_id: int | None = None
    status: str
