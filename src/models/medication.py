"""Pydantic models for medication relationship extraction.

Each medication is represented as a relationship triplet:
  [Subject: drug] -- [Predicate: dose/route/indication] -- [Object: value]
"""

from pydantic import BaseModel, Field


class MedicationRelationship(BaseModel):
    """Relationship triplet: [Subject: drug] -- [Predicate] -- [Object: value]"""

    drug: str = Field(..., description="Generic or brand name")
    dosage: str = Field(default="unknown", description="Dose + frequency")
    route: str = Field(default="unknown", description="PO, IV, SC, IM, etc.")
    indication: str = Field(
        default="unknown",
        description="Clinical reason from note context",
    )


class ExtractionResult(BaseModel):
    """Wrapper for batch validation of extracted medications."""

    medications: list[MedicationRelationship]
