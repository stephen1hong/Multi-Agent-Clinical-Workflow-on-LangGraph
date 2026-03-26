"""API endpoints for the HITL clinical workflow dashboard."""

from fastapi import APIRouter, HTTPException

from src.api.schemas import (
    StartRunRequest,
    StartRunResponse,
    ResumeRequest,
    RunStateResponse,
    RunSummary,
)
from src.api import graph_manager

router = APIRouter(prefix="/api")


@router.post("/runs/start", response_model=StartRunResponse)
def start_run(request: StartRunRequest):
    """Pick a patient, run pipeline through critic, pause at human review."""
    try:
        thread_id = graph_manager.start_run(
            subject_id=request.subject_id,
            hadm_id=request.hadm_id,
        )
        info = graph_manager._threads[thread_id]
        return StartRunResponse(
            thread_id=thread_id,
            subject_id=info["subject_id"],
            hadm_id=info.get("hadm_id"),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/runs/{thread_id}/state", response_model=RunStateResponse)
def get_run_state(thread_id: str):
    """Get the full state + interrupt payload for the dashboard."""
    try:
        state = graph_manager.get_run_state(thread_id)
        return RunStateResponse(**state)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/runs/{thread_id}/resume", response_model=RunStateResponse)
def resume_run(thread_id: str, request: ResumeRequest):
    """Submit human decision and resume the graph."""
    decision = {
        "action": request.action,
        "reviewer_notes": request.reviewer_notes,
    }
    if request.action == "modify" and request.modified_medications:
        decision["modified_medications"] = [
            m.model_dump() for m in request.modified_medications
        ]

    try:
        state = graph_manager.resume_run(thread_id, decision)
        return RunStateResponse(**state)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/runs", response_model=list[RunSummary])
def list_runs():
    """List all active/completed runs."""
    return [RunSummary(**r) for r in graph_manager.list_runs()]
