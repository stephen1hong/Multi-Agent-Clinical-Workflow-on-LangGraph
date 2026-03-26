"""Core orchestration: thread management, start/resume/state for the HITL graph."""

import uuid

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.db.connection import get_connection
from src.graph.builder import build_clinical_workflow

# In-memory checkpointer — threads lost on restart
checkpointer = MemorySaver()
graph = build_clinical_workflow(checkpointer=checkpointer)

# Track active threads: thread_id → {subject_id, hadm_id, status}
_threads: dict[str, dict] = {}


def pick_random_subject() -> dict:
    """Pick a random subject that has both a discharge note and prescriptions."""
    conn = get_connection()
    try:
        row = conn.execute(
            """
            SELECT d.subject_id, d.hadm_id, d.text AS clinical_note
            FROM discharge d
            JOIN prescriptions p ON d.subject_id = p.subject_id AND d.hadm_id = p.hadm_id
            GROUP BY d.subject_id, d.hadm_id
            ORDER BY RANDOM()
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            raise RuntimeError("No subjects found with both discharge notes and prescriptions")
        return dict(row)
    finally:
        conn.close()


def start_run(subject_id: int | None = None, hadm_id: int | None = None) -> str:
    """Start a new clinical workflow run. Blocks until interrupt at human_review."""
    if subject_id is None:
        patient = pick_random_subject()
        subject_id = patient["subject_id"]
        hadm_id = patient["hadm_id"]
        clinical_note = patient["clinical_note"]
    else:
        conn = get_connection()
        try:
            if hadm_id is not None:
                row = conn.execute(
                    "SELECT text FROM discharge WHERE subject_id = ? AND hadm_id = ?",
                    (subject_id, hadm_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT text, hadm_id FROM discharge WHERE subject_id = ? LIMIT 1",
                    (subject_id,),
                ).fetchone()
                if row:
                    hadm_id = row["hadm_id"]
            if row is None:
                raise ValueError(f"No discharge note found for subject_id={subject_id}")
            clinical_note = row["text"]
        finally:
            conn.close()

    thread_id = uuid.uuid4().hex[:12]
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "clinical_note": clinical_note,
        "subject_id": subject_id,
        "hadm_id": hadm_id,
        "note_id": None,
    }

    # invoke() blocks until the interrupt at human_review
    graph.invoke(initial_state, config=config)

    _threads[thread_id] = {
        "subject_id": subject_id,
        "hadm_id": hadm_id,
        "status": "interrupted",
    }

    return thread_id


def get_run_state(thread_id: str) -> dict:
    """Get the current state of a workflow run."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)

    values = snapshot.values or {}
    next_nodes = list(snapshot.next) if snapshot.next else []

    if next_nodes:
        status = "interrupted"
    else:
        status = "completed"

    # Update tracked status
    if thread_id in _threads:
        _threads[thread_id]["status"] = status

    return {
        "thread_id": thread_id,
        "status": status,
        "clinical_note": values.get("clinical_note"),
        "subject_id": values.get("subject_id"),
        "hadm_id": values.get("hadm_id"),
        "triage": values.get("triage"),
        "medications": values.get("medications"),
        "grounding": values.get("grounding"),
        "critic_result": values.get("critic_result"),
        "revision_count": values.get("revision_count", 0),
        "human_decision": values.get("human_decision"),
        "next_nodes": next_nodes,
    }


def resume_run(thread_id: str, human_decision: dict) -> dict:
    """Resume a workflow run with the human's decision."""
    config = {"configurable": {"thread_id": thread_id}}

    graph.invoke(Command(resume=human_decision), config=config)

    return get_run_state(thread_id)


def list_runs() -> list[dict]:
    """List all tracked runs with their status."""
    results = []
    for thread_id, info in _threads.items():
        # Refresh status
        try:
            state = get_run_state(thread_id)
            status = state["status"]
        except Exception:
            status = info.get("status", "unknown")

        results.append({
            "thread_id": thread_id,
            "subject_id": info.get("subject_id"),
            "status": status,
        })
    return results
