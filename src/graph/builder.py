"""Build and expose the clinical workflow StateGraph."""

import json
import sys

from langgraph.graph import START, END, StateGraph

from src.graph.state import ClinicalWorkflowState
from src.graph.nodes import (
    triage_node,
    extraction_node,
    grounding_node,
    critic_node,
    refiner_node,
    human_review_node,
    MAX_REVISIONS,
)


def should_refine(state: ClinicalWorkflowState) -> str:
    """Route after critic: loop back to refiner or finish (CLI mode only)."""
    if state.get("revision_count", 0) >= MAX_REVISIONS:
        return "end"
    critic_result = state.get("critic_result", [])
    has_high = any(item.get("severity") == "high" for item in critic_result)
    if not critic_result or not has_high:
        return "end"
    return "refiner"


def should_continue_after_review(state: ClinicalWorkflowState) -> str:
    """Route after human review: approve/modify → END, re-extract → refiner."""
    decision = state.get("human_decision", {})
    action = decision.get("action", "approve")
    if action == "re-extract":
        return "refiner"
    return "end"


def build_clinical_workflow(checkpointer=None):
    """Construct the clinical workflow graph.

    With checkpointer: includes human_review node with interrupt().
    Without checkpointer: uses auto-routing via should_refine (CLI mode).

    HITL flow:
        START → triage → extraction → grounding → critic → human_review [INTERRUPT]
                                         ↑                       |
                                         +--- refiner <----------+ (re-extract)
                                                                 +--→ END (approve/modify)

    CLI flow:
        START → triage → extraction → grounding → critic -+
                                         ↑                 |
                                         +-- refiner <-----+ (if high severity)
                                                           +--→ END
    """
    builder = StateGraph(ClinicalWorkflowState)

    builder.add_node("triage", triage_node)
    builder.add_node("extraction", extraction_node)
    builder.add_node("grounding", grounding_node)
    builder.add_node("critic", critic_node)
    builder.add_node("refiner", refiner_node)

    builder.add_edge(START, "triage")
    builder.add_edge("triage", "extraction")
    builder.add_edge("extraction", "grounding")
    builder.add_edge("grounding", "critic")

    if checkpointer is not None:
        # HITL mode: critic → human_review → route on decision
        builder.add_node("human_review", human_review_node)
        builder.add_edge("critic", "human_review")
        builder.add_conditional_edges(
            "human_review",
            should_continue_after_review,
            {"refiner": "refiner", "end": END},
        )
        builder.add_edge("refiner", "grounding")
        return builder.compile(checkpointer=checkpointer)
    else:
        # CLI mode: auto-route on severity
        builder.add_conditional_edges(
            "critic",
            should_refine,
            {"refiner": "refiner", "end": END},
        )
        builder.add_edge("refiner", "grounding")
        return builder.compile()


# Module-level compiled graph for import convenience (CLI mode, no checkpointer)
clinical_workflow = build_clinical_workflow()


def _print_relationship_triplets(medications: list[dict]) -> None:
    """Display medications as relationship triplets."""
    print("\n=== Medication Relationship Triplets ===")
    for med in medications:
        drug = med.get("drug", "?")
        dosage = med.get("dosage", "unknown")
        route = med.get("route", "unknown")
        indication = med.get("indication", "unknown")
        print(f"  [{drug}] --dose--> [{dosage}]")
        print(f"  [{drug}] --route--> [{route}]")
        print(f"  [{drug}] --indication--> [{indication}]")
        print()


if __name__ == "__main__":
    # Try to fetch a real note from the DB; fall back to hardcoded sample
    sample_note = None
    subject_id = 10006580
    hadm_id = None
    note_id = None

    try:
        from src.db.notes import fetch_note

        sample_note = fetch_note(subject_id)
        if sample_note:
            print("Using discharge note from database.\n")
    except Exception:
        pass

    if not sample_note:
        print("No DB note found; using hardcoded sample.\n")
        sample_note = (
            "Patient is a 65-year-old male admitted for acute cholecystitis. "
            "Started on IV Piperacillin-Tazobactam 4.5g q8h and IV Metronidazole "
            "500mg q8h for infection. Pain managed with IV Morphine 2mg PRN for "
            "pain management and PO Acetaminophen 650mg q6h for pain management. "
            "Patient also on home medications: PO Metoprolol 25mg BID for "
            "hypertension and PO Lisinopril 10mg daily for hypertension. "
            "DVT prophylaxis with SC Heparin 5000 units BID. Surgical consult "
            "placed for possible laparoscopic cholecystectomy."
        )

    initial_state = {
        "clinical_note": sample_note,
        "subject_id": subject_id,
        "hadm_id": hadm_id,
        "note_id": note_id,
    }

    print("Running clinical workflow...\n")
    result = clinical_workflow.invoke(initial_state)

    print("=== Triage ===")
    print(json.dumps(result["triage"], indent=2))

    print("\n=== Extracted Medications ===")
    print(json.dumps(result["medications"], indent=2))

    _print_relationship_triplets(result["medications"])

    print("=== Grounding Results ===")
    print(json.dumps(result["grounding"], indent=2))

    print("\n=== Critic Results ===")
    print(json.dumps(result.get("critic_result", []), indent=2))

    print(f"\n=== Revision Count: {result.get('revision_count', 0)} ===")
