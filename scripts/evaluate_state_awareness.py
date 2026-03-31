"""State-awareness evaluation for the clinical workflow graph.

Evaluates two metrics of graph state-awareness:

1. **Trajectory Accuracy** — Compares the actual node execution sequence against
   a gold-standard clinical path derived from MIMIC-IV discharge notes.  The gold
   path is determined post-hoc: if the extraction's relaxed F1 vs the gold
   standard is below a configurable threshold at the first critic checkpoint,
   the ideal graph *should* have routed to the refiner.

2. **Self-Correction Efficiency** — Counts how many critic -> refiner retry loops
   occur before the graph terminates, tracks F1 improvement across loops, and
   computes the Pearson correlation between loop count and final relaxed F1.

Outputs:
- JSON log of per-note state transitions (node sequence, timestamps, routing
  decisions with expected vs actual labels)
- Confusion matrix of expected vs actual agent handoffs at the critic routing
  decision point (the only conditional edge in the CLI-mode graph)

Usage:
    python scripts/evaluate_state_awareness.py -n 5 --save
    python scripts/evaluate_state_awareness.py -n 10 --f1-threshold 0.9 --save
    python scripts/evaluate_state_awareness.py -n 3
"""

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.db.connection import get_connection
from src.eval.gold_standard import load_gold_standard
from src.eval.metrics import (
    compute_prf1,
    match_medications,
    relaxed_match,
)
from src.graph.builder import build_clinical_workflow
from src.graph.nodes import MAX_REVISIONS

EVAL_DIR = PROJECT_ROOT / "data" / "eval_results"


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------

def _pearson_correlation(x: list[float], y: list[float]) -> float | None:
    """Pearson r without numpy.  Returns None if n < 3 or zero variance."""
    n = len(x)
    if n < 3:
        return None

    sum_x = sum(x)
    sum_y = sum(y)
    sum_xy = sum(a * b for a, b in zip(x, y))
    sum_x2 = sum(a * a for a in x)
    sum_y2 = sum(b * b for b in y)

    numerator = n * sum_xy - sum_x * sum_y
    denominator_sq = (n * sum_x2 - sum_x ** 2) * (n * sum_y2 - sum_y ** 2)

    if denominator_sq <= 0:
        return 0.0

    return numerator / math.sqrt(denominator_sq)


def _lcs_length(a: list, b: list) -> int:
    """Longest Common Subsequence length (for sequence similarity)."""
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[m][n]


# ---------------------------------------------------------------------------
# Trajectory capture
# ---------------------------------------------------------------------------

def capture_trajectory(graph, initial_state: dict) -> dict:
    """Run the graph via stream() and capture the full execution trajectory.

    Returns dict with node_sequence, transitions, medications/critic snapshots
    at each critic checkpoint, and the final merged state.
    """
    node_sequence: list[str] = []
    transitions: list[dict] = []
    medications_at_critics: list[list[dict]] = []
    critic_results: list[list[dict]] = []

    running_state = dict(initial_state)
    step = 0
    t0 = time.perf_counter()

    for chunk in graph.stream(initial_state, stream_mode="updates"):
        elapsed_ms = (time.perf_counter() - t0) * 1000
        for node_name, update in chunk.items():
            if node_name.startswith("__"):
                continue  # skip __start__ / __end__ meta-nodes

            step += 1
            node_sequence.append(node_name)
            running_state.update(update)

            # Snapshot at each critic checkpoint
            if node_name == "critic":
                medications_at_critics.append(
                    list(running_state.get("medications", []))
                )
                critic_results.append(update.get("critic_result", []))

            transitions.append({
                "step": step,
                "node": node_name,
                "elapsed_ms": round(elapsed_ms, 1),
                "state_keys_updated": list(update.keys()),
            })

    return {
        "node_sequence": node_sequence,
        "transitions": transitions,
        "medications_at_critics": medications_at_critics,
        "critic_results": critic_results,
        "final_state": running_state,
    }


# ---------------------------------------------------------------------------
# Gold trajectory derivation
# ---------------------------------------------------------------------------

def determine_gold_trajectory(
    medications_at_critics: list[list[dict]],
    gold_meds: list[dict],
    f1_threshold: float,
) -> list[str]:
    """Derive the expected (gold) node sequence from extraction quality.

    Logic:
    - Base path is always: triage -> extraction -> grounding -> critic
    - At the first critic, if relaxed F1(extracted, gold) < threshold the
      ideal graph should refine: -> refiner -> grounding -> critic
    - At the second critic revision_count hits MAX_REVISIONS so the graph
      must terminate regardless of quality.
    """
    base_path = ["triage", "extraction", "grounding", "critic"]

    if not gold_meds or not medications_at_critics:
        return base_path

    first_meds = medications_at_critics[0]
    match_result = match_medications(first_meds, gold_meds, match_fn=relaxed_match)
    prf1 = compute_prf1(match_result)

    if prf1.f1 < f1_threshold:
        return base_path + ["refiner", "grounding", "critic"]
    return base_path


# ---------------------------------------------------------------------------
# Per-note evaluation
# ---------------------------------------------------------------------------

def evaluate_note(
    graph,
    note: dict,
    gold_meds: list[dict],
    f1_threshold: float,
) -> dict:
    """Run the pipeline on one note and evaluate state-awareness."""
    initial_state = {
        "clinical_note": note["text"],
        "subject_id": note["subject_id"],
        "hadm_id": note["hadm_id"],
        "note_id": note["note_id"],
    }

    traj = capture_trajectory(graph, initial_state)
    actual_seq = traj["node_sequence"]
    meds_at_critics = traj["medications_at_critics"]
    crit_results = traj["critic_results"]

    # --- Gold trajectory & accuracy ---
    gold_seq = determine_gold_trajectory(meds_at_critics, gold_meds, f1_threshold)
    exact_match = actual_seq == gold_seq
    max_len = max(len(actual_seq), len(gold_seq), 1)
    lcs = _lcs_length(actual_seq, gold_seq)
    sequence_accuracy = lcs / max_len

    # --- Routing decisions at each critic checkpoint ---
    routing_decisions: list[dict] = []
    critic_positions = [j for j, n in enumerate(actual_seq) if n == "critic"]

    for i, (meds, crit_res) in enumerate(zip(meds_at_critics, crit_results)):
        # F1 at this checkpoint
        if gold_meds:
            mr = match_medications(meds, gold_meds, match_fn=relaxed_match)
            f1 = compute_prf1(mr).f1
        else:
            f1 = 1.0

        revision_count = i + 1
        at_max = revision_count >= MAX_REVISIONS

        # Expected routing
        if at_max:
            expected = "accept"
        elif f1 < f1_threshold:
            expected = "refine"
        else:
            expected = "accept"

        # Actual routing: did the graph go to refiner after this critic?
        actual = "accept"
        if i < len(critic_positions):
            pos = critic_positions[i]
            if pos + 1 < len(actual_seq) and actual_seq[pos + 1] == "refiner":
                actual = "refine"

        severity_counts = {"high": 0, "medium": 0, "low": 0}
        for issue in crit_res:
            sev = issue.get("severity", "low")
            severity_counts[sev] = severity_counts.get(sev, 0) + 1

        routing_decisions.append({
            "critic_pass": i + 1,
            "revision_count": revision_count,
            "at_max_revisions": at_max,
            "expected": expected,
            "actual": actual,
            "correct": expected == actual,
            "f1_at_decision": round(f1, 4),
            "critic_severities": severity_counts,
        })

    # --- F1 progression (self-correction) ---
    f1_progression: list[dict] = []
    for i, meds in enumerate(meds_at_critics):
        if gold_meds:
            mr = match_medications(meds, gold_meds, match_fn=relaxed_match)
            f1 = compute_prf1(mr).f1
        else:
            f1 = 1.0
        label = "extraction" if i == 0 else f"refinement_{i}"
        f1_progression.append({"after": label, "f1": round(f1, 4)})

    total_loops = max(0, len(meds_at_critics) - 1)
    final_f1 = f1_progression[-1]["f1"] if f1_progression else 0.0
    final_meds = traj["final_state"].get("medications", [])

    return {
        "note_id": note.get("note_id"),
        "subject_id": note["subject_id"],
        "hadm_id": note["hadm_id"],
        "trajectory": {
            "actual_sequence": actual_seq,
            "gold_sequence": gold_seq,
            "exact_match": exact_match,
            "sequence_accuracy": round(sequence_accuracy, 4),
            "transitions": traj["transitions"],
        },
        "routing_decisions": routing_decisions,
        "self_correction": {
            "total_loops": total_loops,
            "f1_progression": f1_progression,
            "final_f1": final_f1,
        },
        "n_medications_extracted": len(final_meds),
        "n_gold_medications": len(gold_meds),
    }


# ---------------------------------------------------------------------------
# Aggregate metrics
# ---------------------------------------------------------------------------

def build_confusion_matrix(routing_decisions: list[dict]) -> dict:
    """2x2 confusion matrix from critic routing decisions.

    Only includes genuine routing decisions (excludes forced terminations at
    MAX_REVISIONS and notes without gold-standard medications).

    Matrix layout::

                           Actual
                       refine    accept
        Expected  refine   TP        FN
                  accept   FP        TN
    """
    # Filter to genuine decisions only
    genuine = [
        d for d in routing_decisions
        if not d.get("at_max_revisions")
    ]

    tp = fp = fn = tn = 0
    for d in genuine:
        exp, act = d["expected"], d["actual"]
        if exp == "refine" and act == "refine":
            tp += 1
        elif exp == "accept" and act == "refine":
            fp += 1
        elif exp == "refine" and act == "accept":
            fn += 1
        else:
            tn += 1

    total = tp + fp + fn + tn
    accuracy = (tp + tn) / total if total > 0 else 0.0

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else None
    specificity = tn / (tn + fp) if (tn + fp) > 0 else None

    return {
        "labels": ["refine", "accept"],
        "matrix": [[tp, fn], [fp, tn]],
        "counts": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
        "accuracy": round(accuracy, 4),
        "sensitivity": round(sensitivity, 4) if sensitivity is not None else None,
        "specificity": round(specificity, 4) if specificity is not None else None,
        "total_decisions": total,
        "excluded_forced_terminations": len(routing_decisions) - len(genuine),
        "descriptions": {
            "TP": "Needed refinement, critic correctly routed to refiner",
            "FP": "Good extraction, but critic unnecessarily routed to refiner",
            "FN": "Needed refinement, but critic incorrectly accepted",
            "TN": "Good extraction, critic correctly accepted",
        },
    }


def compute_self_correction_stats(note_results: list[dict]) -> dict:
    """Aggregate self-correction efficiency across all notes."""
    loop_counts: list[int] = []
    final_f1s: list[float] = []
    f1_deltas: list[float] = []

    for r in note_results:
        sc = r["self_correction"]
        loop_counts.append(sc["total_loops"])
        final_f1s.append(sc["final_f1"])

        prog = sc["f1_progression"]
        if sc["total_loops"] > 0 and len(prog) >= 2:
            delta = prog[-1]["f1"] - prog[0]["f1"]
            f1_deltas.append(delta)

    n = len(loop_counts)
    pearson_r = _pearson_correlation(
        [float(c) for c in loop_counts], final_f1s
    ) if n >= 3 else None

    notes_with_loops = sum(1 for c in loop_counts if c > 0)
    improved = sum(1 for d in f1_deltas if d > 0)
    degraded = sum(1 for d in f1_deltas if d < 0)
    unchanged = sum(1 for d in f1_deltas if d == 0)

    return {
        "total_notes": n,
        "notes_with_loops": notes_with_loops,
        "mean_loops": round(sum(loop_counts) / n, 4) if n > 0 else 0,
        "max_loops": max(loop_counts) if loop_counts else 0,
        "mean_final_f1": round(sum(final_f1s) / n, 4) if n > 0 else 0,
        "pearson_r_loops_vs_f1": (
            round(pearson_r, 4) if pearson_r is not None else None
        ),
        "refinement_outcomes": {
            "notes_refined": notes_with_loops,
            "improved": improved,
            "degraded": degraded,
            "unchanged": unchanged,
            "mean_f1_delta": (
                round(sum(f1_deltas) / len(f1_deltas), 4)
                if f1_deltas else None
            ),
        },
    }


# ---------------------------------------------------------------------------
# DB query (mirrors scripts/evaluate.py)
# ---------------------------------------------------------------------------

def fetch_all_notes(limit: int | None = None) -> list[dict]:
    """Fetch discharge notes from the database."""
    conn = get_connection()
    try:
        query = (
            "SELECT note_id, subject_id, hadm_id, text "
            "FROM discharge ORDER BY note_id"
        )
        if limit:
            query += f" LIMIT {limit}"
        rows = conn.execute(query).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Pretty-print summary
# ---------------------------------------------------------------------------

def print_summary(
    note_results: list[dict],
    confusion: dict,
    self_correction: dict,
) -> None:
    n = len(note_results)
    valid = [r for r in note_results if "error" not in r]

    print("\n" + "=" * 70)
    print("STATE-AWARENESS EVALUATION SUMMARY")
    print("=" * 70)

    # -- Trajectory Accuracy --
    exact = sum(1 for r in note_results if r["trajectory"]["exact_match"])
    mean_acc = (
        sum(r["trajectory"]["sequence_accuracy"] for r in note_results) / n
        if n > 0 else 0
    )
    errors = n - len(valid)

    print(f"\n--- Trajectory Accuracy ({n} notes, {errors} errors) ---")
    if n > 0:
        print(f"  Exact path match:       {exact}/{n} ({exact / n:.1%})")
        print(f"  Mean sequence accuracy:  {mean_acc:.4f}  (LCS / max-length)")

    traj_counts: dict[str, int] = {}
    for r in note_results:
        key = " -> ".join(r["trajectory"]["actual_sequence"]) or "(empty)"
        traj_counts[key] = traj_counts.get(key, 0) + 1
    print(f"\n  Observed trajectories:")
    for path, count in sorted(traj_counts.items(), key=lambda x: -x[1]):
        print(f"    [{count:>3d}x]  {path}")

    # -- Confusion Matrix --
    cm = confusion["matrix"]
    td = confusion["total_decisions"]
    print(f"\n--- Handoff Confusion Matrix ({td} routing decisions) ---")
    print(f"  (excluded {confusion['excluded_forced_terminations']}"
          f" forced terminations at MAX_REVISIONS)")
    print()
    print(f"                           Actual")
    print(f"                       refine    accept")
    print(f"    Expected  refine  [{cm[0][0]:>5d}    {cm[0][1]:>5d} ]")
    print(f"              accept  [{cm[1][0]:>5d}    {cm[1][1]:>5d} ]")
    print(f"\n  Routing accuracy:  {confusion['accuracy']:.4f}")
    if confusion["sensitivity"] is not None:
        print(f"  Sensitivity:       {confusion['sensitivity']:.4f}"
              "  (detect issues)")
    if confusion["specificity"] is not None:
        print(f"  Specificity:       {confusion['specificity']:.4f}"
              "  (accept good)")

    # -- Self-Correction Efficiency --
    sc = self_correction
    print(f"\n--- Self-Correction Efficiency ---")
    print(f"  Notes evaluated:       {sc['total_notes']}")
    print(f"  Notes with retry loop: {sc['notes_with_loops']}")
    print(f"  Mean loops / note:     {sc['mean_loops']:.2f}")
    print(f"  Mean final F1:         {sc['mean_final_f1']:.4f}")

    if sc["pearson_r_loops_vs_f1"] is not None:
        r_val = sc["pearson_r_loops_vs_f1"]
        print(f"  Pearson r (loops, F1): {r_val:+.4f}")

    ro = sc["refinement_outcomes"]
    if ro["notes_refined"] > 0:
        print(f"\n  Refinement outcomes ({ro['notes_refined']} notes):")
        print(f"    Improved F1:  {ro['improved']}")
        print(f"    Degraded F1:  {ro['degraded']}")
        print(f"    Unchanged:    {ro['unchanged']}")
        if ro["mean_f1_delta"] is not None:
            print(f"    Mean F1 delta: {ro['mean_f1_delta']:+.4f}")

    print("\n" + "=" * 70)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate state-awareness of the clinical workflow graph",
    )
    parser.add_argument(
        "-n", "--num-notes", type=int, default=None,
        help="Limit to N notes (default: all)",
    )
    parser.add_argument(
        "--f1-threshold", type=float, default=0.8,
        help="Relaxed F1 below which refinement is expected (default: 0.8)",
    )
    parser.add_argument(
        "--save", action="store_true",
        help="Save detailed JSON results to data/eval_results/",
    )
    args = parser.parse_args()

    # -- Load gold standard --
    print("Loading gold standard...")
    gold_standard = load_gold_standard()
    gold_lookup: dict[tuple, list[dict]] = {
        (g["subject_id"], g["hadm_id"]): g["medications"]
        for g in gold_standard
    }
    print(f"Loaded {len(gold_standard)} gold standard entries")

    # -- Fetch notes --
    limit_msg = f" (limit={args.num_notes})" if args.num_notes else ""
    print(f"\nFetching discharge notes{limit_msg}...")
    notes = fetch_all_notes(limit=args.num_notes)
    print(f"Fetched {len(notes)} notes")

    # -- Build graph (CLI mode, no checkpointer) --
    print("\nBuilding pipeline (CLI mode, no checkpointer)...")
    graph = build_clinical_workflow(checkpointer=None)

    # -- Evaluate each note --
    note_results: list[dict] = []
    all_routing_decisions: list[dict] = []

    for i, note in enumerate(notes):
        key = (note["subject_id"], note["hadm_id"])
        gold_meds = gold_lookup.get(key, [])

        print(
            f"\n[{i + 1}/{len(notes)}]  subject={note['subject_id']}  "
            f"hadm={note['hadm_id']}  gold_meds={len(gold_meds)}"
        )

        try:
            result = evaluate_note(graph, note, gold_meds, args.f1_threshold)
            path_str = " -> ".join(result["trajectory"]["actual_sequence"])
            sc = result["self_correction"]
            match_label = "MATCH" if result["trajectory"]["exact_match"] else "MISMATCH"

            print(f"  Path:  {path_str}")
            print(f"  Loops: {sc['total_loops']}  |  Final F1: {sc['final_f1']:.4f}"
                  f"  |  Trajectory: {match_label}")

            note_results.append(result)

            # Collect routing decisions (only from notes with gold standard)
            if gold_meds:
                all_routing_decisions.extend(result["routing_decisions"])

        except Exception as e:
            print(f"  ERROR: {e}")
            note_results.append({
                "note_id": note.get("note_id"),
                "subject_id": note["subject_id"],
                "hadm_id": note["hadm_id"],
                "error": str(e),
                "trajectory": {
                    "actual_sequence": [],
                    "gold_sequence": ["triage", "extraction", "grounding", "critic"],
                    "exact_match": False,
                    "sequence_accuracy": 0.0,
                    "transitions": [],
                },
                "routing_decisions": [],
                "self_correction": {
                    "total_loops": 0,
                    "f1_progression": [],
                    "final_f1": 0.0,
                },
                "n_medications_extracted": 0,
                "n_gold_medications": len(gold_meds),
            })

    # -- Aggregates --
    confusion = build_confusion_matrix(all_routing_decisions)
    valid_results = [r for r in note_results if "error" not in r]
    self_correction = compute_self_correction_stats(valid_results)

    # -- Print --
    print_summary(note_results, confusion, self_correction)

    # -- Save --
    if args.save:
        EVAL_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = EVAL_DIR / f"state_awareness_{timestamp}.json"

        save_data = {
            "timestamp": timestamp,
            "config": {
                "f1_threshold": args.f1_threshold,
                "max_revisions": MAX_REVISIONS,
                "n_notes": len(notes),
            },
            "aggregate": {
                "trajectory_accuracy": {
                    "n_notes": len(note_results),
                    "exact_matches": sum(
                        1 for r in note_results
                        if r["trajectory"]["exact_match"]
                    ),
                    "mean_sequence_accuracy": round(
                        sum(r["trajectory"]["sequence_accuracy"]
                            for r in note_results)
                        / max(len(note_results), 1),
                        4,
                    ),
                },
                "confusion_matrix": confusion,
                "self_correction": self_correction,
            },
            "per_note": note_results,
        }

        with open(save_path, "w") as f:
            json.dump(save_data, f, indent=2)
        print(f"\nDetailed results saved to {save_path}")


if __name__ == "__main__":
    main()
