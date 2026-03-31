"""Batch evaluation runner for the clinical medication extraction pipeline.

Runs the LangGraph pipeline in CLI mode (no checkpointer, no human review)
against all discharge notes and evaluates extraction quality against a
gold standard parsed from the synthetic notes.

Usage:
    python scripts/evaluate.py --gold-only              # build gold standard only
    python scripts/evaluate.py -n 10 --skip-judge       # quick test, 10 notes
    python scripts/evaluate.py --save                    # full eval with judge
    python scripts/evaluate.py -n 1 --save               # single note with save
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.db.connection import get_connection
from src.eval.gold_standard import build_gold_standard_all, load_gold_standard
from src.eval.metrics import (
    aggregate_to_dict,
    evaluate_batch,
    evaluate_single_note,
)
from src.graph.builder import build_clinical_workflow

EVAL_DIR = PROJECT_ROOT / "data" / "eval_results"


def fetch_all_notes(limit: int | None = None) -> list[dict]:
    """Fetch discharge notes from the database.

    Returns list of {subject_id, hadm_id, note_id, text}.
    """
    conn = get_connection()
    try:
        query = "SELECT note_id, subject_id, hadm_id, text FROM discharge ORDER BY note_id"
        if limit:
            query += f" LIMIT {limit}"
        rows = conn.execute(query).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def run_pipeline_single(graph, note: dict) -> dict:
    """Run the pipeline on a single note and return results.

    Returns {subject_id, hadm_id, medications, grounding, triage, critic_result}.
    """
    initial_state = {
        "clinical_note": note["text"],
        "subject_id": note["subject_id"],
        "hadm_id": note["hadm_id"],
        "note_id": note["note_id"],
    }

    result = graph.invoke(initial_state)

    return {
        "subject_id": note["subject_id"],
        "hadm_id": note["hadm_id"],
        "note_id": note["note_id"],
        "medications": result.get("medications", []),
        "grounding": result.get("grounding", []),
        "triage": result.get("triage", {}),
        "critic_result": result.get("critic_result", []),
        "revision_count": result.get("revision_count", 0),
    }


def print_summary(agg_metrics: dict, judge_agg: dict | None = None) -> None:
    """Print a formatted summary of evaluation results."""
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    print(f"\nNotes evaluated: {agg_metrics['n_notes']}")
    print(f"Notes with gold standard: {agg_metrics['n_notes_with_gold']}")

    print("\n--- Entity-Level Metrics ---")
    print(f"  {'':20s} {'Precision':>10s} {'Recall':>10s} {'F1':>10s}  (TP/FP/FN)")
    s = agg_metrics["strict"]
    r = agg_metrics["relaxed"]
    print(f"  {'Strict match':20s} {s['precision']:10.4f} {s['recall']:10.4f} {s['f1']:10.4f}"
          f"  ({s['tp']}/{s['fp']}/{s['fn']})")
    print(f"  {'Relaxed match':20s} {r['precision']:10.4f} {r['recall']:10.4f} {r['f1']:10.4f}"
          f"  ({r['tp']}/{r['fp']}/{r['fn']})")

    fa = agg_metrics["field_accuracy"]
    print(f"\n--- Field Accuracy (on {fa['n_pairs']} matched pairs) ---")
    print(f"  Dosage:     {fa['dosage']:.4f}")
    print(f"  Route:      {fa['route']:.4f}")
    print(f"  Indication: {fa['indication']:.4f}")

    g = agg_metrics["grounding"]
    print(f"\n--- Grounding Metrics ---")
    print(f"  Coverage:   {g['coverage']:.4f}  ({g['n_found']}/{g['n_total']} found in DB)")
    print(f"  Accuracy:   {g['accuracy']:.4f}  ({g['n_correct']}/{g['n_found']} correct matches)")

    if judge_agg:
        print(f"\n--- LLM Judge Scores (1-5 scale, {judge_agg['n_judged']} notes) ---")
        print(f"  Completeness:  {judge_agg['mean_completeness']:.2f}")
        print(f"  Correctness:   {judge_agg['mean_correctness']:.2f}")
        print(f"  Hallucination: {judge_agg['mean_hallucination']:.2f}")
        print(f"  Overall:       {judge_agg['mean_overall']:.2f}")
        if judge_agg["n_errors"] > 0:
            print(f"  Errors:        {judge_agg['n_errors']}")

    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the clinical medication extraction pipeline"
    )
    parser.add_argument(
        "-n", "--num-notes", type=int, default=None,
        help="Limit to N notes (default: all)",
    )
    parser.add_argument(
        "--skip-judge", action="store_true",
        help="Skip LLM judge evaluation (saves API costs)",
    )
    parser.add_argument(
        "--save", action="store_true",
        help="Save detailed results to data/eval_results/",
    )
    parser.add_argument(
        "--build-gold", action="store_true",
        help="Rebuild gold standard before evaluation",
    )
    parser.add_argument(
        "--gold-only", action="store_true",
        help="Only build gold standard, don't run pipeline",
    )
    args = parser.parse_args()

    # Step 1: Build/load gold standard
    if args.build_gold or args.gold_only:
        print("Building gold standard...")
        gold_standard = build_gold_standard_all(save=True)
        # Print medication count stats
        med_counts = [len(g["medications"]) for g in gold_standard]
        with_meds = sum(1 for c in med_counts if c > 0)
        total_meds = sum(med_counts)
        print(f"\nGold standard stats:")
        print(f"  Total notes:        {len(gold_standard)}")
        print(f"  Notes with meds:    {with_meds}")
        print(f"  Total medications:  {total_meds}")
        print(f"  Avg meds/note:      {total_meds / with_meds:.1f}" if with_meds else "")
        if args.gold_only:
            return
    else:
        print("Loading gold standard...")
        gold_standard = load_gold_standard()
        print(f"Loaded {len(gold_standard)} gold standard entries")

    # Step 2: Fetch notes
    print(f"\nFetching discharge notes{f' (limit={args.num_notes})' if args.num_notes else ''}...")
    notes = fetch_all_notes(limit=args.num_notes)
    print(f"Fetched {len(notes)} notes")

    # Step 3: Run pipeline on each note
    print("\nBuilding pipeline (CLI mode, no checkpointer)...")
    graph = build_clinical_workflow(checkpointer=None)

    pipeline_results = []
    for i, note in enumerate(notes):
        print(f"\nProcessing note {i + 1}/{len(notes)} "
              f"(subject={note['subject_id']}, hadm={note['hadm_id']})...")
        try:
            result = run_pipeline_single(graph, note)
            n_meds = len(result["medications"])
            n_grounded = sum(1 for g in result["grounding"] if g.get("found_in_db"))
            print(f"  Extracted {n_meds} medications, {n_grounded} grounded, "
                  f"{result['revision_count']} revisions")
            pipeline_results.append(result)
        except Exception as e:
            print(f"  ERROR: {e}")
            # Failed note: empty medications so all gold meds become FN
            pipeline_results.append({
                "subject_id": note["subject_id"],
                "hadm_id": note["hadm_id"],
                "note_id": note["note_id"],
                "medications": [],
                "grounding": [],
                "triage": {},
                "critic_result": [],
                "revision_count": 0,
                "error": str(e),
            })

    # Step 4: Compute metrics
    print("\nComputing metrics...")
    agg = evaluate_batch(pipeline_results, gold_standard)
    agg_dict = aggregate_to_dict(agg)

    # Step 5: Optional LLM judge
    judge_agg = None
    if not args.skip_judge:
        print("\nRunning LLM judge...")
        from src.eval.llm_judge import aggregate_judge_scores, judge_batch

        notes_map = {(n["subject_id"], n["hadm_id"]): n["text"] for n in notes}
        judge_results = judge_batch(pipeline_results, gold_standard, notes_map)
        judge_agg = aggregate_judge_scores(judge_results)
    else:
        judge_results = None

    # Step 6: Print summary
    print_summary(agg_dict, judge_agg)

    # Step 7: Optional save
    if args.save:
        EVAL_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = EVAL_DIR / f"eval_{timestamp}.json"

        save_data = {
            "timestamp": timestamp,
            "n_notes": len(notes),
            "aggregate_metrics": agg_dict,
            "per_note_results": [],
        }

        if judge_agg:
            save_data["judge_aggregate"] = judge_agg
        if judge_results:
            save_data["judge_per_note"] = judge_results

        # Per-note detailed results
        gold_lookup = {
            (g["subject_id"], g["hadm_id"]): g["medications"]
            for g in gold_standard
        }
        for r in pipeline_results:
            key = (r["subject_id"], r["hadm_id"])
            gold_meds = gold_lookup.get(key, [])
            note_metrics = evaluate_single_note(
                r.get("medications", []),
                gold_meds,
                r.get("grounding"),
            )
            save_data["per_note_results"].append({
                "subject_id": r["subject_id"],
                "hadm_id": r["hadm_id"],
                "note_id": r.get("note_id"),
                "n_extracted": len(r.get("medications", [])),
                "n_gold": len(gold_meds),
                "metrics": note_metrics,
                "medications": r.get("medications", []),
                "error": r.get("error"),
            })

        with open(save_path, "w") as f:
            json.dump(save_data, f, indent=2)
        print(f"\nDetailed results saved to {save_path}")


if __name__ == "__main__":
    main()
