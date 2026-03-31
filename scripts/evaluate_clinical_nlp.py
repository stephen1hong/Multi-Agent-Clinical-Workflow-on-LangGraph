"""Evaluate a clinical NLP pipeline over MIMIC-IV demo discharge / radiology notes.

Runs three evaluation components and prints a consolidated report:

1. **Entity Extraction** — scispaCy NER P/R/F1 for Medication, Condition, Procedure
2. **Relation Extraction** — Drug→Dosage and Drug→Route binding accuracy
3. **Summarization** — BERTScore (ClinicalBERT) + entity-level hallucination detection

Usage:
    python scripts/evaluate_clinical_nlp.py -n 5                   # quick, 5 notes
    python scripts/evaluate_clinical_nlp.py -n 10 --skip-bert      # skip BERTScore
    python scripts/evaluate_clinical_nlp.py --tables discharge,radiology --save
    python scripts/evaluate_clinical_nlp.py --save                  # full eval + save
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.clinical_nlp import (
    EntityEvaluator,
    RelationEvaluator,
    SummarizationEvaluator,
    aggregate_entity_metrics,
    aggregate_relation_metrics,
    extract_medication_section,
    load_notes,
)

EVAL_DIR = PROJECT_ROOT / "data" / "eval_results"


# ───────────────────────────────────────────────────────────────────────────
# Pretty-print
# ───────────────────────────────────────────────────────────────────────────

def print_summary(
    entity_agg: dict,
    relation_agg: dict,
    bert_result: dict | None,
    hallucination_summary: dict | None,
    n_notes: int,
) -> None:
    print("\n" + "=" * 70)
    print("CLINICAL NLP EVALUATION SUMMARY")
    print("=" * 70)

    # — Entity Extraction —
    print(f"\n--- Entity Extraction  (micro-avg, {n_notes} notes) ---")
    print(f"  {'Label':14s} {'Precision':>10s} {'Recall':>10s} {'F1':>10s}   (TP / FP / FN)")
    for etype in ("Medication", "Condition", "Procedure"):
        m = entity_agg.get(etype, {})
        if not m:
            print(f"  {etype:14s}       —          —          —   (no gold standard)")
            continue
        print(
            f"  {etype:14s} {m['precision']:10.4f} {m['recall']:10.4f} "
            f"{m['f1']:10.4f}   ({m['tp']} / {m['fp']} / {m['fn']})"
        )

    # — Relation Extraction —
    print(f"\n--- Relation Extraction  ({n_notes} notes) ---")
    dd = relation_agg["drug_dosage"]
    dr = relation_agg["drug_route"]
    if dd["evaluated"]:
        print(f"  Drug→Dosage accuracy:  {dd['accuracy']:.4f}  "
              f"({dd['correct']}/{dd['evaluated']} correct)")
    else:
        print("  Drug→Dosage accuracy:  — (no evaluable pairs)")
    if dr["evaluated"]:
        print(f"  Drug→Route  accuracy:  {dr['accuracy']:.4f}  "
              f"({dr['correct']}/{dr['evaluated']} correct)")
    else:
        print("  Drug→Route  accuracy:  — (no evaluable pairs)")
    print(f"  Matched drugs:         {relation_agg['total_matched']} / "
          f"{relation_agg['total_predicted']} predicted, "
          f"{relation_agg['total_gold']} gold")

    # — Summarization —
    if bert_result:
        print(f"\n--- Summarization: BERTScore (ClinicalBERT) ---")
        print(f"  Precision: {bert_result['precision']:.4f}")
        print(f"  Recall:    {bert_result['recall']:.4f}")
        print(f"  F1:        {bert_result['f1']:.4f}")

    if hallucination_summary:
        hs = hallucination_summary
        print(f"\n--- Hallucination Detection ---")
        print(f"  Notes with hallucinations: "
              f"{hs['notes_with_hallucinations']}/{hs['notes_evaluated']}")
        print(f"  Total flagged entities:    {hs['total_flagged']}")
        if hs["sample_flags"]:
            print(f"  Sample flags:")
            for f in hs["sample_flags"][:5]:
                print(f"    [{f['label']}]  \"{f['entity']}\"  "
                      f"(note {f['note_id']})")

    print("\n" + "=" * 70)


# ───────────────────────────────────────────────────────────────────────────
# Main
# ───────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Clinical NLP evaluation over MIMIC-IV demo notes",
    )
    ap.add_argument(
        "-n", "--num-notes", type=int, default=None,
        help="Limit to N notes per table (default: all)",
    )
    ap.add_argument(
        "--tables", type=str, default="discharge",
        help="Comma-separated note tables to evaluate (default: discharge)",
    )
    ap.add_argument(
        "--ner-model", type=str, default="en_ner_bc5cdr_md",
        help="scispaCy NER model name (default: en_ner_bc5cdr_md)",
    )
    ap.add_argument(
        "--skip-bert", action="store_true",
        help="Skip BERTScore evaluation (saves RAM and time)",
    )
    ap.add_argument(
        "--skip-hallucination", action="store_true",
        help="Skip hallucination detection",
    )
    ap.add_argument(
        "--save", action="store_true",
        help="Save detailed JSON results to data/eval_results/",
    )
    args = ap.parse_args()

    tables = [t.strip() for t in args.tables.split(",")]

    # ── Load notes ─────────────────────────────────────────────────────
    all_notes: list[dict] = []
    for table in tables:
        notes = load_notes(table, limit=args.num_notes)
        if not notes:
            print(f"Table '{table}' not found or empty — skipping.")
            continue
        for n in notes:
            n["_source_table"] = table
        all_notes.extend(notes)
        print(f"Loaded {len(notes)} notes from '{table}'")

    if not all_notes:
        print("No notes found.  Is the database set up?  "
              "Run:  python scripts/load_mimic_to_sqlite.py")
        sys.exit(1)

    print(f"\nTotal notes to evaluate: {len(all_notes)}")

    # ── Initialise evaluators ──────────────────────────────────────────
    print(f"\nLoading scispaCy model '{args.ner_model}'...")
    entity_eval = EntityEvaluator(model_name=args.ner_model)
    relation_eval = RelationEvaluator(nlp=entity_eval.nlp)

    summ_eval: SummarizationEvaluator | None = None
    if not (args.skip_bert and args.skip_hallucination):
        summ_eval = SummarizationEvaluator()

    # ── Per-note evaluation ────────────────────────────────────────────
    entity_per_note: list[dict] = []
    relation_per_note: list[dict] = []
    bert_candidates: list[str] = []
    bert_references: list[str] = []
    hallucination_flags: list[dict] = []
    per_note_detail: list[dict] = []

    for i, note in enumerate(all_notes):
        sid = note["subject_id"]
        hadm = note["hadm_id"]
        text = note["text"]
        print(
            f"  [{i + 1}/{len(all_notes)}]  "
            f"note={note['note_id']}  subject={sid}  hadm={hadm}",
            end="",
        )

        # — Entity Extraction —
        ent_result = entity_eval.evaluate_note(text, sid, hadm)
        entity_per_note.append(ent_result)

        # — Relation Extraction —
        rel_result = relation_eval.evaluate_note(text, sid, hadm)
        relation_per_note.append(rel_result)

        med_f1 = ent_result["Medication"]["f1"]
        n_match = rel_result["n_matched"]
        print(f"  |  Med-F1={med_f1:.2f}  Bindings={n_match}")

        # — Summarization prep —
        med_section = extract_medication_section(text)
        if med_section:
            bert_candidates.append(med_section)
            # Reference: gold medications from DB formatted as text
            from src.eval.clinical_nlp import gold_medications
            gold_meds = gold_medications(sid, hadm)
            bert_references.append(
                "; ".join(gold_meds) if gold_meds else med_section
            )

        # — Hallucination detection (per note) —
        if summ_eval and not args.skip_hallucination and med_section:
            flags = summ_eval.detect_hallucinations(
                med_section, text, nlp=entity_eval.nlp,
            )
            for f in flags:
                f["note_id"] = note["note_id"]
            hallucination_flags.extend(flags)

        per_note_detail.append({
            "note_id": note["note_id"],
            "subject_id": sid,
            "hadm_id": hadm,
            "source_table": note.get("_source_table"),
            "entity_extraction": ent_result,
            "relation_extraction": rel_result,
        })

    # ── Aggregate ──────────────────────────────────────────────────────
    entity_agg = aggregate_entity_metrics(entity_per_note)
    relation_agg = aggregate_relation_metrics(relation_per_note)

    # — BERTScore —
    bert_result: dict | None = None
    if summ_eval and not args.skip_bert and bert_candidates:
        print(f"\nComputing BERTScore over {len(bert_candidates)} notes "
              f"(model: {summ_eval.bert_model})...")
        bert_result = summ_eval.compute_bertscore(bert_candidates, bert_references)

    # — Hallucination summary —
    hallucination_summary: dict | None = None
    if hallucination_flags or (not args.skip_hallucination):
        notes_with = len({f["note_id"] for f in hallucination_flags})
        hallucination_summary = {
            "notes_evaluated": len(all_notes),
            "notes_with_hallucinations": notes_with,
            "total_flagged": len(hallucination_flags),
            "sample_flags": hallucination_flags[:10],
        }

    # ── Print ──────────────────────────────────────────────────────────
    print_summary(
        entity_agg, relation_agg, bert_result,
        hallucination_summary, len(all_notes),
    )

    # ── Save ───────────────────────────────────────────────────────────
    if args.save:
        EVAL_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = EVAL_DIR / f"clinical_nlp_{ts}.json"

        payload = {
            "timestamp": ts,
            "config": {
                "tables": tables,
                "ner_model": args.ner_model,
                "n_notes": len(all_notes),
            },
            "aggregate": {
                "entity_extraction": entity_agg,
                "relation_extraction": relation_agg,
            },
            "per_note": per_note_detail,
        }
        if bert_result:
            payload["aggregate"]["bertscore"] = bert_result
        if hallucination_summary:
            payload["aggregate"]["hallucination"] = hallucination_summary
            payload["hallucination_flags"] = hallucination_flags

        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nDetailed results saved to {path}")


if __name__ == "__main__":
    main()
