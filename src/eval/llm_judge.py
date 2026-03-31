"""LLM-as-Judge for semantic evaluation of medication extraction.

Uses Claude to score extraction quality on dimensions that string matching
cannot capture (e.g., brand vs generic equivalence, semantic indication matching).
"""

import json

from src.graph.nodes import _get_client, _parse_json_response, MODEL


JUDGE_SYSTEM = """\
You are an expert clinical pharmacist evaluating the quality of automated
medication extraction from clinical discharge notes.

You will receive:
1. The original clinical note
2. The extracted medications (from the pipeline)
3. The gold-standard medications (ground truth)

Score the extraction on three dimensions (1-5 each):

**Completeness** (1-5): Are all medications from the note captured?
  5 = all medications present
  3 = most present, 1-2 missing
  1 = many medications missing

**Correctness** (1-5): Are the extracted fields (drug, dosage, route, indication) accurate?
  5 = all fields correct for all medications
  3 = most fields correct, some minor errors
  1 = many errors in drug names, dosages, routes, or indications

**Hallucination** (1-5): Are there fabricated medications not in the note?
  5 = no hallucinated medications
  3 = 1-2 questionable entries
  1 = multiple fabricated medications

Also list any semantic equivalences you notice (e.g., brand name used instead of
generic, equivalent dosage forms, synonymous indications).

Respond with JSON only:
{
  "completeness": <1-5>,
  "correctness": <1-5>,
  "hallucination": <1-5>,
  "overall": <float, average of the three>,
  "equivalences": ["<description>", ...],
  "reasoning": "<brief explanation>"
}
"""


def judge_single_note(
    clinical_note: str,
    extracted_meds: list[dict],
    gold_meds: list[dict],
) -> dict:
    """Score a single note's extraction using Claude as judge.

    Returns dict with completeness, correctness, hallucination, overall scores.
    """
    client = _get_client()

    user_content = (
        f"=== Clinical Note ===\n{clinical_note}\n\n"
        f"=== Extracted Medications (Pipeline Output) ===\n"
        f"{json.dumps(extracted_meds, indent=2)}\n\n"
        f"=== Gold Standard Medications (Ground Truth) ===\n"
        f"{json.dumps(gold_meds, indent=2)}"
    )

    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=JUDGE_SYSTEM,
        messages=[{"role": "user", "content": user_content}],
    )

    try:
        result = _parse_json_response(response.content[0].text)
        # Ensure overall is the average
        scores = [result.get("completeness", 0), result.get("correctness", 0),
                  result.get("hallucination", 0)]
        result["overall"] = round(sum(scores) / len(scores), 2)
        return result
    except (json.JSONDecodeError, KeyError, IndexError) as e:
        return {
            "completeness": 0,
            "correctness": 0,
            "hallucination": 0,
            "overall": 0,
            "equivalences": [],
            "reasoning": f"Failed to parse judge response: {e}",
            "error": True,
        }


def judge_batch(
    results: list[dict],
    gold_standard: list[dict],
    notes_map: dict[tuple, str],
) -> list[dict]:
    """Run LLM judge on a batch of results.

    Args:
        results: list of {subject_id, hadm_id, medications, ...}
        gold_standard: list of {subject_id, hadm_id, medications}
        notes_map: {(subject_id, hadm_id): note_text}

    Returns list of judge result dicts.
    """
    # Build gold lookup
    gold_lookup: dict[tuple, list[dict]] = {}
    for entry in gold_standard:
        key = (entry["subject_id"], entry["hadm_id"])
        gold_lookup[key] = entry["medications"]

    judge_results = []
    for i, r in enumerate(results):
        key = (r["subject_id"], r["hadm_id"])
        gold_meds = gold_lookup.get(key, [])
        note_text = notes_map.get(key, "")
        extracted = r.get("medications", [])

        print(f"  Judging note {i + 1}/{len(results)} "
              f"(subject={r['subject_id']}, hadm={r['hadm_id']})...")

        try:
            score = judge_single_note(note_text, extracted, gold_meds)
            score["subject_id"] = r["subject_id"]
            score["hadm_id"] = r["hadm_id"]
            judge_results.append(score)
        except Exception as e:
            print(f"    Judge error: {e}")
            judge_results.append({
                "subject_id": r["subject_id"],
                "hadm_id": r["hadm_id"],
                "completeness": 0, "correctness": 0,
                "hallucination": 0, "overall": 0,
                "equivalences": [],
                "reasoning": f"Judge call failed: {e}",
                "error": True,
            })

    return judge_results


def aggregate_judge_scores(judge_results: list[dict]) -> dict:
    """Aggregate judge scores across a batch.

    Returns dict with mean scores and per-dimension breakdown.
    """
    valid = [r for r in judge_results if not r.get("error")]
    if not valid:
        return {
            "mean_completeness": 0.0,
            "mean_correctness": 0.0,
            "mean_hallucination": 0.0,
            "mean_overall": 0.0,
            "n_judged": 0,
            "n_errors": len(judge_results),
        }

    n = len(valid)
    return {
        "mean_completeness": round(sum(r["completeness"] for r in valid) / n, 2),
        "mean_correctness": round(sum(r["correctness"] for r in valid) / n, 2),
        "mean_hallucination": round(sum(r["hallucination"] for r in valid) / n, 2),
        "mean_overall": round(sum(r["overall"] for r in valid) / n, 2),
        "n_judged": n,
        "n_errors": len(judge_results) - n,
    }
