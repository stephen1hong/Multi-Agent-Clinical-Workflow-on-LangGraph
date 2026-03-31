"""Metrics engine for evaluating medication extraction against gold standard.

Provides precision/recall/F1 at the medication entity level, per-field accuracy
on matched pairs, and grounding coverage/accuracy metrics.
"""

import re
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Brand / generic lookup table (covers common MIMIC-IV demo drugs)
# ---------------------------------------------------------------------------

BRAND_GENERIC_MAP: dict[str, str] = {
    "tylenol": "acetaminophen",
    "advil": "ibuprofen",
    "motrin": "ibuprofen",
    "lasix": "furosemide",
    "lopressor": "metoprolol",
    "toprol": "metoprolol",
    "zofran": "ondansetron",
    "protonix": "pantoprazole",
    "prilosec": "omeprazole",
    "lipitor": "atorvastatin",
    "zocor": "simvastatin",
    "coumadin": "warfarin",
    "lovenox": "enoxaparin",
    "glucophage": "metformin",
    "norvasc": "amlodipine",
    "zestril": "lisinopril",
    "prinivil": "lisinopril",
    "colace": "docusate",
    "senokot": "senna",
    "dilaudid": "hydromorphone",
    "percocet": "oxycodone",
    "ativan": "lorazepam",
    "valium": "diazepam",
    "xanax": "alprazolam",
    "haldol": "haloperidol",
    "benadryl": "diphenhydramine",
    "decadron": "dexamethasone",
    "solu-medrol": "methylprednisolone",
    "ancef": "cefazolin",
    "zosyn": "piperacillin-tazobactam",
    "vancocin": "vancomycin",
    "levaquin": "levofloxacin",
    "cipro": "ciprofloxacin",
    "flagyl": "metronidazole",
    "merrem": "meropenem",
}

# Build reverse map (generic -> brand set) for bidirectional lookup
_GENERIC_TO_BRANDS: dict[str, set[str]] = {}
for _brand, _generic in BRAND_GENERIC_MAP.items():
    _GENERIC_TO_BRANDS.setdefault(_generic, set()).add(_brand)


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------

def normalize_drug_name(name: str) -> str:
    """Lowercase, remove parenthetical brand names, collapse spaces."""
    name = name.lower().strip()
    # Remove parenthetical content: "acetaminophen (Tylenol)" -> "acetaminophen"
    name = re.sub(r"\s*\([^)]*\)", "", name)
    name = re.sub(r"\s+", " ", name)
    return name


def normalize_route(route: str) -> str:
    """Uppercase, take first part of compound routes, map aliases."""
    route = route.upper().strip()
    # Compound routes: PO/NG -> PO
    if "/" in route:
        route = route.split("/")[0]
    # Common aliases
    aliases = {"TD": "TP", "ORAL": "PO", "TOPICAL": "TP", "SUBCUTANEOUS": "SC",
               "INTRAVENOUS": "IV", "INTRAMUSCULAR": "IM", "SUBLINGUAL": "SL",
               "RECTAL": "PR", "INHALATION": "IH"}
    return aliases.get(route, route)


def normalize_dosage(dosage: str) -> str:
    """Lowercase, collapse number-unit spaces, normalize unknown variants."""
    dosage = dosage.lower().strip()
    unknown_variants = {"unknown", "dose unknown", "n/a", "not specified", "none", ""}
    if dosage in unknown_variants:
        return "unknown"
    # Collapse spaces between number and unit: "500 mg" -> "500mg"
    dosage = re.sub(r"(\d)\s+([a-z])", r"\1\2", dosage)
    dosage = re.sub(r"\s+", " ", dosage)
    return dosage


# ---------------------------------------------------------------------------
# Drug matching functions
# ---------------------------------------------------------------------------

def strict_match(extracted: str, gold: str) -> bool:
    """Normalized names must be equal."""
    return normalize_drug_name(extracted) == normalize_drug_name(gold)


def relaxed_match(extracted: str, gold: str) -> bool:
    """Bidirectional substring match + brand/generic equivalence."""
    e = normalize_drug_name(extracted)
    g = normalize_drug_name(gold)

    # Direct substring match (mirrors _find_match in nodes.py)
    if e in g or g in e:
        return True

    # Brand/generic equivalence
    e_generic = BRAND_GENERIC_MAP.get(e, e)
    g_generic = BRAND_GENERIC_MAP.get(g, g)
    if e_generic == g_generic:
        return True

    # Check if one is a brand of the other's generic
    e_brands = _GENERIC_TO_BRANDS.get(e, set())
    g_brands = _GENERIC_TO_BRANDS.get(g, set())
    if g in e_brands or e in g_brands:
        return True

    return False


# ---------------------------------------------------------------------------
# Dataclasses for results
# ---------------------------------------------------------------------------

@dataclass
class EntityMatchResult:
    """Result of greedy entity matching between extracted and gold medications."""
    tp_pairs: list[tuple[dict, dict]] = field(default_factory=list)
    fp: list[dict] = field(default_factory=list)  # Extracted but not in gold
    fn: list[dict] = field(default_factory=list)  # In gold but not extracted


@dataclass
class PrecisionRecallF1:
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int


@dataclass
class FieldAccuracy:
    """Per-field accuracy on true positive pairs."""
    dosage: float
    route: float
    indication: float
    n_pairs: int


@dataclass
class GroundingMetrics:
    """Grounding coverage and accuracy."""
    coverage: float     # Fraction of extracted meds found in DB
    accuracy: float     # Fraction of DB matches that are correct
    n_total: int
    n_found: int
    n_correct: int


@dataclass
class AggregateMetrics:
    """Aggregated metrics across a batch of notes."""
    strict_prf1: PrecisionRecallF1
    relaxed_prf1: PrecisionRecallF1
    field_accuracy: FieldAccuracy
    grounding: GroundingMetrics
    n_notes: int
    n_notes_with_gold: int


# ---------------------------------------------------------------------------
# Core metric functions
# ---------------------------------------------------------------------------

def match_medications(
    extracted: list[dict],
    gold: list[dict],
    match_fn=relaxed_match,
) -> EntityMatchResult:
    """Greedy matching of extracted medications to gold standard.

    For each extracted med, find the best unmatched gold med using match_fn.
    """
    result = EntityMatchResult()
    used_gold = set()

    for ext in extracted:
        matched = False
        for i, g in enumerate(gold):
            if i in used_gold:
                continue
            if match_fn(ext["drug"], g["drug"]):
                result.tp_pairs.append((ext, g))
                used_gold.add(i)
                matched = True
                break
        if not matched:
            result.fp.append(ext)

    for i, g in enumerate(gold):
        if i not in used_gold:
            result.fn.append(g)

    return result


def compute_prf1(match_result: EntityMatchResult) -> PrecisionRecallF1:
    """Compute precision, recall, and F1 from entity match result."""
    tp = len(match_result.tp_pairs)
    fp = len(match_result.fp)
    fn = len(match_result.fn)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
           if (precision + recall) > 0 else 0.0)

    return PrecisionRecallF1(
        precision=precision, recall=recall, f1=f1,
        tp=tp, fp=fp, fn=fn,
    )


def compute_field_accuracy(match_result: EntityMatchResult) -> FieldAccuracy:
    """Compute per-field accuracy on true positive pairs."""
    if not match_result.tp_pairs:
        return FieldAccuracy(dosage=0.0, route=0.0, indication=0.0, n_pairs=0)

    dosage_correct = 0
    route_correct = 0
    indication_correct = 0
    n = len(match_result.tp_pairs)

    for ext, gold in match_result.tp_pairs:
        if normalize_dosage(ext.get("dosage", "unknown")) == normalize_dosage(gold.get("dosage", "unknown")):
            dosage_correct += 1
        if normalize_route(ext.get("route", "unknown")) == normalize_route(gold.get("route", "unknown")):
            route_correct += 1
        # Indication: case-insensitive substring match (more lenient)
        ext_ind = ext.get("indication", "unknown").lower().strip()
        gold_ind = gold.get("indication", "unknown").lower().strip()
        if ext_ind == gold_ind or ext_ind in gold_ind or gold_ind in ext_ind:
            indication_correct += 1

    return FieldAccuracy(
        dosage=dosage_correct / n,
        route=route_correct / n,
        indication=indication_correct / n,
        n_pairs=n,
    )


def compute_grounding_metrics(grounding_results: list[dict]) -> GroundingMetrics:
    """Compute grounding coverage and accuracy from grounding node output."""
    if not grounding_results:
        return GroundingMetrics(coverage=0.0, accuracy=0.0, n_total=0, n_found=0, n_correct=0)

    n_total = len(grounding_results)
    n_found = sum(1 for g in grounding_results if g.get("found_in_db"))
    # Accuracy: of those found, how many have matching drug names
    n_correct = 0
    for g in grounding_results:
        if g.get("found_in_db") and g.get("db_match"):
            if relaxed_match(g["drug"], g["db_match"].get("drug", "")):
                n_correct += 1

    coverage = n_found / n_total if n_total > 0 else 0.0
    accuracy = n_correct / n_found if n_found > 0 else 0.0

    return GroundingMetrics(
        coverage=coverage, accuracy=accuracy,
        n_total=n_total, n_found=n_found, n_correct=n_correct,
    )


def evaluate_single_note(
    extracted: list[dict],
    gold: list[dict],
    grounding: list[dict] | None = None,
) -> dict:
    """Evaluate a single note's extraction against gold standard.

    Returns dict with strict/relaxed P/R/F1, field accuracy, grounding metrics.
    """
    strict_result = match_medications(extracted, gold, match_fn=strict_match)
    relaxed_result = match_medications(extracted, gold, match_fn=relaxed_match)

    result = {
        "strict": _prf1_to_dict(compute_prf1(strict_result)),
        "relaxed": _prf1_to_dict(compute_prf1(relaxed_result)),
        "field_accuracy": _field_acc_to_dict(compute_field_accuracy(relaxed_result)),
        "n_extracted": len(extracted),
        "n_gold": len(gold),
    }

    if grounding is not None:
        result["grounding"] = _grounding_to_dict(compute_grounding_metrics(grounding))

    return result


def evaluate_batch(
    results: list[dict],
    gold_standard: list[dict],
) -> AggregateMetrics:
    """Evaluate a batch of pipeline results against gold standard.

    Args:
        results: list of {subject_id, hadm_id, medications, grounding}
        gold_standard: list of {subject_id, hadm_id, medications}

    Returns AggregateMetrics across all matched notes.
    """
    # Build lookup: (subject_id, hadm_id) -> gold medications
    gold_lookup: dict[tuple, list[dict]] = {}
    for entry in gold_standard:
        key = (entry["subject_id"], entry["hadm_id"])
        gold_lookup[key] = entry["medications"]

    # Aggregate counters
    total_strict_tp = total_strict_fp = total_strict_fn = 0
    total_relaxed_tp = total_relaxed_fp = total_relaxed_fn = 0
    total_dosage = total_route = total_indication = 0
    total_field_pairs = 0
    all_grounding: list[dict] = []
    n_notes = 0
    n_notes_with_gold = 0

    for r in results:
        key = (r["subject_id"], r["hadm_id"])
        gold_meds = gold_lookup.get(key, [])
        extracted = r.get("medications", [])
        grounding = r.get("grounding", [])

        n_notes += 1
        if gold_meds:
            n_notes_with_gold += 1

        # Strict matching
        strict_result = match_medications(extracted, gold_meds, match_fn=strict_match)
        strict_prf1 = compute_prf1(strict_result)
        total_strict_tp += strict_prf1.tp
        total_strict_fp += strict_prf1.fp
        total_strict_fn += strict_prf1.fn

        # Relaxed matching
        relaxed_result = match_medications(extracted, gold_meds, match_fn=relaxed_match)
        relaxed_prf1 = compute_prf1(relaxed_result)
        total_relaxed_tp += relaxed_prf1.tp
        total_relaxed_fp += relaxed_prf1.fp
        total_relaxed_fn += relaxed_prf1.fn

        # Field accuracy on relaxed TP pairs
        field_acc = compute_field_accuracy(relaxed_result)
        if field_acc.n_pairs > 0:
            total_dosage += field_acc.dosage * field_acc.n_pairs
            total_route += field_acc.route * field_acc.n_pairs
            total_indication += field_acc.indication * field_acc.n_pairs
            total_field_pairs += field_acc.n_pairs

        all_grounding.extend(grounding)

    # Compute aggregate P/R/F1
    def _agg_prf1(tp, fp, fn):
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        return PrecisionRecallF1(precision=p, recall=r, f1=f, tp=tp, fp=fp, fn=fn)

    return AggregateMetrics(
        strict_prf1=_agg_prf1(total_strict_tp, total_strict_fp, total_strict_fn),
        relaxed_prf1=_agg_prf1(total_relaxed_tp, total_relaxed_fp, total_relaxed_fn),
        field_accuracy=FieldAccuracy(
            dosage=total_dosage / total_field_pairs if total_field_pairs > 0 else 0.0,
            route=total_route / total_field_pairs if total_field_pairs > 0 else 0.0,
            indication=total_indication / total_field_pairs if total_field_pairs > 0 else 0.0,
            n_pairs=total_field_pairs,
        ),
        grounding=compute_grounding_metrics(all_grounding),
        n_notes=n_notes,
        n_notes_with_gold=n_notes_with_gold,
    )


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------

def _prf1_to_dict(prf1: PrecisionRecallF1) -> dict:
    return {
        "precision": round(prf1.precision, 4),
        "recall": round(prf1.recall, 4),
        "f1": round(prf1.f1, 4),
        "tp": prf1.tp, "fp": prf1.fp, "fn": prf1.fn,
    }


def _field_acc_to_dict(fa: FieldAccuracy) -> dict:
    return {
        "dosage": round(fa.dosage, 4),
        "route": round(fa.route, 4),
        "indication": round(fa.indication, 4),
        "n_pairs": fa.n_pairs,
    }


def _grounding_to_dict(gm: GroundingMetrics) -> dict:
    return {
        "coverage": round(gm.coverage, 4),
        "accuracy": round(gm.accuracy, 4),
        "n_total": gm.n_total,
        "n_found": gm.n_found,
        "n_correct": gm.n_correct,
    }


def aggregate_to_dict(agg: AggregateMetrics) -> dict:
    """Convert AggregateMetrics to a serializable dict."""
    return {
        "strict": _prf1_to_dict(agg.strict_prf1),
        "relaxed": _prf1_to_dict(agg.relaxed_prf1),
        "field_accuracy": _field_acc_to_dict(agg.field_accuracy),
        "grounding": _grounding_to_dict(agg.grounding),
        "n_notes": agg.n_notes,
        "n_notes_with_gold": agg.n_notes_with_gold,
    }
