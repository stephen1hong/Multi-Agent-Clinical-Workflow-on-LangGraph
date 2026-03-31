"""Clinical NLP evaluation suite for the MIMIC-IV demo dataset.

Components
----------
1. **EntityEvaluator**  — scispaCy NER → P / R / F1 for Medication, Condition,
   Procedure labels, scored against prescriptions + diagnoses_icd gold tables.
2. **RelationEvaluator** — Drug→Dosage / Drug→Route attribute-binding accuracy
   using NER + regex extraction vs the ``prescriptions`` table.
3. **SummarizationEvaluator** — BERTScore (ClinicalBERT) and entity-level
   hallucination detection (flags entities in a summary not present in source).

Data is loaded from the mimic-iv-demo schema: ``discharge`` and ``radiology``
tables (source notes) and ``prescriptions`` / ``diagnoses_icd`` (gold labels).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.db.connection import get_connection


# ═══════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════

# scispaCy en_ner_bc5cdr_md labels → our evaluation categories
SCISPACY_LABEL_MAP: dict[str, str] = {
    "CHEMICAL": "Medication",
    "DISEASE": "Condition",
}

# Rule-based procedure patterns (no pre-trained clinical procedure NER exists)
PROCEDURE_PATTERNS: list[str] = [
    r"\b(?:laparoscop\w+|thoracotomy|craniotomy|appendectomy|cholecystectomy)\b",
    r"\b(?:colonoscopy|endoscopy|bronchoscopy|cystoscopy|arthroscopy)\b",
    r"\b(?:catheteriz\w+|intubat\w+|ventilat\w+|tracheostomy)\b",
    r"\b(?:transfusion|dialysis|plasmapheresis)\b",
    r"\b(?:biopsy|aspiration|drainage|debridement)\b",
    r"\b(?:angioplasty|stent(?:ing)?|bypass\s+graft)\b",
    r"\b(?:CABG|ERCP|EGD|PCI|TAVR|TURP)\b",
    r"\b(?:surgery|surgical\s+repair|operative\s+procedure)\b",
]
_PROCEDURE_RE = re.compile("|".join(PROCEDURE_PATTERNS), re.IGNORECASE)

# Dosage: "500 mg", "4.5g", "5000 units"
DOSAGE_RE = re.compile(
    r"\b(\d+(?:[.,]\d+)?)\s*"
    r"(mg|mcg|µg|g|ml|mL|units?|meq|mmol|%|tablets?|caps?)\b",
    re.IGNORECASE,
)

KNOWN_ROUTES = {
    "PO", "IV", "SC", "IM", "IH", "TP", "PR", "SL", "NEB", "NG",
    "ORAL", "TD", "PO/NG", "IJ", "IN", "OU", "OS", "OD",
    "TOPICAL", "SUBCUTANEOUS", "INTRAVENOUS", "INTRAMUSCULAR",
    "SUBLINGUAL", "RECTAL", "INHALATION", "NEBULIZER",
}


# ═══════════════════════════════════════════════════════════════════════════
# Text helpers
# ═══════════════════════════════════════════════════════════════════════════

def _normalize(text: str) -> str:
    """Lowercase, strip, drop parentheticals, collapse whitespace."""
    text = text.lower().strip()
    text = re.sub(r"\s*\([^)]*\)", "", text)
    return re.sub(r"\s+", " ", text)


def _fuzzy_match(a: str, b: str) -> bool:
    """Bidirectional case-insensitive substring match."""
    na, nb = _normalize(a), _normalize(b)
    if not na or not nb:
        return False
    return na in nb or nb in na


def _closest_by_position(anchor: int, candidates: list[dict]) -> str:
    """Return ``text`` of the candidate whose ``start`` is closest to *anchor*."""
    if not candidates:
        return "unknown"
    return min(candidates, key=lambda c: abs(c["start"] - anchor))["text"]


# ═══════════════════════════════════════════════════════════════════════════
# Generic P / R / F1  (greedy set-matching with fuzzy match)
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class PRF1:
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int


def compute_set_prf1(
    predicted: list[str],
    gold: list[str],
    match_fn=_fuzzy_match,
) -> PRF1:
    """Greedy bipartite P/R/F1 over two string lists."""
    used: set[int] = set()
    tp = 0
    for p in predicted:
        for i, g in enumerate(gold):
            if i not in used and match_fn(p, g):
                tp += 1
                used.add(i)
                break
    fp = len(predicted) - tp
    fn = len(gold) - len(used)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return PRF1(round(prec, 4), round(rec, 4), round(f1, 4), tp, fp, fn)


# ═══════════════════════════════════════════════════════════════════════════
# Gold-standard builders  (from MIMIC-IV structured tables)
# ═══════════════════════════════════════════════════════════════════════════

def gold_medications(subject_id: int, hadm_id: int | None) -> list[str]:
    """Unique drug names from ``prescriptions``."""
    conn = get_connection()
    try:
        if hadm_id is not None:
            rows = conn.execute(
                "SELECT DISTINCT drug FROM prescriptions "
                "WHERE subject_id = ? AND hadm_id = ?",
                (subject_id, hadm_id),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT DISTINCT drug FROM prescriptions "
                "WHERE subject_id = ?",
                (subject_id,),
            ).fetchall()
        return [r["drug"] for r in rows]
    finally:
        conn.close()


def gold_conditions(subject_id: int, hadm_id: int | None) -> list[str]:
    """Diagnosis long_titles from ``diagnoses_icd`` + ``d_icd_diagnoses``."""
    conn = get_connection()
    try:
        if hadm_id is not None:
            rows = conn.execute(
                "SELECT DISTINCT dd.long_title "
                "FROM diagnoses_icd d "
                "JOIN d_icd_diagnoses dd "
                "  ON d.icd_code = dd.icd_code "
                "  AND d.icd_version = dd.icd_version "
                "WHERE d.subject_id = ? AND d.hadm_id = ?",
                (subject_id, hadm_id),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT DISTINCT dd.long_title "
                "FROM diagnoses_icd d "
                "JOIN d_icd_diagnoses dd "
                "  ON d.icd_code = dd.icd_code "
                "  AND d.icd_version = dd.icd_version "
                "WHERE d.subject_id = ?",
                (subject_id,),
            ).fetchall()
        return [r["long_title"] for r in rows if r["long_title"]]
    finally:
        conn.close()


def gold_drug_bindings(subject_id: int, hadm_id: int | None) -> list[dict]:
    """Drug → (dosage, route) from ``prescriptions`` (deduplicated by drug)."""
    conn = get_connection()
    try:
        if hadm_id is not None:
            rows = conn.execute(
                "SELECT drug, dose_val_rx, dose_unit_rx, route "
                "FROM prescriptions "
                "WHERE subject_id = ? AND hadm_id = ?",
                (subject_id, hadm_id),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT drug, dose_val_rx, dose_unit_rx, route "
                "FROM prescriptions WHERE subject_id = ?",
                (subject_id,),
            ).fetchall()
        out: list[dict] = []
        seen: set[str] = set()
        for r in rows:
            key = r["drug"].lower()
            if key in seen:
                continue
            seen.add(key)
            dose = (
                f"{r['dose_val_rx']} {r['dose_unit_rx']}".strip()
                if r["dose_val_rx"] else "unknown"
            )
            out.append({
                "drug": r["drug"],
                "dosage": dose,
                "route": r["route"] or "unknown",
            })
        return out
    finally:
        conn.close()


# ═══════════════════════════════════════════════════════════════════════════
# 1. Entity Extraction Evaluator
# ═══════════════════════════════════════════════════════════════════════════

class EntityEvaluator:
    """scispaCy NER → P/R/F1 for Medication, Condition, Procedure.

    Uses ``en_ner_bc5cdr_md`` (CHEMICAL → Medication, DISEASE → Condition)
    plus rule-based keyword patterns for Procedure.  Gold standard is built
    from the ``prescriptions`` and ``diagnoses_icd`` tables.
    """

    def __init__(self, model_name: str = "en_ner_bc5cdr_md"):
        import spacy
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            raise RuntimeError(
                f"scispaCy model '{model_name}' not installed.  Run:\n"
                f"  pip install scispacy\n"
                f"  pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/"
                f"releases/v0.5.4/{model_name}-0.5.4.tar.gz"
            )

    def extract(self, text: str) -> dict[str, list[str]]:
        """Return ``{Medication: [...], Condition: [...], Procedure: [...]}``."""
        doc = self.nlp(text)
        buckets: dict[str, set[str]] = {
            "Medication": set(), "Condition": set(), "Procedure": set(),
        }
        for ent in doc.ents:
            cat = SCISPACY_LABEL_MAP.get(ent.label_)
            if cat:
                normed = _normalize(ent.text)
                if len(normed) > 1:
                    buckets[cat].add(normed)

        for m in _PROCEDURE_RE.finditer(text):
            buckets["Procedure"].add(_normalize(m.group(0)))

        return {k: sorted(v) for k, v in buckets.items()}

    def evaluate_note(
        self, text: str, subject_id: int, hadm_id: int | None,
    ) -> dict[str, dict]:
        """Extract entities from *text* and score against MIMIC gold tables."""
        predicted = self.extract(text)
        gold = {
            "Medication": [_normalize(d) for d in gold_medications(subject_id, hadm_id)],
            "Condition":  [_normalize(d) for d in gold_conditions(subject_id, hadm_id)],
            "Procedure":  [],  # no procedures table in MIMIC-IV demo
        }
        out: dict[str, dict] = {}
        for etype in ("Medication", "Condition", "Procedure"):
            prf = compute_set_prf1(predicted[etype], gold[etype])
            out[etype] = {
                "precision": prf.precision, "recall": prf.recall, "f1": prf.f1,
                "tp": prf.tp, "fp": prf.fp, "fn": prf.fn,
                "n_predicted": len(predicted[etype]),
                "n_gold": len(gold[etype]),
            }
        return out


# ═══════════════════════════════════════════════════════════════════════════
# 2. Relation Extraction Evaluator
# ═══════════════════════════════════════════════════════════════════════════

class RelationEvaluator:
    """Drug→Dosage / Drug→Route attribute-binding accuracy.

    Extracts bindings from free text (NER for drug + regex for dosage/route,
    bound by sentence-level proximity) then checks each binding against the
    ``prescriptions`` table.
    """

    def __init__(self, nlp):
        self.nlp = nlp

    def extract_bindings(self, text: str) -> list[dict]:
        """Return ``[{drug, dosage, route}, ...]`` from clinical text."""
        doc = self.nlp(text)
        bindings: list[dict] = []
        seen: set[str] = set()

        for sent in doc.sents:
            sent_text = sent.text
            sent_offset = sent.start_char

            drugs = [
                {"text": _normalize(ent.text),
                 "start": ent.start_char - sent_offset}
                for ent in sent.ents
                if ent.label_ == "CHEMICAL" and _normalize(ent.text) not in seen
            ]
            if not drugs:
                continue

            dosages = [
                {"text": m.group(0).strip(), "start": m.start()}
                for m in DOSAGE_RE.finditer(sent_text)
            ]
            routes: list[dict] = []
            for tok in sent_text.split():
                clean = tok.upper().rstrip(".,;:()")
                if clean in KNOWN_ROUTES:
                    idx = sent_text.find(tok)
                    routes.append({"text": clean, "start": idx})

            for drug in drugs:
                seen.add(drug["text"])
                bindings.append({
                    "drug": drug["text"],
                    "dosage": _closest_by_position(drug["start"], dosages)
                              if dosages else "unknown",
                    "route":  _closest_by_position(drug["start"], routes)
                              if routes else "unknown",
                })
        return bindings

    def evaluate_note(
        self, text: str, subject_id: int, hadm_id: int | None,
    ) -> dict:
        """Score predicted drug→attribute bindings against prescriptions."""
        predicted = self.extract_bindings(text)
        gold = gold_drug_bindings(subject_id, hadm_id)

        if not gold:
            return self._empty_result(len(predicted))

        dose_ok = dose_n = route_ok = route_n = 0
        used: set[int] = set()

        for pred in predicted:
            for i, g in enumerate(gold):
                if i in used:
                    continue
                if not _fuzzy_match(pred["drug"], g["drug"]):
                    continue
                used.add(i)
                # dosage check
                if g["dosage"] != "unknown":
                    dose_n += 1
                    gd, pd = _normalize(g["dosage"]), _normalize(pred["dosage"])
                    if gd == pd or gd in pd or pd in gd:
                        dose_ok += 1
                # route check
                if g["route"] != "unknown":
                    route_n += 1
                    if pred["route"].upper() == g["route"].upper():
                        route_ok += 1
                break

        return {
            "drug_dosage": {
                "accuracy": round(dose_ok / dose_n, 4) if dose_n else None,
                "correct": dose_ok, "evaluated": dose_n,
            },
            "drug_route": {
                "accuracy": round(route_ok / route_n, 4) if route_n else None,
                "correct": route_ok, "evaluated": route_n,
            },
            "n_predicted": len(predicted),
            "n_gold": len(gold),
            "n_matched": len(used),
        }

    @staticmethod
    def _empty_result(n_predicted: int) -> dict:
        return {
            "drug_dosage": {"accuracy": None, "correct": 0, "evaluated": 0},
            "drug_route":  {"accuracy": None, "correct": 0, "evaluated": 0},
            "n_predicted": n_predicted, "n_gold": 0, "n_matched": 0,
        }


# ═══════════════════════════════════════════════════════════════════════════
# 3. Summarization Evaluator
# ═══════════════════════════════════════════════════════════════════════════

class SummarizationEvaluator:
    """BERTScore (ClinicalBERT) and entity-level hallucination detection.

    Hallucination detection extracts entities from a candidate summary via
    NER and flags any entity that cannot be fuzzy-matched to the source
    clinical text (the ``discharge`` / ``radiology`` note or structured DB
    records — the MIMIC-IV equivalent of ``note_events``).
    """

    def __init__(
        self,
        bert_model: str = "emilyalsentzer/Bio_ClinicalBERT",
    ):
        self.bert_model = bert_model
        self._nlp = None  # lazy scispaCy for hallucination NER

    # ── BERTScore ──────────────────────────────────────────────────────

    def compute_bertscore(
        self,
        candidates: list[str],
        references: list[str],
    ) -> dict:
        """BERTScore P/R/F1 using ClinicalBERT embeddings.

        Computed directly via transformers (avoids bert-score library
        compatibility issues with newer tokenizer backends).

        *candidates* and *references* are parallel lists of equal length.
        """
        import torch
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self.bert_model)
        model = AutoModel.from_pretrained(self.bert_model)
        model.eval()

        precisions, recalls, f1s = [], [], []

        with torch.no_grad():
            for cand, ref in zip(candidates, references):
                cand_emb = self._embed(cand, tokenizer, model)
                ref_emb = self._embed(ref, tokenizer, model)

                # cosine similarity matrix  [cand_tokens x ref_tokens]
                cand_norm = cand_emb / cand_emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                ref_norm = ref_emb / ref_emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                sim = cand_norm @ ref_norm.T

                # BERTScore: greedy max-cosine matching
                p = sim.max(dim=1).values.mean().item()   # for each cand token, best ref match
                r = sim.max(dim=0).values.mean().item()   # for each ref token, best cand match
                f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

                precisions.append(round(p, 4))
                recalls.append(round(r, 4))
                f1s.append(round(f, 4))

        return {
            "precision": round(sum(precisions) / len(precisions), 4) if precisions else 0.0,
            "recall":    round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
            "f1":        round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
            "per_note": [
                {"precision": p, "recall": r, "f1": f}
                for p, r, f in zip(precisions, recalls, f1s)
            ],
        }

    @staticmethod
    def _embed(text: str, tokenizer, model):
        """Tokenize and return last-hidden-state embeddings (no [CLS]/[SEP])."""
        import torch
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        out = model(**enc).last_hidden_state.squeeze(0)  # [seq_len, hidden]
        # Strip [CLS] (index 0) and [SEP] (last token)
        return out[1:-1] if out.size(0) > 2 else out

    # ── Hallucination detection ────────────────────────────────────────

    def detect_hallucinations(
        self,
        summary_text: str,
        source_text: str,
        nlp=None,
    ) -> list[dict]:
        """Flag NER entities in *summary_text* absent from *source_text*.

        Each flagged entity is a dict with ``entity``, ``label``, ``grounded``.
        """
        nlp = nlp or self._get_nlp()

        summary_ents = {
            (_normalize(e.text), SCISPACY_LABEL_MAP.get(e.label_, e.label_))
            for e in nlp(summary_text).ents
            if len(_normalize(e.text)) > 1
        }

        source_ents = {_normalize(e.text) for e in nlp(source_text).ents}
        source_lower = source_text.lower()

        flags: list[dict] = []
        for normed, label in sorted(summary_ents):
            in_ner = any(_fuzzy_match(normed, se) for se in source_ents)
            in_raw = normed in source_lower
            if not (in_ner or in_raw):
                flags.append({
                    "entity": normed,
                    "label": label,
                    "grounded": False,
                })
        return flags

    def _get_nlp(self):
        if self._nlp is None:
            import spacy
            self._nlp = spacy.load("en_ner_bc5cdr_md")
        return self._nlp


# ═══════════════════════════════════════════════════════════════════════════
# Data loaders
# ═══════════════════════════════════════════════════════════════════════════

def _table_exists(name: str) -> bool:
    conn = get_connection()
    try:
        return conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (name,),
        ).fetchone() is not None
    finally:
        conn.close()


def load_notes(table: str = "discharge", limit: int | None = None) -> list[dict]:
    """Load notes from a MIMIC-IV note table (``discharge`` or ``radiology``).

    Returns ``[{note_id, subject_id, hadm_id, text}, ...]`` or ``[]`` if the
    table does not exist.
    """
    if not _table_exists(table):
        return []
    conn = get_connection()
    try:
        q = f"SELECT note_id, subject_id, hadm_id, text FROM [{table}] ORDER BY note_id"
        if limit:
            q += f" LIMIT {limit}"
        return [dict(r) for r in conn.execute(q).fetchall()]
    finally:
        conn.close()


def extract_medication_section(note_text: str) -> str:
    """Pull the MEDICATIONS ON DISCHARGE section out of a discharge note."""
    start = note_text.find("MEDICATIONS ON DISCHARGE:")
    if start == -1:
        return ""
    start += len("MEDICATIONS ON DISCHARGE:")
    end = note_text.find("\nHOSPITAL COURSE:", start)
    return note_text[start:end].strip() if end != -1 else note_text[start:].strip()


# ═══════════════════════════════════════════════════════════════════════════
# Aggregation helpers
# ═══════════════════════════════════════════════════════════════════════════

def aggregate_entity_metrics(per_note: list[dict]) -> dict:
    """Micro-average entity P/R/F1 across notes, per entity type."""
    totals: dict[str, dict[str, int]] = {}
    for note in per_note:
        for etype, m in note.items():
            if etype not in totals:
                totals[etype] = {"tp": 0, "fp": 0, "fn": 0}
            totals[etype]["tp"] += m["tp"]
            totals[etype]["fp"] += m["fp"]
            totals[etype]["fn"] += m["fn"]

    out: dict[str, dict] = {}
    for etype, c in totals.items():
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        out[etype] = {
            "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "tp": tp, "fp": fp, "fn": fn,
        }
    return out


def aggregate_relation_metrics(per_note: list[dict]) -> dict:
    """Aggregate drug→attribute binding accuracy across notes."""
    dose_ok = dose_n = route_ok = route_n = 0
    pred_total = gold_total = matched_total = 0

    for r in per_note:
        dd, dr = r["drug_dosage"], r["drug_route"]
        dose_ok += dd["correct"]
        dose_n += dd["evaluated"]
        route_ok += dr["correct"]
        route_n += dr["evaluated"]
        pred_total += r["n_predicted"]
        gold_total += r["n_gold"]
        matched_total += r["n_matched"]

    return {
        "drug_dosage": {
            "accuracy": round(dose_ok / dose_n, 4) if dose_n else None,
            "correct": dose_ok, "evaluated": dose_n,
        },
        "drug_route": {
            "accuracy": round(route_ok / route_n, 4) if route_n else None,
            "correct": route_ok, "evaluated": route_n,
        },
        "total_predicted": pred_total,
        "total_gold": gold_total,
        "total_matched": matched_total,
    }
