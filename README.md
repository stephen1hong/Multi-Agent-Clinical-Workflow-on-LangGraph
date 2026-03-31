# Clinical HITL Dashboard

Multi-agent medication extraction pipeline with Human-in-the-Loop (HITL) review, built on LangGraph and Claude.

## Overview

This system extracts medications from clinical discharge notes using a multi-agent pipeline, verifies them against a prescriptions database, and provides a human review step before finalizing results.

### Pipeline Architecture

```
START → Triage → Extraction → Grounding → Critic → Human Review [PAUSE]
                                  ↑                       |
                                  +--- Refiner <----------+ (re-extract)
                                                          +-→ END (approve/modify)
```

| Agent | Role |
|-------|------|
| **Triage** | Classifies the encounter as Surgical, Medical, or ICU |
| **Extraction** | Extracts medications from the clinical note as structured JSON (drug, dosage, route, indication) |
| **Grounding** | Matches each extracted medication against the `prescriptions` DB table |
| **Critic** | Compares extraction + grounding against the original note, flags discrepancies (high/medium/low severity) |
| **Refiner** | Re-extracts medications using critic feedback (auto-loops up to 2 times for high-severity issues) |
| **Human Review** | Pauses the pipeline for human approval, modification, or re-extraction |

### Output: Medication Relationship Triplets

```
[Drug] --dose-->       [dosage value]
[Drug] --route-->      [route value]
[Drug] --indication--> [clinical reason]
```

## Tech Stack

- **Backend**: Python, FastAPI, LangGraph, Anthropic Claude API
- **Frontend**: React, TypeScript, Vite
- **Database**: SQLite (MIMIC-IV discharge notes + prescriptions)
- **LLM**: Claude Sonnet (`claude-sonnet-4-5-20250929`)
- **Clinical NLP**: scispaCy, medspaCy, ClinicalBERT (via Hugging Face Transformers)

## Project Structure

```
multi-agents-clinical-workflow/
├── src/
│   ├── api/
│   │   ├── main.py            # FastAPI app
│   │   ├── routes.py          # API endpoints
│   │   ├── schemas.py         # Pydantic request/response models
│   │   └── graph_manager.py   # Pipeline orchestration, thread management
│   ├── graph/
│   │   ├── builder.py         # LangGraph StateGraph construction
│   │   ├── nodes.py           # Agent node functions (triage, extraction, etc.)
│   │   └── state.py           # Shared state definitions
│   ├── models/
│   │   └── medication.py      # Medication Pydantic model
│   ├── db/
│   │   ├── connection.py      # SQLite connection
│   │   ├── schema.py          # DB schema
│   │   └── notes.py           # Discharge note queries
│   ├── agents/
│   │   └── sql_agent.py       # Natural-language SQL query agent
│   ├── eval/
│   │   ├── gold_standard.py   # Parse ground-truth meds from synthetic notes
│   │   ├── metrics.py         # P/R/F1, field accuracy, grounding metrics
│   │   ├── llm_judge.py       # Claude-based semantic quality scorer
│   │   └── clinical_nlp.py    # Entity, Relation, Summarization evaluators
│   └── tools/
│       └── query_engine.py    # SQL query tools
├── frontend/
│   ├── src/
│   │   ├── App.tsx            # Main app component
│   │   ├── api.ts             # API client
│   │   ├── types.ts           # TypeScript interfaces
│   │   ├── components/
│   │   │   ├── Dashboard.tsx
│   │   │   ├── ClinicalNote.tsx
│   │   │   ├── TriageCard.tsx
│   │   │   ├── MedicationTable.tsx
│   │   │   ├── CriticIssues.tsx
│   │   │   └── ReviewControls.tsx
│   │   └── styles/
│   │       └── index.css
│   └── index.html
├── scripts/
│   ├── load_mimic_to_sqlite.py       # Load MIMIC-IV data into SQLite
│   ├── generate_synthetic_notes.py   # Generate synthetic discharge notes
│   ├── evaluate.py                   # Pipeline evaluation (P/R/F1 + LLM judge)
│   ├── evaluate_state_awareness.py   # Graph trajectory & self-correction eval
│   └── evaluate_clinical_nlp.py      # Clinical NLP eval (NER, relations, BERTScore)
├── data/
│   └── mimic_iv.db            # SQLite database (not in git)
├── requirements.txt
├── .env                       # API keys (not in git)
└── .gitignore
```

## Setup

### Prerequisites

- Python 3.12 recommended (3.14+ is too new for ML/NLP dependencies)
- Node.js 18+
- Anthropic API key

### 1. Install Python dependencies

```bash
cd multi-agents-clinical-workflow
pip install -r requirements.txt
```

For the clinical NLP evaluation suite, also install the scispaCy NER model:

```bash
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_ner_bc5cdr_md-0.5.4.tar.gz
```

> **Note:** If you encounter a spaCy config error with the NER model, pin spaCy: `pip install "spacy>=3.7.4,<3.8" --force-reinstall`

### 2. Configure environment

Create a `.env` file in the project root:

```
ANTHROPIC_API_KEY=sk-ant-...
```

### 3. Load the database

```bash
python scripts/load_mimic_to_sqlite.py
```

### 4. Install frontend dependencies

```bash
cd frontend
npm install
```

## Running

### Option A: Dashboard (HITL mode)

Start the backend and frontend in **two separate terminals**:

**Terminal 1 — Backend:**
```bash
cd multi-agents-clinical-workflow
python -m uvicorn src.api.main:app --reload --port 8000
```

**Terminal 2 — Frontend:**
```bash
cd multi-agents-clinical-workflow/frontend
npm run dev
```

Open `http://localhost:5173` in your browser and click **"Start New Run"**.

### Option B: CLI (fully automated)

```bash
cd multi-agents-clinical-workflow
python -m src.graph.builder
```

Runs the pipeline without human review, auto-refines on high-severity issues, and prints results to the terminal.

### Option C: API (curl)

**Random patient:**
```bash
curl -X POST http://localhost:8000/api/runs/start \
  -H "Content-Type: application/json" \
  -d "{}"
```

**Specific patient:**
```bash
curl -X POST http://localhost:8000/api/runs/start \
  -H "Content-Type: application/json" \
  -d "{\"subject_id\": 10006580}"
```

**Get run state:**
```bash
curl http://localhost:8000/api/runs/<thread_id>/state
```

**Resume with decision:**
```bash
curl -X POST http://localhost:8000/api/runs/<thread_id>/resume \
  -H "Content-Type: application/json" \
  -d "{\"action\": \"approve\"}"
```

Actions: `approve`, `modify`, `re-extract`

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/runs/start` | Start a new pipeline run (random or specific patient) |
| `GET` | `/api/runs/{thread_id}/state` | Get full state of a run |
| `POST` | `/api/runs/{thread_id}/resume` | Submit human decision and resume |
| `GET` | `/api/runs` | List all active/completed runs |

## Evaluation

Three evaluation scripts cover different aspects of the system.

### Pipeline Evaluation (`scripts/evaluate.py`)

Evaluates the multi-agent extraction pipeline end-to-end: P/R/F1 for medication extraction, field-level accuracy (dosage, route, indication), grounding metrics, and optional Claude-based semantic quality scoring.

```bash
python scripts/evaluate.py --gold-only              # build gold standard only
python scripts/evaluate.py -n 10 --skip-judge       # quick test, 10 notes
python scripts/evaluate.py --save                    # full eval with LLM judge
```

### State-Awareness Evaluation (`scripts/evaluate_state_awareness.py`)

Evaluates the LangGraph agent routing: trajectory accuracy (predicted vs gold node sequence), self-correction efficiency (retry loops vs F1 improvement), confusion matrix of expected vs actual agent handoffs.

```bash
python scripts/evaluate_state_awareness.py -n 5             # quick, 5 notes
python scripts/evaluate_state_awareness.py --save            # full eval + save JSON
python scripts/evaluate_state_awareness.py --threshold 0.7   # custom F1 threshold
```

### Clinical NLP Evaluation (`scripts/evaluate_clinical_nlp.py`)

Evaluates clinical NLP capabilities using MIMIC-IV demo data with three components:

| Component | What it measures | Method |
|-----------|-----------------|--------|
| **Entity Extraction** | Medication, Condition, Procedure P/R/F1 | scispaCy NER (`en_ner_bc5cdr_md`) vs prescriptions/diagnoses DB |
| **Relation Extraction** | Drug→Dosage and Drug→Route binding accuracy | Regex + proximity binding vs prescriptions DB |
| **Summarization** | BERTScore (ClinicalBERT) + hallucination detection | Token-level cosine similarity + NER entity grounding |

```bash
python scripts/evaluate_clinical_nlp.py -n 5                    # quick, 5 notes
python scripts/evaluate_clinical_nlp.py -n 10 --skip-bert       # skip BERTScore (saves RAM)
python scripts/evaluate_clinical_nlp.py --tables discharge --save
python scripts/evaluate_clinical_nlp.py --skip-hallucination     # skip hallucination check
```

All evaluation results can be saved to `data/eval_results/` (gitignored) with the `--save` flag.
