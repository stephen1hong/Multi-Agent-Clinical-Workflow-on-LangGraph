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
│   ├── load_mimic_to_sqlite.py    # Load MIMIC-IV data into SQLite
│   └── generate_synthetic_notes.py
├── data/
│   └── mimic_iv.db            # SQLite database (not in git)
├── requirements.txt
├── .env                       # API keys (not in git)
└── .gitignore
```

## Setup

### Prerequisites

- Python 3.10+
- Node.js 18+
- Anthropic API key

### 1. Install Python dependencies

```bash
cd multi-agents-clinical-workflow
pip install -r requirements.txt
```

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
