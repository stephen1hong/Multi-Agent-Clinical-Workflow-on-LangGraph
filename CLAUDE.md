# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

A multi-agent medication extraction pipeline with Human-in-the-Loop (HITL) review. Extracts medications from clinical discharge notes using a LangGraph pipeline of six Claude-powered agents, verifies against a prescriptions database, and pauses for human review before finalizing.

**Pipeline:** START → Triage → Extraction → Grounding → Critic → Human Review [PAUSE] → (Refiner loop or END)

## Commands

### Backend
```bash
python -m uvicorn src.api.main:app --reload --port 8000
```

### Frontend
```bash
cd frontend && npm install   # first time
cd frontend && npm run dev   # dev server at localhost:5173
```

### CLI mode (no human review, fully automated)
```bash
python -m src.graph.builder
```

### SQL agent (standalone, queries MIMIC-IV)
```bash
python -m src.agents.sql_agent "How many patients are in the database?"
```

### Database setup
```bash
python scripts/load_mimic_to_sqlite.py
```

### Install Python deps
```bash
pip install -r requirements.txt
```

## Architecture

**Backend (Python):** FastAPI + LangGraph + Anthropic Claude (claude-sonnet-4-5-20250929)

**Frontend (React/TypeScript/Vite):** Dashboard at `frontend/src/` with component-per-concern pattern.

### Key Backend Modules

- `src/graph/builder.py` — LangGraph StateGraph construction with conditional routing
- `src/graph/nodes.py` — Six agent node functions (triage, extraction, grounding, critic, refiner, human_review); each calls Claude with a specialized system prompt
- `src/graph/state.py` — `ClinicalWorkflowState` TypedDict shared across all nodes
- `src/api/graph_manager.py` — Thread management, pipeline orchestration, in-memory checkpointer (MemorySaver)
- `src/api/routes.py` — REST endpoints: start, resume, state, list runs
- `src/models/medication.py` — `MedicationRelationship` Pydantic model (drug, dosage, route, indication)
- `src/api/schemas.py` — Pydantic request/response models for REST API (StartRunRequest, ResumeRequest, RunStateResponse)
- `src/agents/sql_agent.py` — Standalone Claude tool_use agent for natural-language SQL queries against MIMIC-IV
- `src/db/` — SQLite connection, schema introspection, discharge note queries
- `src/tools/query_engine.py` — Read-only SQL execution tool

### Key Patterns

- **HITL interrupt:** Human review uses LangGraph's `interrupt()` to pause the pipeline; resumed via POST `/api/runs/{thread_id}/resume`
- **Refiner loop:** Critic assigns severity (high/medium/low); high-severity auto-loops back to refiner up to 2 times
- **Thread management:** UUID-based thread_id with config dict pattern `{"configurable": {"thread_id": thread_id}}`
- **LLM responses:** All Claude calls expect JSON output; markdown fences are stripped before parsing
- **Medication validation:** Pydantic model with fallback to "PARSE_ERROR" on validation failure
- **DB access:** Read-only SQLite at `data/mimic_iv.db`; drug matching via case-insensitive substring
- **Frontend proxy:** Vite proxies `/api` to `http://localhost:8000`

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/runs/start` | Start pipeline (optional `subject_id`) |
| GET | `/api/runs/{thread_id}/state` | Get run state |
| POST | `/api/runs/{thread_id}/resume` | Submit decision: `approve`, `modify`, `re-extract` |
| GET | `/api/runs` | List all runs |

### Evaluation

```bash
python scripts/evaluate.py --gold-only              # build gold standard only
python scripts/evaluate.py -n 10 --skip-judge       # quick test, 10 notes
python scripts/evaluate.py --save                    # full eval with judge
python scripts/evaluate.py -n 1 --save              # single note with save
```

### State-Awareness Evaluation

```bash
python scripts/evaluate_state_awareness.py -n 5 --save               # quick test
python scripts/evaluate_state_awareness.py -n 10 --f1-threshold 0.9  # strict threshold
python scripts/evaluate_state_awareness.py --save                     # full eval
```

### Clinical NLP Evaluation

```bash
python scripts/evaluate_clinical_nlp.py -n 5                    # quick, 5 notes
python scripts/evaluate_clinical_nlp.py -n 10 --skip-bert       # skip BERTScore
python scripts/evaluate_clinical_nlp.py --tables discharge,radiology --save
python scripts/evaluate_clinical_nlp.py --save                   # full eval + save
```

Requires extra deps (already in `requirements.txt`): `scispacy`, `medspacy`, `bert-score`, `transformers`, `torch`
and the scispaCy NER model: `pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_ner_bc5cdr_md-0.5.4.tar.gz`

### Evaluation Modules

- `src/eval/gold_standard.py` — Parse ground-truth medications from synthetic notes
- `src/eval/metrics.py` — P/R/F1, field accuracy, grounding metrics
- `src/eval/llm_judge.py` — Claude-based semantic quality scorer
- `src/eval/clinical_nlp.py` — Entity extraction (scispaCy NER), relation extraction (drug-attribute binding), summarization (direct BERTScore via ClinicalBERT + hallucination detection); BERTScore is implemented with raw transformers `AutoModel`/`AutoTokenizer` (not the `bert-score` library) to avoid compatibility issues
- `scripts/evaluate.py` — Batch evaluation CLI runner
- `scripts/evaluate_state_awareness.py` — Trajectory accuracy, self-correction efficiency, handoff confusion matrix
- `scripts/evaluate_clinical_nlp.py` — Clinical NLP evaluation runner (entity/relation/summarization)

## Environment

- Requires `.env` with `ANTHROPIC_API_KEY` (loaded via python-dotenv in nodes.py)
- Python 3.12 recommended (3.14+ is too new for ML/NLP dependencies like torch, transformers, spaCy)
- Node.js 18+
- Database `data/mimic_iv.db` is not in git; generate with `scripts/load_mimic_to_sqlite.py`
- `data/eval_results/` and `data/gold_standard/` are generated by the evaluation scripts and gitignored
- spaCy must be pinned to `>=3.7.4,<3.8` for compatibility with `en_ner_bc5cdr_md-0.5.4`
- No test framework, linting, or CI/CD configured
