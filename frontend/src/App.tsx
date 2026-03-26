import { useState } from "react";
import type { RunState, Medication } from "./types";
import { startRun, getRunState, resumeRun } from "./api";
import Dashboard from "./components/Dashboard";

export default function App() {
  const [state, setState] = useState<RunState | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleStart() {
    setLoading(true);
    setError(null);
    try {
      const run = await startRun();
      const runState = await getRunState(run.thread_id);
      setState(runState);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Failed to start run");
    } finally {
      setLoading(false);
    }
  }

  async function handleResume(
    action: string,
    modifiedMedications?: Medication[],
    reviewerNotes?: string
  ) {
    if (!state) return;
    setLoading(true);
    setError(null);
    try {
      const newState = await resumeRun(
        state.thread_id,
        action,
        modifiedMedications,
        reviewerNotes
      );
      setState(newState);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Failed to resume run");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app">
      <header className="app-header">
        <h1>Clinical HITL Dashboard</h1>
        <p className="subtitle">
          Multi-Agent Medication Extraction &middot; Human-in-the-Loop Review
        </p>
      </header>

      {!state && !loading && (
        <div className="start-screen">
          <p>
            Start a new run to pick a random patient, extract medications via
            the multi-agent pipeline, and review results before finalizing.
          </p>
          <button className="btn btn-primary btn-lg" onClick={handleStart}>
            Start New Run
          </button>
        </div>
      )}

      {loading && (
        <div className="loading">
          <div className="spinner" />
          <p>
            {state
              ? "Resuming pipeline..."
              : "Running pipeline (Triage \u2192 Extraction \u2192 Grounding \u2192 Critic)..."}
          </p>
          <p className="loading-hint">This may take 15\u201330 seconds for LLM calls.</p>
        </div>
      )}

      {error && (
        <div className="error-banner">
          <strong>Error:</strong> {error}
          <button className="btn btn-sm" onClick={() => setError(null)}>
            Dismiss
          </button>
        </div>
      )}

      {state && !loading && (
        <Dashboard
          state={state}
          onResume={handleResume}
          onNewRun={() => {
            setState(null);
            handleStart();
          }}
        />
      )}
    </div>
  );
}
