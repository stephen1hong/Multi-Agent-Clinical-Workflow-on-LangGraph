import { useState, useEffect } from "react";
import type { RunState, Medication } from "../types";
import ClinicalNote from "./ClinicalNote";
import TriageCard from "./TriageCard";
import MedicationTable from "./MedicationTable";
import CriticIssues from "./CriticIssues";
import ReviewControls from "./ReviewControls";

interface Props {
  state: RunState;
  onResume: (
    action: string,
    modifiedMedications?: Medication[],
    reviewerNotes?: string
  ) => void;
  onNewRun: () => void;
}

export default function Dashboard({ state, onResume, onNewRun }: Props) {
  const isInterrupted = state.status === "interrupted";
  const isCompleted = state.status === "completed";

  const [editedMeds, setEditedMeds] = useState<Medication[]>(state.medications ?? []);

  useEffect(() => {
    setEditedMeds(state.medications ?? []);
  }, [state.medications]);

  return (
    <div className="dashboard">
      {isCompleted && (
        <div className="completed-banner">
          <span>Run completed.</span>
          {state.human_decision && (
            <span className="decision-tag">
              Decision: <strong>{state.human_decision.action as string}</strong>
            </span>
          )}
          <button className="btn btn-primary btn-sm" onClick={onNewRun}>
            Start New Run
          </button>
        </div>
      )}

      <div className="dashboard-grid">
        <div className="left-panel">
          <TriageCard triage={state.triage} />
          <div className="patient-info">
            <span>Subject: <strong>{state.subject_id}</strong></span>
            {state.hadm_id && (
              <span>Admission: <strong>{state.hadm_id}</strong></span>
            )}
            <span>Revision: <strong>{state.revision_count}</strong></span>
          </div>
          <ClinicalNote note={state.clinical_note} />
        </div>

        <div className="right-panel">
          <MedicationTable
            medications={editedMeds}
            grounding={state.grounding ?? []}
            editable={isInterrupted}
            onChange={setEditedMeds}
          />
          <CriticIssues issues={state.critic_result ?? []} />
          {isInterrupted && (
            <ReviewControls
              onSubmit={onResume}
              editedMedications={editedMeds}
            />
          )}
        </div>
      </div>
    </div>
  );
}
