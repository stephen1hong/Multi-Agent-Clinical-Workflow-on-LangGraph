import { useState } from "react";
import type { Medication } from "../types";

interface Props {
  onSubmit: (
    action: string,
    modifiedMedications?: Medication[],
    reviewerNotes?: string
  ) => void;
  editedMedications: Medication[];
}

export default function ReviewControls({ onSubmit, editedMedications }: Props) {
  const [notes, setNotes] = useState("");

  function handleApprove() {
    onSubmit("approve", undefined, notes);
  }

  function handleModify() {
    onSubmit("modify", editedMedications, notes);
  }

  function handleReExtract() {
    onSubmit("re-extract", undefined, notes);
  }

  return (
    <div className="card review-controls-card">
      <h3>Review Decision</h3>

      <div className="notes-section">
        <label htmlFor="reviewer-notes">Reviewer Notes (optional)</label>
        <textarea
          id="reviewer-notes"
          className="notes-textarea"
          value={notes}
          onChange={(e) => setNotes(e.target.value)}
          placeholder="Add any notes about your decision..."
          rows={3}
        />
      </div>

      <div className="action-buttons">
        <button className="btn btn-approve" onClick={handleApprove}>
          Approve
        </button>
        <button className="btn btn-modify" onClick={handleModify}>
          Approve with Modifications
        </button>
        <button className="btn btn-reextract" onClick={handleReExtract}>
          Request Re-extraction
        </button>
      </div>
    </div>
  );
}
