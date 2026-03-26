import type { Medication, GroundingResult } from "../types";

interface Props {
  medications: Medication[];
  grounding: GroundingResult[];
  editable: boolean;
  onChange: (meds: Medication[]) => void;
}

export default function MedicationTable({ medications, grounding, editable, onChange }: Props) {
  function groundingFor(drug: string): GroundingResult | undefined {
    return grounding.find(
      (g) => g.drug.toLowerCase() === drug.toLowerCase()
    );
  }

  function updateRow(idx: number, field: keyof Medication, value: string) {
    const updated = medications.map((r, i) => (i === idx ? { ...r, [field]: value } : r));
    onChange(updated);
  }

  function addRow() {
    onChange([...medications, { drug: "", dosage: "", route: "PO", indication: "" }]);
  }

  function removeRow(idx: number) {
    onChange(medications.filter((_, i) => i !== idx));
  }

  return (
    <div className="card medication-card">
      <h3>Extracted Medications</h3>
      <div className="table-wrapper">
        <table className="med-table">
          <thead>
            <tr>
              <th>Drug</th>
              <th>Dosage</th>
              <th>Route</th>
              <th>Indication</th>
              <th>Grounded</th>
              {editable && <th></th>}
            </tr>
          </thead>
          <tbody>
            {medications.map((med, idx) => {
              const g = groundingFor(med.drug);
              return (
                <tr key={idx}>
                  {(["drug", "dosage", "route", "indication"] as const).map(
                    (field) => (
                      <td key={field}>
                        {editable ? (
                          <input
                            className="cell-input"
                            value={med[field]}
                            onChange={(e) =>
                              updateRow(idx, field, e.target.value)
                            }
                          />
                        ) : (
                          med[field]
                        )}
                      </td>
                    )
                  )}
                  <td>
                    {g ? (
                      <span
                        className={`grounding-icon ${
                          g.found_in_db ? "grounded-yes" : "grounded-no"
                        }`}
                        title={
                          g.found_in_db && g.db_match
                            ? `DB: ${g.db_match.drug} ${g.db_match.dose_val_rx ?? ""} ${g.db_match.dose_unit_rx ?? ""}`
                            : "Not found in prescriptions DB"
                        }
                      >
                        {g.found_in_db ? "\u2713" : "\u2717"}
                      </span>
                    ) : (
                      <span className="grounding-icon grounded-unknown">?</span>
                    )}
                  </td>
                  {editable && (
                    <td>
                      <button
                        className="btn btn-sm btn-danger"
                        onClick={() => removeRow(idx)}
                        title="Remove medication"
                      >
                        \u00d7
                      </button>
                    </td>
                  )}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {editable && (
        <button className="btn btn-sm btn-secondary add-row-btn" onClick={addRow}>
          + Add Medication
        </button>
      )}
    </div>
  );
}
