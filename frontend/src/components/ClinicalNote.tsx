interface Props {
  note: string | null;
}

export default function ClinicalNote({ note }: Props) {
  if (!note) return null;

  return (
    <div className="card clinical-note-card">
      <h3>Clinical Note</h3>
      <pre className="clinical-note-text">{note}</pre>
    </div>
  );
}
