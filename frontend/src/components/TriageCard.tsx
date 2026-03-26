interface Props {
  triage: { classification: string; reasoning: string } | null;
}

const BADGE_COLORS: Record<string, string> = {
  Surgical: "badge-blue",
  Medical: "badge-green",
  ICU: "badge-red",
};

export default function TriageCard({ triage }: Props) {
  if (!triage) return null;

  const badgeClass = BADGE_COLORS[triage.classification] ?? "badge-gray";

  return (
    <div className="card triage-card">
      <h3>Triage Classification</h3>
      <span className={`badge ${badgeClass}`}>{triage.classification}</span>
      <p className="triage-reasoning">{triage.reasoning}</p>
    </div>
  );
}
