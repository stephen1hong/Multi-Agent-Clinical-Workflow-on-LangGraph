import type { CriticIssue } from "../types";

interface Props {
  issues: CriticIssue[];
}

const SEVERITY_CLASS: Record<string, string> = {
  high: "severity-high",
  medium: "severity-medium",
  low: "severity-low",
};

export default function CriticIssues({ issues }: Props) {
  if (!issues.length) {
    return (
      <div className="card critic-card">
        <h3>Critic Issues</h3>
        <p className="no-issues">No issues detected.</p>
      </div>
    );
  }

  return (
    <div className="card critic-card">
      <h3>Critic Issues ({issues.length})</h3>
      <div className="issues-list">
        {issues.map((issue, idx) => (
          <div
            key={idx}
            className={`issue-item ${SEVERITY_CLASS[issue.severity] ?? "severity-low"}`}
          >
            <div className="issue-header">
              <span className={`badge badge-severity ${SEVERITY_CLASS[issue.severity]}`}>
                {issue.severity.toUpperCase()}
              </span>
              <span className="issue-type">{issue.type.replace(/_/g, " ")}</span>
            </div>
            <p className="issue-desc">{issue.description}</p>
            {issue.suggestion && (
              <p className="issue-suggestion">
                <strong>Suggestion:</strong> {issue.suggestion}
              </p>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}
