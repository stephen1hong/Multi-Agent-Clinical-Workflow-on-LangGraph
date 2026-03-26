import type { StartRunResponse, RunState, RunSummary, Medication } from "./types";

const BASE = "/api";

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${url}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `Request failed: ${res.status}`);
  }
  return res.json();
}

export function startRun(subjectId?: number, hadmId?: number): Promise<StartRunResponse> {
  return request("/runs/start", {
    method: "POST",
    body: JSON.stringify({
      subject_id: subjectId ?? null,
      hadm_id: hadmId ?? null,
    }),
  });
}

export function getRunState(threadId: string): Promise<RunState> {
  return request(`/runs/${threadId}/state`);
}

export function resumeRun(
  threadId: string,
  action: string,
  modifiedMedications?: Medication[],
  reviewerNotes?: string
): Promise<RunState> {
  return request(`/runs/${threadId}/resume`, {
    method: "POST",
    body: JSON.stringify({
      action,
      modified_medications: modifiedMedications ?? null,
      reviewer_notes: reviewerNotes ?? "",
    }),
  });
}

export function listRuns(): Promise<RunSummary[]> {
  return request("/runs");
}
