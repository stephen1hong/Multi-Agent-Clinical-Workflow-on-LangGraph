export interface Medication {
  drug: string;
  dosage: string;
  route: string;
  indication: string;
}

export interface GroundingResult {
  drug: string;
  dosage: string;
  route: string;
  indication: string;
  found_in_db: boolean;
  db_match: Record<string, string> | null;
}

export interface CriticIssue {
  type: string;
  severity: "high" | "medium" | "low";
  description: string;
  suggestion: string;
}

export interface Triage {
  classification: string;
  reasoning: string;
}

export interface RunState {
  thread_id: string;
  status: "interrupted" | "completed" | "error";
  clinical_note: string | null;
  subject_id: number | null;
  hadm_id: number | null;
  triage: Triage | null;
  medications: Medication[] | null;
  grounding: GroundingResult[] | null;
  critic_result: CriticIssue[] | null;
  revision_count: number;
  human_decision: Record<string, unknown> | null;
  next_nodes: string[];
}

export interface StartRunResponse {
  thread_id: string;
  subject_id: number;
  hadm_id: number | null;
}

export interface RunSummary {
  thread_id: string;
  subject_id: number | null;
  status: string;
}
