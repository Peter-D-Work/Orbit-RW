export type ActorKind = "gui" | "cli" | "mcp";

export type ActivityTargetKind =
  | "project"
  | "model"
  | "task"
  | "experiment"
  | "run"
  | "evaluation"
  | "policy"
  | "unknown";

export type ActivityTarget = {
  kind: ActivityTargetKind;
  project_id: string | null;
  project_name: string | null;
  model_id: string | null;
  model_name: string | null;
  model_revision_id: string | null;
  task_id: string | null;
  task_name: string | null;
  task_revision_id: string | null;
  experiment_id: string | null;
  experiment_name: string | null;
  run_id: string | null;
  run_status: string | null;
  label: string | null;
  href: string | null;
};

export type ActivityItem = {
  id: string;
  actor: ActorKind;
  tool: string;
  request_hash: string;
  diff_summary: Record<string, unknown>;
  status: string;
  failure_reason: string | null;
  created_at: string;
  target: ActivityTarget;
};

export type ApprovalItem = {
  run_id: string;
  experiment_spec_id: string;
  experiment_name: string;
  project_id: string | null;
  project_name: string | null;
  model_id: string | null;
  model_name: string | null;
  model_revision_id: string | null;
  task_id: string | null;
  task_name: string | null;
  task_revision_id: string | null;
  href: string | null;
  run_status: string;
  approval_status: string;
  approval_token: string | null;
  created_by: ActorKind;
  kind: string;
  num_envs: number | null;
  max_iterations: number | null;
  reason: string | null;
  diff_summary: Record<string, unknown>;
  decided_by: ActorKind | null;
  decided_at: string | null;
  rejection_reason: string | null;
  created_at: string;
  updated_at: string;
};

export type AgentStreamEvent = {
  seq: number;
  type: string;
  timestamp: string;
  payload: Record<string, unknown>;
};
