export type PolicyLifecycleStatus = "unevaluated" | "evaluated" | "sim_accepted" | "exported";

export type Policy = {
  id: string;
  project_id: string;
  name: string;
  checkpoint_id: string;
  experiment_spec_id: string;
  model_revision_id: string;
  task_revision_id: string;
  notes: string;
  created_at: string;
  updated_at: string;
  archived_at: string | null;
};

export type PolicyDownloads = {
  checkpoint_pt: string | null;
  policy_onnx: string | null;
  eval_video: string | null;
  export_bundle: string | null;
  export_pt: string | null;
};

export type PolicyRow = {
  policy: Policy;
  status: PolicyLifecycleStatus;
  experiment_id: string;
  experiment_name: string;
  model_revision_id: string;
  task_revision_id: string;
  task_id: string;
  checkpoint_id: string;
  resume_checkpoint_id: string;
  latest_evaluation_id: string | null;
  evaluation_summary: Record<string, number> | null;
  evaluation_status: string | null;
  downloads: PolicyDownloads;
};

export type PolicyCompare = {
  left: PolicyRow;
  right: PolicyRow;
  source_diff: Record<string, { left: unknown; right: unknown }>;
  evaluation_diff: Record<string, { left: unknown; right: unknown }>;
};

export type CheckpointOption = {
  checkpoint: { id: string; iteration: number };
  experiment_name: string;
  model_revision_id: string;
  task_revision_id: string;
};
