export type DebugComponentRow = {
  name: string;
  component_type: string;
  values?: number[];
  dim?: number;
  weight?: number | null;
  value?: number;
  weighted?: number;
  actuator_names?: string[];
  triggered?: boolean;
  reason?: string;
};

export type DebugSnapshot = {
  session_id: string;
  task_id: string;
  task_revision_id: string;
  model_id: string;
  model_revision_id: string;
  status: "running" | "terminated" | "stopped" | string;
  step: number;
  sim_time: number;
  max_steps: number;
  commands: DebugComponentRow[];
  observations: DebugComponentRow[];
  observation_dim: number;
  observation_vector: number[];
  actions: DebugComponentRow[];
  rewards: DebugComponentRow[];
  terminations: Array<{
    name: string;
    component_type: string;
    triggered: boolean;
    reason: string;
  }>;
  terminated: boolean;
  stop_reason: string | null;
  non_finite_field: string | null;
};

export type ModelOption = {
  modelId: string;
  modelName: string;
  revisionId: string;
  revisionNumber: number;
};

export const DEBUGGER_ACTIONS = [
  "static_validate",
  "single_env_debug",
  "gpu_smoke",
  "formal_training",
] as const;

export const DISABLED_DEBUGGER_ACTIONS = ["gpu_smoke", "formal_training"] as const;
