export type AlgorithmProfile = {
  id: string;
  algorithm: string;
  hyperparameters: Record<string, unknown>;
  implemented?: boolean;
  version?: number;
  parent_profile_id?: string;
  content_sha256?: string;
  created_at?: string;
};

export type AlgorithmProfileList = {
  algorithm: string[];
  registry: Array<{
    algorithm: string;
    implemented: boolean;
    hyperparameter_keys: string[];
    observation_roles: string[];
    description: string;
  }>;
  profiles: AlgorithmProfile[];
};

export type ExperimentSpec = {
  id: string;
  project_id: string;
  name: string;
  model_revision_id: string;
  task_revision_id: string;
  backend_id: string;
  algorithm_profile_id: string;
  num_envs: number;
  max_iterations: number;
  save_interval: number;
  seed: number;
};

export type ExperimentRun = {
  id: string;
  experiment_spec_id: string;
  kind: "smoke" | "train";
  status: string;
  parent_run_id: string | null;
  resume_checkpoint_id: string | null;
  spec_snapshot: Record<string, unknown>;
  dependency_versions: Record<string, string>;
  created_by: string;
  created_at: string;
  updated_at: string;
};

export type MetricPoint = {
  iteration?: number;
  reward?: number;
  episode_length?: number;
  fps?: number;
};

export type RunMetrics = {
  run: ExperimentRun;
  metrics: MetricPoint[];
  log_tail: string[];
  resources: {
    cpu?: { load1?: number | null; load5?: number | null; load15?: number | null; cores?: number | null; error?: string | null };
    memory?: { total_kib?: number | null; available_kib?: number | null; error?: string | null };
    gpu?: {
      devices?: Array<{
        index?: number | null;
        name?: string | null;
        temperature_c?: number | null;
        utilization_pct?: number | null;
        memory_used_mib?: number | null;
        memory_total_mib?: number | null;
      }>;
      error?: string | null;
    };
  };
  pause_warning: string | null;
  checkpoints: Array<{
    id: string;
    iteration: number;
    verified_finite: boolean;
  }>;
};

export type CompareResult = {
  runs: Array<Record<string, unknown>>;
  curves: Array<{ run_id: string; metrics: MetricPoint[] }>;
};
