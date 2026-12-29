export type Checkpoint = {
  id: string;
  run_id: string;
  iteration: number;
  artifact_id: string;
  metrics_snapshot: Record<string, number>;
  verified_finite: boolean;
  created_at: string;
};

export type CheckpointRow = {
  checkpoint: Checkpoint;
  run_id: string;
  experiment_id: string;
  experiment_name: string;
  task_revision_id: string;
  model_id?: string;
  model_revision_id: string;
};

export type TwistOverride = {
  preset: string;
  vx: number;
  vy: number;
  wz: number;
};

export type TwistOverrideInput =
  | { preset: "straight" | "turn_in_place" }
  | { vx: number; vy: number; wz: number };

export type Evaluation = {
  id: string;
  checkpoint_id: string | null;
  policy_artifact_id?: string | null;
  protocol_id?: string | null;
  num_episodes: number;
  seed: number;
  status: "running" | "completed" | "failed" | "interrupted";
  resumed_from_evaluation_id?: string;
  summary_metrics: Record<string, number | string> & { twist_override?: TwistOverride };
  protocol_result?: {
    protocol_id: string;
    target: { kind: string; id: string };
    status: string;
    cells: Array<{ seed: number; scene_id: string; metrics: Record<string, number> }>;
    aggregates: Record<string, number>;
    pass?: Record<string, boolean> | null;
  } | null;
  trajectory_artifact_id: string | null;
  video_artifact_id: string | null;
  forensics_artifact_id?: string | null;
  created_at: string;
};

export type EvaluationProtocol = {
  id: string;
  project_id: string;
  name: string;
  model_revision_id: string;
  task_revision_id: string;
  seeds: number[];
  scenes: Array<{ scene_id: string; scene: Record<string, unknown>; inherit_task_scene?: boolean }>;
  num_episodes: number;
  max_steps: number;
  metrics: Array<Record<string, unknown>>;
  regression_thresholds: Record<string, number>;
  pass_criteria?: Array<Record<string, unknown>> | null;
  twist_override?: TwistOverride | null;
  content_sha256: string;
  created_at: string;
};

export type ProtocolRegression = {
  protocol_id: string;
  left_evaluation_id: string;
  right_evaluation_id: string;
  comparable: boolean;
  reason: string | null;
  items: Array<{
    metric_id: string;
    left: number;
    right: number;
    delta: number;
    threshold: number;
    exceeded: boolean;
  }>;
};

export type EvaluationDetail = {
  evaluation: Evaluation;
  live_frame?: {
    step: number;
    episode: number;
    reward: number;
    terminations: number;
    body_names: string[];
    body_pos: number[][];
    body_quat: number[][];
  } | null;
  live_status: string | null;
  trajectory_url: string | null;
  video_url: string | null;
  forensics_url?: string | null;
};

export type PolicyExport = {
  id: string;
  checkpoint_id: string;
  status: "running" | "completed" | "failed";
  error: string | null;
  max_abs_error: number | null;
  bundle_artifact_id: string | null;
  onnx_artifact_id: string | null;
  created_at: string;
};

export type TrajectoryFrame = {
  joint_pos: number[];
  joint_vel: number[];
  imu: number[];
  reward: number;
  body_pos?: number[][];
  body_quat?: number[][];
  twist?: number[];
  head_pose?: number[];
  body_pose?: number[];
};
