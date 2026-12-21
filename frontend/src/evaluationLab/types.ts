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

export type Evaluation = {
  id: string;
  checkpoint_id: string;
  num_episodes: number;
  seed: number;
  status: "running" | "completed" | "failed";
  summary_metrics: Record<string, number>;
  trajectory_artifact_id: string | null;
  video_artifact_id: string | null;
  created_at: string;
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
};
