import type { AlgorithmProfileList, CompareResult, ExperimentRun, ExperimentSpec, RunMetrics } from "./types";

export function trainingStudioHref(projectId: string, taskId: string, revisionId: string) {
  return `/projects/${projectId}/tasks/${taskId}/revisions/${revisionId}/training`;
}

async function readError(response: Response, fallback: string): Promise<string> {
  try {
    const payload = (await response.json()) as { error?: { message?: string } };
    if (payload.error?.message) return payload.error.message;
  } catch {
    /* ignore */
  }
  return `${fallback} (${response.status})`;
}

export type DistillationTeacherOption = {
  id: string;
  name: string;
  frozen: boolean;
  observation_contract?: { policy_id?: string; declared_dimension?: number };
};

export async function listTeachers(projectId: string): Promise<DistillationTeacherOption[]> {
  const response = await fetch(`/api/v1/projects/${projectId}/teachers`);
  if (!response.ok) throw new Error(await readError(response, "Failed to list teachers"));
  const payload = (await response.json()) as unknown;
  if (!Array.isArray(payload)) throw new Error("Failed to list teachers");
  return payload as DistillationTeacherOption[];
}

export async function listAlgorithmProfiles(): Promise<AlgorithmProfileList> {
  const response = await fetch("/api/v1/algorithm-profiles");
  if (!response.ok) throw new Error(await readError(response, "Failed to list algorithm profiles"));
  const payload = (await response.json()) as Partial<AlgorithmProfileList> | null;
  return {
    algorithm: Array.isArray(payload?.algorithm) ? payload.algorithm : [],
    registry: Array.isArray(payload?.registry) ? payload.registry : [],
    profiles: Array.isArray(payload?.profiles) ? payload.profiles : [],
  };
}

export async function listExperiments(projectId: string): Promise<ExperimentSpec[]> {
  const response = await fetch(`/api/v1/projects/${projectId}/experiments`);
  if (!response.ok) throw new Error(await readError(response, "Failed to list experiments"));
  return (await response.json()) as ExperimentSpec[];
}

export async function createExperiment(projectId: string, body: {
  name: string;
  model_revision_id: string;
  task_revision_id: string;
  num_envs: number;
  max_iterations: number;
  save_interval: number;
  seed: number;
  backend_id?: string;
  algorithm_profile_id?: string;
  algorithm?: string;
}): Promise<ExperimentSpec> {
  const response = await fetch(`/api/v1/projects/${projectId}/experiments`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error(await readError(response, "Failed to create experiment"));
  return (await response.json()) as ExperimentSpec;
}

export async function listRuns(experimentId: string): Promise<ExperimentRun[]> {
  const response = await fetch(`/api/v1/experiments/${experimentId}/runs`);
  if (!response.ok) throw new Error(await readError(response, "Failed to list runs"));
  return (await response.json()) as ExperimentRun[];
}

export type DistillationStartFields = {
  teachers?: Array<{ expert_id: string; policy_artifact_id: string }>;
  expert_rule_config?: Record<string, unknown>;
  warm_start_checkpoint_id?: string;
};

export function distillationStartPayload(
  kind: "smoke" | "train",
  fields?: DistillationStartFields,
): Record<string, unknown> {
  const body: Record<string, unknown> = { kind, created_by: "gui" };
  if (!fields) return body;
  if (fields.teachers) body.teachers = fields.teachers;
  if (fields.expert_rule_config) body.expert_rule_config = fields.expert_rule_config;
  if (fields.warm_start_checkpoint_id) body.warm_start_checkpoint_id = fields.warm_start_checkpoint_id;
  return body;
}

export async function startRun(
  experimentId: string,
  kind: "smoke" | "train",
  fields?: DistillationStartFields,
): Promise<ExperimentRun> {
  const response = await fetch(`/api/v1/experiments/${experimentId}/runs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(distillationStartPayload(kind, fields)),
  });
  if (!response.ok) throw new Error(await readError(response, "Failed to start run"));
  return (await response.json()) as ExperimentRun;
}

export async function pauseRun(runId: string): Promise<{ run: ExperimentRun; warning: string }> {
  const response = await fetch(`/api/v1/runs/${runId}/pause`, { method: "POST" });
  if (!response.ok) throw new Error(await readError(response, "Failed to pause run"));
  return (await response.json()) as { run: ExperimentRun; warning: string };
}

export async function resumeRun(runId: string): Promise<ExperimentRun> {
  const response = await fetch(`/api/v1/runs/${runId}/resume`, { method: "POST" });
  if (!response.ok) throw new Error(await readError(response, "Failed to resume run"));
  return (await response.json()) as ExperimentRun;
}

export async function stopRun(runId: string): Promise<ExperimentRun> {
  const response = await fetch(`/api/v1/runs/${runId}/stop`, { method: "POST" });
  if (!response.ok) throw new Error(await readError(response, "Failed to stop run"));
  return (await response.json()) as ExperimentRun;
}

export async function getRunMetrics(runId: string): Promise<RunMetrics> {
  const response = await fetch(`/api/v1/runs/${runId}/metrics`);
  if (!response.ok) throw new Error(await readError(response, "Failed to load metrics"));
  return (await response.json()) as RunMetrics;
}

export async function compareRuns(runIds: string[]): Promise<CompareResult> {
  const response = await fetch(`/api/v1/runs/compare`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ run_ids: runIds }),
  });
  if (!response.ok) throw new Error(await readError(response, "Failed to compare runs"));
  return (await response.json()) as CompareResult;
}
