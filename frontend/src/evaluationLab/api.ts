import type {
  CheckpointRow,
  Evaluation,
  EvaluationDetail,
  EvaluationProtocol,
  PolicyExport,
  ProtocolRegression,
  TwistOverrideInput,
} from "./types";

export function evaluationLabHref(projectId: string, taskId: string, revisionId: string) {
  return `/projects/${projectId}/tasks/${taskId}/revisions/${revisionId}/evaluation`;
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

export async function listProjectCheckpoints(projectId: string): Promise<CheckpointRow[]> {
  const response = await fetch(`/api/v1/projects/${projectId}/checkpoints`);
  if (!response.ok) throw new Error(await readError(response, "Failed to list checkpoints"));
  return (await response.json()) as CheckpointRow[];
}

export async function listEvaluations(checkpointId: string): Promise<Evaluation[]> {
  const response = await fetch(`/api/v1/checkpoints/${checkpointId}/evaluations`);
  if (!response.ok) throw new Error(await readError(response, "Failed to list evaluations"));
  const items = (await response.json()) as Evaluation[];
  return items.sort((a, b) => b.created_at.localeCompare(a.created_at));
}

export async function startEvaluation(
  checkpointId: string,
  body: {
    record_video?: boolean;
    num_episodes: number;
    seed: number;
    max_steps: number;
    twist_override?: TwistOverrideInput;
  },
): Promise<Evaluation> {
  const response = await fetch(`/api/v1/checkpoints/${checkpointId}/evaluations`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...body, prefer_gpu: true, realtime: true }),
  });
  if (!response.ok) throw new Error(await readError(response, "Failed to start evaluation"));
  return (await response.json()) as Evaluation;
}

export async function getEvaluation(evaluationId: string): Promise<EvaluationDetail> {
  const response = await fetch(`/api/v1/evaluations/${evaluationId}`);
  if (!response.ok) throw new Error(await readError(response, "Failed to load evaluation"));
  return (await response.json()) as EvaluationDetail;
}

export async function startExport(checkpointId: string): Promise<PolicyExport> {
  const response = await fetch(`/api/v1/checkpoints/${checkpointId}/exports`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prefer_gpu: false }),
  });
  if (!response.ok) throw new Error(await readError(response, "Failed to start export"));
  return (await response.json()) as PolicyExport;
}

export async function getExport(exportId: string): Promise<PolicyExport> {
  const response = await fetch(`/api/v1/exports/${exportId}`);
  if (!response.ok) throw new Error(await readError(response, "Failed to load export"));
  return (await response.json()) as PolicyExport;
}

export function artifactContentHref(artifactId: string) {
  return `/api/v1/artifacts/${artifactId}/content`;
}

export async function createEvaluationProtocol(
  projectId: string,
  payload: Record<string, unknown>,
): Promise<EvaluationProtocol> {
  const response = await fetch(`/api/v1/projects/${projectId}/evaluation-protocols`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) throw new Error(await readError(response, "Failed to create evaluation protocol"));
  return (await response.json()) as EvaluationProtocol;
}

export async function getEvaluationProtocol(protocolId: string): Promise<EvaluationProtocol> {
  const response = await fetch(`/api/v1/evaluation-protocols/${protocolId}`);
  if (!response.ok) throw new Error(await readError(response, "Failed to load evaluation protocol"));
  return (await response.json()) as EvaluationProtocol;
}

export async function startProtocolEvaluation(
  protocolId: string,
  body: { checkpoint_id?: string; policy_artifact_id?: string; prefer_gpu?: boolean },
): Promise<Evaluation> {
  const response = await fetch(`/api/v1/evaluation-protocols/${protocolId}/evaluations`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error(await readError(response, "Failed to start protocol evaluation"));
  return (await response.json()) as Evaluation;
}

export async function compareProtocolRegression(
  protocolId: string,
  body: { left_evaluation_id: string; right_evaluation_id: string },
): Promise<ProtocolRegression> {
  const response = await fetch(`/api/v1/evaluation-protocols/${protocolId}/regressions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error(await readError(response, "Failed to compare protocol evaluations"));
  return (await response.json()) as ProtocolRegression;
}
