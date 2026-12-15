import type { DebugSnapshot } from "./types";

export async function openDebugSession(
  taskId: string,
  revisionId: string,
  modelRevisionId: string,
  maxSteps = 64,
): Promise<DebugSnapshot> {
  const response = await fetch(`/api/v1/tasks/${taskId}/revisions/${revisionId}/debug/sessions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model_revision_id: modelRevisionId, max_steps: maxSteps }),
  });
  if (!response.ok) {
    throw new Error(await readError(response, "Failed to open debug session"));
  }
  return (await response.json()) as DebugSnapshot;
}

export async function resetDebugSession(sessionId: string): Promise<DebugSnapshot> {
  const response = await fetch(`/api/v1/task-debug/sessions/${sessionId}/reset`, { method: "POST" });
  if (!response.ok) {
    throw new Error(await readError(response, "Failed to reset debug session"));
  }
  return (await response.json()) as DebugSnapshot;
}

export async function stepDebugSession(
  sessionId: string,
  steps = 1,
  actions?: number[],
): Promise<DebugSnapshot> {
  const response = await fetch(`/api/v1/task-debug/sessions/${sessionId}/step`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ steps, actions }),
  });
  if (!response.ok) {
    throw new Error(await readError(response, "Failed to step debug session"));
  }
  return (await response.json()) as DebugSnapshot;
}

export function taskDebuggerHref(projectId: string, taskId: string, revisionId: string): string {
  return `/projects/${projectId}/tasks/${taskId}/revisions/${revisionId}/debug`;
}

async function readError(response: Response, fallback: string): Promise<string> {
  try {
    const payload = (await response.json()) as { error?: { message?: string } };
    return payload.error?.message ?? `${fallback} (${response.status})`;
  } catch {
    return `${fallback} (${response.status})`;
  }
}
