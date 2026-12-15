import type { TaskRevision, TaskScene, TaskSummary } from "./types";

export async function fetchTaskRevision(taskId: string, revisionId: string): Promise<TaskRevision> {
  const response = await fetch(`/api/v1/tasks/${taskId}/revisions/${revisionId}`);
  if (!response.ok) {
    throw new Error(`Failed to load task revision (${response.status})`);
  }
  return (await response.json()) as TaskRevision;
}

export async function saveTaskScene(
  taskId: string,
  parentRevisionId: string,
  scene: TaskScene,
): Promise<TaskRevision> {
  const response = await fetch(`/api/v1/tasks/${taskId}/revisions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      parent_revision_id: parentRevisionId,
      scene,
    }),
  });
  if (!response.ok) {
    throw new Error(`Failed to save scene (${response.status})`);
  }
  return (await response.json()) as TaskRevision;
}

export async function listProjectTasks(projectId: string): Promise<TaskSummary[]> {
  const response = await fetch(`/api/v1/projects/${projectId}/tasks`);
  if (!response.ok) {
    throw new Error(`Failed to list tasks (${response.status})`);
  }
  return (await response.json()) as TaskSummary[];
}

export function sceneStudioHref(projectId: string, taskId: string, revisionId: string): string {
  return `/projects/${projectId}/tasks/${taskId}/revisions/${revisionId}/scene`;
}
