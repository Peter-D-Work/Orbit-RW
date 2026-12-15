import type { BindingStatusReport, TaskRevision, TaskRoleBinding } from "./types";

export async function fetchTaskRevision(taskId: string, revisionId: string): Promise<TaskRevision> {
  const response = await fetch(`/api/v1/tasks/${taskId}/revisions/${revisionId}`);
  if (!response.ok) {
    throw new Error(`Failed to load task revision (${response.status})`);
  }
  return (await response.json()) as TaskRevision;
}

export async function saveTaskRoleBinding(
  taskId: string,
  parentRevisionId: string,
  roleBinding: TaskRoleBinding,
  modelRevisionId: string,
): Promise<TaskRevision> {
  const response = await fetch(`/api/v1/tasks/${taskId}/revisions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      parent_revision_id: parentRevisionId,
      role_binding: roleBinding,
      model_revision_id: modelRevisionId,
    }),
  });
  if (!response.ok) {
    let detail = `Failed to save role binding (${response.status})`;
    try {
      const payload = (await response.json()) as {
        error?: { message?: string };
        detail?: { message?: string } | string;
      };
      if (payload.error?.message) {
        detail = payload.error.message;
      } else if (typeof payload.detail === "string") {
        detail = payload.detail;
      } else if (payload.detail?.message) {
        detail = payload.detail.message;
      }
    } catch {
      // keep status fallback
    }
    throw new Error(detail);
  }
  return (await response.json()) as TaskRevision;
}

export async function fetchBindingStatus(
  taskId: string,
  revisionId: string,
  modelRevisionId: string,
  roleBinding?: TaskRoleBinding,
): Promise<BindingStatusReport> {
  const response = await fetch(
    `/api/v1/tasks/${taskId}/revisions/${revisionId}/role-binding/status`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_revision_id: modelRevisionId,
        role_binding: roleBinding,
      }),
    },
  );
  if (!response.ok) {
    throw new Error(`Failed to evaluate role binding (${response.status})`);
  }
  return (await response.json()) as BindingStatusReport;
}

export async function fetchBindingSuggestions(
  modelRevisionId: string,
): Promise<Partial<TaskRoleBinding>> {
  const response = await fetch(
    `/api/v1/model-revisions/${modelRevisionId}/role-binding/suggestions`,
  );
  if (!response.ok) {
    throw new Error(`Failed to load binding suggestions (${response.status})`);
  }
  const payload = (await response.json()) as { suggestions: Partial<TaskRoleBinding> };
  return payload.suggestions;
}

export function bindingStudioHref(projectId: string, taskId: string, revisionId: string): string {
  return `/projects/${projectId}/tasks/${taskId}/revisions/${revisionId}/binding`;
}
