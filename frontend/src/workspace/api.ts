export type Project = {
  id: string;
  name: string;
  description: string;
  created_at: string;
  updated_at: string;
  archived_at: string | null;
};

export type ProjectOverview = {
  project: Project;
  counts: { models: number; tasks: number; experiments: number };
  running_experiments: number;
};

export type ApiError = {
  status: number;
  code: string;
  message: string;
};

async function readError(response: Response): Promise<ApiError> {
  try {
    const body = (await response.json()) as { error?: { code?: string; message?: string } };
    return {
      status: response.status,
      code: body.error?.code ?? "HTTP_ERROR",
      message: body.error?.message ?? response.statusText,
    };
  } catch {
    return { status: response.status, code: "HTTP_ERROR", message: response.statusText };
  }
}

async function request<T>(input: string, init?: RequestInit): Promise<T> {
  const response = await fetch(input, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });
  if (!response.ok) {
    throw await readError(response);
  }
  return (await response.json()) as T;
}

// Pages are separate documents. Keep only a display hint for the current tab,
// always revalidating it against the project API.
export function projectNameHint(id: string) {
  try { return sessionStorage.getItem("orbit.project.name." + id) ?? ""; }
  catch { return ""; }
}

function rememberName(id: string, name: string) {
  if (!name) return;
  try { sessionStorage.setItem("orbit.project.name." + id, name); }
  catch { /* Storage can be unavailable in private windows. */ }
}

export async function listProjects(): Promise<Project[]> {
  const projects = await request<Project[]>("/api/v1/projects");
  for (const project of projects) rememberName(project.id, project.name);
  return projects;
}

export function createProject(name: string, description = ""): Promise<Project> {
  return request<Project>("/api/v1/projects", {
    method: "POST",
    body: JSON.stringify({ name, description }),
  });
}

// The header and the project pages mount together. Share only in-flight reads.
const pending = new Map<string, Promise<ProjectOverview>>();

export function getProjectOverview(projectId: string): Promise<ProjectOverview> {
  const existing = pending.get(projectId);
  if (existing) return existing;
  const result = request<ProjectOverview>(`/api/v1/projects/${projectId}`)
    .then(overview => {
      rememberName(projectId, overview.project.name);
      return overview;
    })
    .finally(() => pending.delete(projectId));
  pending.set(projectId, result);
  return result;
}

export function renameProject(projectId: string, name: string): Promise<Project> {
  return request<Project>(`/api/v1/projects/${projectId}`, {
    method: "PATCH",
    body: JSON.stringify({ name }),
  });
}

export function archiveProject(projectId: string): Promise<Project> {
  return request<Project>(`/api/v1/projects/${projectId}/archive`, { method: "POST" });
}

export type ModelReadiness = {
  files_archived: boolean;
  mujoco_compile_ok: boolean;
  cpu_simulation_ready: boolean;
  mjlab_warp_compatible: boolean;
  task_configured: boolean;
};

export type ModelRevisionSummary = {
  id: string;
  revision_number: number;
  validation_status: "pending" | "valid" | "invalid";
  diagnostics: Array<Record<string, unknown>>;
  content_sha256: string;
  created_at: string;
};

export type ModelLibraryItem = {
  id: string;
  project_id: string;
  name: string;
  created_at: string;
  updated_at: string;
  archived_at: string | null;
  original_sha256: string | null;
  revisions: ModelRevisionSummary[];
  readiness: ModelReadiness;
};

export function listProjectModels(projectId: string): Promise<ModelLibraryItem[]> {
  return request<ModelLibraryItem[]>(`/api/v1/projects/${projectId}/models`);
}

export function renameProjectModel(projectId: string, modelId: string, name: string): Promise<ModelLibraryItem> {
  return request<ModelLibraryItem>(`/api/v1/projects/${projectId}/models/${modelId}`, {
    method: "PATCH",
    body: JSON.stringify({ name }),
  });
}

export function archiveProjectModel(projectId: string, modelId: string): Promise<ModelLibraryItem> {
  return request<ModelLibraryItem>(`/api/v1/projects/${projectId}/models/${modelId}/archive`, {
    method: "POST",
  });
}

export async function importProjectModel(
  projectId: string,
  file: File,
  name?: string,
): Promise<{ model_id: string; revision_id: string; name: string }> {
  const body = new FormData();
  body.append("file", file);
  body.append("created_by", "gui");
  if (name && name.trim()) {
    body.append("name", name.trim());
  }
  const response = await fetch(`/api/v1/projects/${projectId}/models`, {
    method: "POST",
    body,
  });
  if (!response.ok) {
    throw await readError(response);
  }
  return (await response.json()) as { model_id: string; revision_id: string; name: string };
}
