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

export function listProjects(): Promise<Project[]> {
  return request<Project[]>("/api/v1/projects");
}

export function createProject(name: string, description = ""): Promise<Project> {
  return request<Project>("/api/v1/projects", {
    method: "POST",
    body: JSON.stringify({ name, description }),
  });
}

export function getProjectOverview(projectId: string): Promise<ProjectOverview> {
  return request<ProjectOverview>(`/api/v1/projects/${projectId}`);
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
