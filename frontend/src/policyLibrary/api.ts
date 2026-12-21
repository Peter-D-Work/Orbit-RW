import type { CheckpointOption, PolicyCompare, PolicyRow } from "./types";

export function policyLibraryHref(projectId: string) {
  return `/projects/${projectId}/policies`;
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

export async function listPolicies(projectId: string): Promise<PolicyRow[]> {
  const response = await fetch(`/api/v1/projects/${projectId}/policies`);
  if (!response.ok) throw new Error(await readError(response, "Failed to list policies"));
  return (await response.json()) as PolicyRow[];
}

export async function createPolicy(
  projectId: string,
  body: { name: string; checkpoint_id: string; notes?: string },
): Promise<PolicyRow> {
  const response = await fetch(`/api/v1/projects/${projectId}/policies`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error(await readError(response, "Failed to create policy"));
  return (await response.json()) as PolicyRow;
}

export async function archivePolicy(policyId: string): Promise<PolicyRow> {
  const response = await fetch(`/api/v1/policies/${policyId}/archive`, { method: "POST" });
  if (!response.ok) throw new Error(await readError(response, "Failed to archive policy"));
  return (await response.json()) as PolicyRow;
}

export async function comparePolicies(policyIds: [string, string]): Promise<PolicyCompare> {
  const response = await fetch("/api/v1/policies/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ policy_ids: policyIds }),
  });
  if (!response.ok) throw new Error(await readError(response, "Failed to compare policies"));
  return (await response.json()) as PolicyCompare;
}

export type TeacherArtifact = {
  id: string;
  name: string;
  version: number;
  file_hash: string;
  frozen: boolean;
  compatibility_status: string;
  observation_contract: { declared_dimension?: number };
  normalization: { mean?: number[] };
  checkpoint_relative_path: string;
};

export async function listTeachers(projectId: string): Promise<TeacherArtifact[]> {
  const response = await fetch(`/api/v1/projects/${projectId}/teachers`);
  if (!response.ok) throw new Error(await readError(response, "Failed to list teachers"));
  const payload = (await response.json()) as unknown;
  if (!Array.isArray(payload)) throw new Error("Failed to list teachers");
  return payload as TeacherArtifact[];
}

export async function importTeacher(
  projectId: string,
  payload: Record<string, unknown>,
): Promise<TeacherArtifact> {
  const response = await fetch(`/api/v1/projects/${projectId}/teachers/import`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) throw new Error(await readError(response, "Failed to import teacher"));
  return (await response.json()) as TeacherArtifact;
}

export async function freezeTeacher(teacherId: string): Promise<TeacherArtifact> {
  const response = await fetch(`/api/v1/teachers/${teacherId}/freeze`, { method: "POST" });
  if (!response.ok) throw new Error(await readError(response, "Failed to freeze teacher"));
  return (await response.json()) as TeacherArtifact;
}

export async function listProjectCheckpoints(projectId: string): Promise<CheckpointOption[]> {
  const response = await fetch(`/api/v1/projects/${projectId}/checkpoints`);
  if (!response.ok) throw new Error(await readError(response, "Failed to list checkpoints"));
  return (await response.json()) as CheckpointOption[];
}
