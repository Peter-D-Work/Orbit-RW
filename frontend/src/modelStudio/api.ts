import type { ModelRevision, ModelScene, RevisionDiff, RevisionSummary } from "./types";
import type { OverrideDraft } from "./undoStack";

export async function fetchRevision(modelId: string, revisionId: string): Promise<ModelRevision> {
  const response = await fetch(`/api/v1/models/${modelId}/revisions/${revisionId}`);
  if (!response.ok) {
    throw new Error(`Failed to load revision (${response.status})`);
  }
  return (await response.json()) as ModelRevision;
}

export async function fetchScene(modelId: string, revisionId: string): Promise<ModelScene> {
  const response = await fetch(`/api/v1/models/${modelId}/revisions/${revisionId}/scene`);
  if (!response.ok) {
    throw new Error(`Failed to load scene (${response.status})`);
  }
  return (await response.json()) as ModelScene;
}

export async function fetchRevisionFile(
  modelId: string,
  revisionId: string,
  path: string,
): Promise<ArrayBuffer> {
  const url = new URL(`/api/v1/models/${modelId}/revisions/${revisionId}/files`, window.location.origin);
  url.searchParams.set("path", path);
  const response = await fetch(url.pathname + url.search);
  if (!response.ok) {
    throw new Error(`Failed to load file ${path} (${response.status})`);
  }
  return response.arrayBuffer();
}

export async function listRevisions(modelId: string): Promise<RevisionSummary[]> {
  const response = await fetch(`/api/v1/models/${modelId}/revisions`);
  if (!response.ok) {
    throw new Error(`Failed to list revisions (${response.status})`);
  }
  return (await response.json()) as RevisionSummary[];
}

export async function createOverrideRevision(
  modelId: string,
  parentRevisionId: string,
  overrides: OverrideDraft[],
  dryRun = false,
): Promise<ModelRevision> {
  const response = await fetch(`/api/v1/models/${modelId}/revisions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      parent_revision_id: parentRevisionId,
      overrides,
      dry_run: dryRun,
      created_by: "gui",
    }),
  });
  if (!response.ok) {
    throw new Error(`Failed to apply overrides (${response.status})`);
  }
  return (await response.json()) as ModelRevision;
}

export async function diffRevisions(
  modelId: string,
  fromRevisionId: string,
  toRevisionId: string,
): Promise<RevisionDiff> {
  const response = await fetch(
    `/api/v1/models/${modelId}/revisions/${fromRevisionId}/diff/${toRevisionId}`,
  );
  if (!response.ok) {
    throw new Error(`Failed to diff revisions (${response.status})`);
  }
  return (await response.json()) as RevisionDiff;
}

export async function rollbackRevision(
  modelId: string,
  currentRevisionId: string,
  targetRevisionId: string,
): Promise<ModelRevision> {
  const response = await fetch(`/api/v1/models/${modelId}/revisions/${currentRevisionId}/rollback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target_revision_id: targetRevisionId, created_by: "gui" }),
  });
  if (!response.ok) {
    throw new Error(`Failed to rollback revision (${response.status})`);
  }
  return (await response.json()) as ModelRevision;
}
