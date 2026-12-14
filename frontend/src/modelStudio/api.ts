import type { ModelRevision, ModelScene } from "./types";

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
