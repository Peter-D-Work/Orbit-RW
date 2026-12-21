import type {
  BuiltinComponent,
  SmokeReport,
  TaskRevision,
  TaskSection,
  TaskTemplate,
  ValidationReport,
} from "./types";
import { toApiComponents, type TaskComponent } from "./types";

export function taskStudioHref(projectId: string, taskId: string, revisionId: string): string {
  return `/projects/${projectId}/tasks/${taskId}/revisions/${revisionId}/task`;
}

export function taskCreateHref(projectId: string): string {
  return `/projects/${projectId}/tasks/new`;
}

export async function fetchTaskTemplates(): Promise<TaskTemplate[]> {
  const response = await fetch("/api/v1/task-templates");
  if (!response.ok) {
    throw new Error(`Failed to load templates (${response.status})`);
  }
  return (await response.json()) as TaskTemplate[];
}

export async function fetchTaskComponents(section?: TaskSection): Promise<BuiltinComponent[]> {
  const url = new URL("/api/v1/task-components", window.location.origin);
  if (section) {
    url.searchParams.set("section", section);
  }
  const response = await fetch(url.pathname + url.search);
  if (!response.ok) {
    throw new Error(`Failed to load components (${response.status})`);
  }
  return (await response.json()) as BuiltinComponent[];
}

export async function fetchTaskRevision(taskId: string, revisionId: string): Promise<TaskRevision> {
  const response = await fetch(`/api/v1/tasks/${taskId}/revisions/${revisionId}`);
  if (!response.ok) {
    throw new Error(`Failed to load task revision (${response.status})`);
  }
  return (await response.json()) as TaskRevision;
}

export async function createTaskFromTemplate(
  projectId: string,
  input: { name: string; template: string; base_body: string },
): Promise<TaskRevision> {
  const response = await fetch(`/api/v1/projects/${projectId}/tasks/from-template`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input),
  });
  if (!response.ok) {
    throw new Error(`Failed to create task (${response.status})`);
  }
  return (await response.json()) as TaskRevision;
}

export async function saveTaskRevision(
  taskId: string,
  parentRevisionId: string,
  draft: {
    control_dt: number;
    decimation: number;
    sections: Record<TaskSection, TaskComponent[]>;
    observation_contracts?: Array<Record<string, unknown>>;
    observation_mappings?: Array<Record<string, unknown>>;
    action_contracts?: Array<Record<string, unknown>>;
  },
): Promise<TaskRevision> {
  const response = await fetch(`/api/v1/tasks/${taskId}/revisions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      parent_revision_id: parentRevisionId,
      control_dt: draft.control_dt,
      decimation: draft.decimation,
      commands: toApiComponents(draft.sections.commands),
      observations: toApiComponents(draft.sections.observations),
      observation_contracts: draft.observation_contracts ?? [],
      observation_mappings: draft.observation_mappings ?? [],
      action_contracts: draft.action_contracts ?? [],
      actions: toApiComponents(draft.sections.actions),
      rewards: toApiComponents(draft.sections.rewards),
      terminations: toApiComponents(draft.sections.terminations),
      events: toApiComponents(draft.sections.events),
      randomization: toApiComponents(draft.sections.randomization),
      curriculum: toApiComponents(draft.sections.curriculum),
    }),
  });
  if (!response.ok) {
    throw new Error(`Failed to save task revision (${response.status})`);
  }
  return (await response.json()) as TaskRevision;
}

export async function validateTaskRevision(
  taskId: string,
  revisionId: string,
  modelRevisionId: string,
): Promise<ValidationReport> {
  const response = await fetch(`/api/v1/tasks/${taskId}/revisions/${revisionId}/validate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model_revision_id: modelRevisionId }),
  });
  if (!response.ok) {
    throw new Error(`Validation failed (${response.status})`);
  }
  return (await response.json()) as ValidationReport;
}

export async function smokeTaskRevision(
  taskId: string,
  revisionId: string,
  modelRevisionId: string,
  steps = 16,
): Promise<SmokeReport> {
  const response = await fetch(`/api/v1/tasks/${taskId}/revisions/${revisionId}/smoke`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model_revision_id: modelRevisionId, steps }),
  });
  if (!response.ok) {
    throw new Error(`Smoke test failed (${response.status})`);
  }
  return (await response.json()) as SmokeReport;
}

export async function fetchModelRevisionStructure(
  modelId: string,
  revisionId: string,
): Promise<Record<string, unknown>> {
  const response = await fetch(`/api/v1/models/${modelId}/revisions/${revisionId}`);
  if (!response.ok) {
    throw new Error(`Failed to load model revision (${response.status})`);
  }
  const body = (await response.json()) as { structure: Record<string, unknown> };
  return body.structure;
}
