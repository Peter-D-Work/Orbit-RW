export const TASK_SECTIONS = [
  "commands",
  "observations",
  "actions",
  "rewards",
  "terminations",
  "events",
  "randomization",
  "curriculum",
] as const;

export type TaskSection = (typeof TASK_SECTIONS)[number];

export type TaskComponent = {
  name: string;
  component_type: string;
  params: Record<string, unknown>;
  weight: number | null;
  enabled: boolean;
};

export type TaskRevision = {
  task_id: string;
  revision_id: string;
  name: string;
  project_id: string;
  revision_number: number;
  parent_revision_id: string | null;
  control_dt: number;
  decimation: number;
  commands: Array<Omit<TaskComponent, "enabled">>;
  observations: Array<Omit<TaskComponent, "enabled">>;
  observation_contracts?: Array<Record<string, unknown>>;
  observation_mappings?: Array<Record<string, unknown>>;
  action_contracts?: Array<Record<string, unknown>>;
  resolved_observation_contracts?: Array<Record<string, unknown>>;
  actions: Array<Omit<TaskComponent, "enabled">>;
  rewards: Array<Omit<TaskComponent, "enabled">>;
  terminations: Array<Omit<TaskComponent, "enabled">>;
  events: Array<Omit<TaskComponent, "enabled">>;
  randomization: Array<Omit<TaskComponent, "enabled">>;
  curriculum: Array<Omit<TaskComponent, "enabled">>;
  scene: Record<string, unknown>;
  role_binding: {
    model_revision_id: string | null;
    base_body: string | null;
    controlled_joints: string[];
    actuators: string[];
    contact_bodies: string[];
    pose_sensors: string[];
    target_sites: string[];
  };
  content_sha256: string;
};

export type BuiltinComponent = {
  component_type: string;
  section: TaskSection;
  description: string;
  params_schema: Record<
    string,
    {
      type: string;
      required: boolean;
      default: unknown;
      unit: string | null;
      description: string;
      allow_star: boolean;
    }
  >;
  ref_params: Record<string, string>;
  dim_mode: string;
  dim_fixed: number | null;
  output_unit: string | null;
};

export type TaskTemplate = {
  id: string;
  description: string;
};

export type ValidationReport = {
  status: "valid" | "invalid" | string;
  diagnostics: Array<{ level: string; code: string; message: string; target: string }>;
  observation_dim: number | null;
  action_dim: number | null;
  plugin_hashes: Record<string, string>;
  observation_contracts?: Array<Record<string, unknown>>;
};

export type SmokeReport = {
  status: "passed" | "failed" | string;
  validation: ValidationReport;
  steps_run: number;
  sim_time: number | null;
  error: string | null;
};

export type ModelCatalog = {
  bodies: string[];
  joints: string[];
  sensors: string[];
  actuators: string[];
  geoms: string[];
  sites: string[];
};

export type ModelOption = {
  modelId: string;
  modelName: string;
  revisionId: string;
  revisionNumber: number;
};

export const TASK_FORM_FIELDS = [
  "control_dt",
  "decimation",
  "model_revision_id",
  "rewards.weight",
  "component.enabled",
  "component.name",
  "component.component_type",
] as const;

export function componentsFromRevision(
  revision: TaskRevision,
  section: TaskSection,
): TaskComponent[] {
  return (revision[section] ?? []).map((item) => ({
    name: item.name,
    component_type: item.component_type,
    params: { ...(item.params ?? {}) },
    weight: item.weight ?? null,
    enabled: true,
  }));
}

export function toApiComponents(items: TaskComponent[]): Array<{
  name: string;
  component_type: string;
  params: Record<string, unknown>;
  weight: number | null;
}> {
  return items
    .filter((item) => item.enabled)
    .map((item) => ({
      name: item.name,
      component_type: item.component_type,
      params: item.params,
      weight: item.weight,
    }));
}

export function catalogFromStructure(structure: Record<string, unknown>): ModelCatalog {
  const names = (key: string) =>
    ((structure[key] as Array<{ name?: string }> | undefined) ?? [])
      .map((item) => item.name ?? "")
      .filter(Boolean)
      .sort();
  return {
    bodies: names("bodies"),
    joints: names("joints"),
    sensors: names("sensors"),
    actuators: names("actuators"),
    geoms: names("geoms"),
    sites: names("sites"),
  };
}
