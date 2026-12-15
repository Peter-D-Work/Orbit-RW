export type TaskRoleBinding = {
  model_revision_id: string | null;
  base_body: string | null;
  controlled_joints: string[];
  actuators: string[];
  contact_bodies: string[];
  pose_sensors: string[];
  target_sites: string[];
};

export type BindingStatusReport = {
  status: "unbound" | "valid" | "invalid" | string;
  diagnostics: Array<{ level: string; code: string; message: string; target: string }>;
  suggestions: Partial<TaskRoleBinding> & Record<string, unknown>;
  observation_dim: number | null;
  action_dim: number | null;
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
  role_binding: TaskRoleBinding;
  content_sha256: string;
};

export type ModelOption = {
  modelId: string;
  modelName: string;
  revisionId: string;
  revisionNumber: number;
};

export const BINDING_FORM_FIELDS = [
  "model_revision_id",
  "base_body",
  "controlled_joints",
  "actuators",
  "contact_bodies",
  "pose_sensors",
  "target_sites",
  "binding.status",
] as const;

export function emptyBinding(): TaskRoleBinding {
  return {
    model_revision_id: null,
    base_body: null,
    controlled_joints: [],
    actuators: [],
    contact_bodies: [],
    pose_sensors: [],
    target_sites: [],
  };
}

export function bindingFromApi(value: Partial<TaskRoleBinding> | null | undefined): TaskRoleBinding {
  const base = emptyBinding();
  if (!value) return base;
  return {
    model_revision_id: value.model_revision_id ?? null,
    base_body: value.base_body ?? null,
    controlled_joints: [...(value.controlled_joints ?? [])],
    actuators: [...(value.actuators ?? [])],
    contact_bodies: [...(value.contact_bodies ?? [])],
    pose_sensors: [...(value.pose_sensors ?? [])],
    target_sites: [...(value.target_sites ?? [])],
  };
}
