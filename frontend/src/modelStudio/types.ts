export type Diagnostic = {
  level: string;
  code: string;
  message: string;
  target: string;
};

export type ModelStructure = {
  bodies: Array<{ name: string; mass: number | null }>;
  joints: Array<{ name: string; type: string; range: [number, number]; damping: number }>;
  geoms: Array<{ name: string; type: string; visual: boolean }>;
  sites: Array<{ name: string }>;
  actuators: Array<{ name: string; ctrlrange: [number, number]; gear: number }>;
  sensors: Array<{ name: string }>;
  tendons: Array<{ name: string }>;
};

export type ParameterOverride = {
  target_type: string;
  target_name: string;
  attribute: string;
  value: unknown;
  previous_value?: unknown;
};

export type ModelRevision = {
  model_id: string;
  revision_id: string;
  name: string;
  revision_number?: number;
  parent_revision_id?: string | null;
  overrides?: ParameterOverride[];
  validation_status: string;
  diagnostics: Diagnostic[];
  structure: ModelStructure;
  files: Array<{ relative_path: string; sha256: string; size_bytes: number }>;
  content_sha256: string;
  dry_run?: boolean;
};

export type RevisionSummary = {
  revision_id: string;
  revision_number: number;
  parent_revision_id: string | null;
  overrides: ParameterOverride[];
  validation_status: string;
  content_sha256: string;
  created_at: string;
};

export type RevisionDiff = {
  from_revision_id: string;
  to_revision_id: string;
  added: ParameterOverride[];
  changed: Array<ParameterOverride & { from_value?: unknown; to_value?: unknown }>;
  removed: ParameterOverride[];
};

export type SceneBody = {
  name: string;
  parent: string | null;
  pos: [number, number, number];
  quat?: [number, number, number, number];
};

export type SceneGeom = {
  name: string;
  body: string;
  type: string;
  visual: boolean;
  size: [number, number, number];
  pos: [number, number, number];
  quat: [number, number, number, number];
  rgba: [number, number, number, number];
  mesh: string | null;
  scale: [number, number, number];
};

export type ModelScene = {
  model_id: string;
  revision_id: string;
  project_id: string;
  original_prefix: string;
  bodies: SceneBody[];
  geoms: SceneGeom[];
};

export type TreeKind =
  | "bodies"
  | "joints"
  | "geoms"
  | "sites"
  | "actuators"
  | "sensors"
  | "tendons";

export type SelectionId = string;

export type TreeNode = {
  id: SelectionId;
  kind: TreeKind;
  name: string;
  label: string;
};

export type SimulationStatus = "paused" | "playing" | "stopped";

export type SimulationJoint = {
  name: string;
  position: number;
  velocity: number;
};

export type SimulationBody = {
  name: string;
  pos: [number, number, number];
  quat: [number, number, number, number];
  com: [number, number, number];
};

export type SimulationSensor = {
  name: string;
  value: number[];
};

export type SimulationContact = {
  geom1: string;
  geom2: string;
  pos: [number, number, number];
  force: [number, number, number];
};

export type SimulationActuator = {
  name: string;
  ctrl: number;
  ctrlrange: [number, number];
};

export type SimulationState = {
  session_id: string;
  model_id: string;
  revision_id: string;
  status: SimulationStatus;
  time: number;
  speed: number;
  joints: SimulationJoint[];
  bodies: SimulationBody[];
  sensors: SimulationSensor[];
  contacts: SimulationContact[];
  com: [number, number, number];
  actuators: SimulationActuator[];
  diagnostics: Diagnostic[];
};

export type ActuatorCommand = {
  name: string;
  ctrl: number;
};

export type ExternalForceCommand = {
  body: string;
  force: [number, number, number];
  torque: [number, number, number];
};
