export type Diagnostic = {
  level: string;
  code: string;
  message: string;
  target: string;
};

export type ModelStructure = {
  bodies: Array<{ name: string; mass: number | null }>;
  joints: Array<{ name: string; type: string; range: [number, number] }>;
  geoms: Array<{ name: string; type: string; visual: boolean }>;
  sites: Array<{ name: string }>;
  actuators: Array<{ name: string; ctrlrange: [number, number] }>;
  sensors: Array<{ name: string }>;
  tendons: Array<{ name: string }>;
};

export type ModelRevision = {
  model_id: string;
  revision_id: string;
  name: string;
  validation_status: string;
  diagnostics: Diagnostic[];
  structure: ModelStructure;
  files: Array<{ relative_path: string; sha256: string; size_bytes: number }>;
  content_sha256: string;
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
