export type GeometryPatchDiffEntry = {
  kind: string;
  id: string;
  source_path?: string;
  before?: Record<string, unknown>;
  after?: Record<string, unknown>;
};

export type GeometryPatchDiagnostic = {
  level: string;
  code: string;
  message: string;
  target?: string;
};

export type GeometryPatchResponse = {
  model_id: string;
  revision_id: string;
  new_revision_id: string | null;
  new_revision_number: number | null;
  dry_run: boolean;
  validation_status: string;
  diagnostics: GeometryPatchDiagnostic[];
  diff: {
    added: GeometryPatchDiffEntry[];
    changed: GeometryPatchDiffEntry[];
    removed: GeometryPatchDiffEntry[];
  };
  changed_files: string[];
  dangling_references: unknown[];
  compile: {
    ok: boolean;
    error: string | null;
    diagnostics: GeometryPatchDiagnostic[];
  };
  invariants: {
    compiled: boolean;
    kinematics_unchanged: boolean;
    mass_inertia_valid: boolean;
    profile_collision_rules_valid: boolean;
    protected_parts_valid: boolean;
    compiled_geometry_matches_request: boolean;
    problems: unknown[];
  };
  mesh_stats: Record<string, unknown>;
  warnings: string[];
};

export class GeometryPatchRequestError extends Error {
  status: number;
  code: string;
  details: unknown;

  constructor(status: number, code: string, message: string, details?: unknown) {
    super(message);
    this.name = "GeometryPatchRequestError";
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

export type AddonFlavor = "extension" | "legacy";

export function blenderWorkspaceUrl(modelId: string, revisionId: string): string {
  return `/api/v1/models/${encodeURIComponent(modelId)}/revisions/${encodeURIComponent(revisionId)}/blender-workspace`;
}

export function blenderAddonUrl(flavor: AddonFlavor = "extension"): string {
  return `/api/v1/blender-addon?flavor=${flavor}`;
}

export async function applyGeometryPatch(
  modelId: string,
  revisionId: string,
  file: File,
  dryRun: boolean,
): Promise<GeometryPatchResponse> {
  const form = new FormData();
  form.append("file", file, file.name || "patch.zip");
  form.append("dry_run", dryRun ? "true" : "false");
  form.append("created_by", "gui");
  const url = `/api/v1/models/${encodeURIComponent(modelId)}/revisions/${encodeURIComponent(revisionId)}/geometry-patch`;
  const response = await fetch(url, { method: "POST", body: form });
  if (!response.ok) {
    let code = "GEOMETRY_PATCH_ERROR";
    let message = `Failed to apply patch (${response.status})`;
    let details: unknown = undefined;
    try {
      const body = (await response.json()) as {
        error?: { code?: string; message?: string; details?: unknown };
        detail?: string;
      };
      if (body.error?.message) {
        code = body.error.code ?? code;
        message = body.error.message;
        details = body.error.details;
      } else if (typeof body.detail === "string") {
        message = body.detail;
      }
    } catch {
      // Keep the status fallback when the body is not JSON.
    }
    throw new GeometryPatchRequestError(response.status, code, message, details);
  }
  return (await response.json()) as GeometryPatchResponse;
}
