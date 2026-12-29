import { afterEach, describe, expect, it, vi } from "vitest";
import {
  GeometryPatchRequestError,
  applyGeometryPatch,
  blenderAddonUrl,
  blenderWorkspaceUrl,
} from "./blenderApi";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("blenderApi", () => {
  it("builds encoded workspace and add-on URLs", () => {
    expect(blenderWorkspaceUrl("mdl 1", "rev/2")).toBe(
      "/api/v1/models/mdl%201/revisions/rev%2F2/blender-workspace",
    );
    expect(blenderAddonUrl()).toBe("/api/v1/blender-addon?flavor=extension");
    expect(blenderAddonUrl("legacy")).toBe("/api/v1/blender-addon?flavor=legacy");
  });

  it("posts patch ZIP as multipart with dry_run flag", async () => {
    let captured: { url: string; init: RequestInit } | null = null;
    const fetchMock = vi.fn(async (url: string, init: RequestInit) => {
      captured = { url, init };
      return new Response(JSON.stringify({
        model_id: "m",
        revision_id: "r",
        new_revision_id: null,
        new_revision_number: null,
        dry_run: true,
        validation_status: "valid",
        diagnostics: [],
        diff: { added: [], changed: [], removed: [] },
        changed_files: [],
        dangling_references: [],
        compile: { ok: true, error: null, diagnostics: [] },
        invariants: {
          compiled: true,
          kinematics_unchanged: true,
          mass_inertia_valid: true,
          profile_collision_rules_valid: true,
          protected_parts_valid: true,
          compiled_geometry_matches_request: true,
          problems: [],
        },
        mesh_stats: {},
        warnings: [],
      }), { status: 200, headers: { "Content-Type": "application/json" } });
    });
    vi.stubGlobal("fetch", fetchMock);
    const file = new File(["zip"], "patch.zip", { type: "application/zip" });

    const result = await applyGeometryPatch("m", "r", file, true);

    expect(result.validation_status).toBe("valid");
    expect(captured).not.toBeNull();
    expect(captured!.url).toBe("/api/v1/models/m/revisions/r/geometry-patch");
    expect(captured!.init.method).toBe("POST");
    const body = captured!.init.body as FormData;
    expect(body.get("dry_run")).toBe("true");
    expect(body.get("created_by")).toBe("gui");
    expect((body.get("file") as File).name).toBe("patch.zip");
  });

  it("surfaces backend error envelopes", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({
      error: { code: "STALE_GEOMETRY_PATCH", message: "revision is stale", details: ["old"] },
    }), { status: 409, headers: { "Content-Type": "application/json" } })));
    const file = new File(["zip"], "patch.zip", { type: "application/zip" });
    await expect(applyGeometryPatch("m", "r", file, false)).rejects.toMatchObject({
      name: "GeometryPatchRequestError",
      status: 409,
      code: "STALE_GEOMETRY_PATCH",
      message: "revision is stale",
    });
    await expect(applyGeometryPatch("m", "r", file, false)).rejects.toBeInstanceOf(GeometryPatchRequestError);
  });
});
