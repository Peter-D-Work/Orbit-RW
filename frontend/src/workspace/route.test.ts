import { describe, expect, it } from "vitest";
import { parseWorkspaceRoute } from "./route";

describe("parseWorkspaceRoute", () => {
  it("maps the workspace root to the project list", () => {
    expect(parseWorkspaceRoute("/")).toEqual({ kind: "list" });
  });

  it("maps /environment to the diagnostics panel", () => {
    expect(parseWorkspaceRoute("/environment")).toEqual({ kind: "environment" });
    expect(parseWorkspaceRoute("/environment/")).toEqual({ kind: "environment" });
  });

  it("maps a valid project id to overview", () => {
    expect(parseWorkspaceRoute("/projects/prj_01HZXK6R8N2M3P4Q5R6S7T8V9W")).toEqual({
      kind: "overview",
      projectId: "prj_01HZXK6R8N2M3P4Q5R6S7T8V9W",
    });
  });

  it("keeps invalid project ids out of Model Studio and marks them unknown", () => {
    expect(parseWorkspaceRoute("/projects/not-a-project")).toEqual({
      kind: "unknown-project",
      projectId: "not-a-project",
    });
  });

  it("ignores unrelated paths", () => {
    expect(parseWorkspaceRoute("/models/mdl_1/revisions/mrev_2")).toBeNull();
  });
});
