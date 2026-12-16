import { describe, expect, it } from "vitest";
import { parsePolicyLibraryRoute } from "./route";

const PROJECT = "prj_01HZXK6R8N2M3P4Q5R6S7T8V9W";

describe("parsePolicyLibraryRoute", () => {
  it("parses a project policy library path", () => {
    expect(parsePolicyLibraryRoute(`/projects/${PROJECT}/policies`)).toEqual({
      projectId: PROJECT,
    });
  });

  it("rejects non-policy paths", () => {
    expect(parsePolicyLibraryRoute(`/projects/${PROJECT}`)).toBeNull();
    expect(parsePolicyLibraryRoute("/projects/prj_01/tasks/tsk_01/revisions/trev_01/evaluation")).toBeNull();
  });
});
