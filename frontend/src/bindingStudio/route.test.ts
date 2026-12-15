import { describe, expect, it } from "vitest";
import { parseBindingStudioRoute } from "./route";

describe("parseBindingStudioRoute", () => {
  it("parses binding studio paths", () => {
    expect(parseBindingStudioRoute("/projects/prj_1/tasks/tsk_1/revisions/trev_1/binding")).toEqual({
      projectId: "prj_1",
      taskId: "tsk_1",
      revisionId: "trev_1",
    });
  });

  it("returns null for unrelated paths", () => {
    expect(parseBindingStudioRoute("/projects/prj_1/tasks/tsk_1/revisions/trev_1/scene")).toBeNull();
  });
});
