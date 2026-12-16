import { describe, expect, it } from "vitest";
import { parseTrainingStudioRoute } from "./route";

describe("parseTrainingStudioRoute", () => {
  it("parses a training studio path", () => {
    expect(
      parseTrainingStudioRoute("/projects/prj_01HTEST/tasks/tsk_01HTEST/revisions/trev_01HTEST/training"),
    ).toEqual({
      projectId: "prj_01HTEST",
      taskId: "tsk_01HTEST",
      revisionId: "trev_01HTEST",
    });
  });

  it("returns null for unrelated paths", () => {
    expect(parseTrainingStudioRoute("/projects/prj_01HTEST")).toBeNull();
    expect(parseTrainingStudioRoute("/projects/prj_01/tasks/tsk_01/revisions/trev_01/debug")).toBeNull();
  });
});
