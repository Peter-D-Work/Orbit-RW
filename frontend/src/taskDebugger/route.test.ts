import { describe, expect, it } from "vitest";
import { parseTaskDebuggerRoute } from "./route";

describe("parseTaskDebuggerRoute", () => {
  it("parses debugger paths", () => {
    expect(parseTaskDebuggerRoute("/projects/prj_1/tasks/tsk_1/revisions/trev_1/debug")).toEqual({
      projectId: "prj_1",
      taskId: "tsk_1",
      revisionId: "trev_1",
    });
  });

  it("returns null for unrelated paths", () => {
    expect(parseTaskDebuggerRoute("/projects/prj_1/tasks/tsk_1/revisions/trev_1/binding")).toBeNull();
  });
});
