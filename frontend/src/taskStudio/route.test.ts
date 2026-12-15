import { describe, expect, it } from "vitest";
import { parseTaskStudioRoute } from "./route";

describe("parseTaskStudioRoute", () => {
  it("parses task editor paths", () => {
    expect(
      parseTaskStudioRoute(
        "/projects/prj_01HZXK6R8N2M3P4Q5R6S7T8V9W/tasks/tsk_01HZXK6R8N2M3P4Q5R6S7T8V9X/revisions/trev_01HZXK6R8N2M3P4Q5R6S7T8V9Y/task",
      ),
    ).toEqual({
      kind: "editor",
      projectId: "prj_01HZXK6R8N2M3P4Q5R6S7T8V9W",
      taskId: "tsk_01HZXK6R8N2M3P4Q5R6S7T8V9X",
      revisionId: "trev_01HZXK6R8N2M3P4Q5R6S7T8V9Y",
    });
  });

  it("parses create-from-template paths", () => {
    expect(parseTaskStudioRoute("/projects/prj_01HZXK6R8N2M3P4Q5R6S7T8V9W/tasks/new")).toEqual({
      kind: "create",
      projectId: "prj_01HZXK6R8N2M3P4Q5R6S7T8V9W",
    });
  });

  it("rejects unrelated routes", () => {
    expect(parseTaskStudioRoute("/projects/prj_1")).toBeNull();
    expect(
      parseTaskStudioRoute(
        "/projects/prj_1/tasks/tsk_1/revisions/trev_1/scene",
      ),
    ).toBeNull();
  });
});
