import { describe, expect, it } from "vitest";
import { parseSceneStudioRoute } from "./route";

describe("parseSceneStudioRoute", () => {
  it("parses project task revision scene paths", () => {
    expect(
      parseSceneStudioRoute(
        "/projects/prj_01HZXK6R8N2M3P4Q5R6S7T8V9W/tasks/tsk_01HZXK6R8N2M3P4Q5R6S7T8V9X/revisions/trev_01HZXK6R8N2M3P4Q5R6S7T8V9Y/scene",
      ),
    ).toEqual({
      projectId: "prj_01HZXK6R8N2M3P4Q5R6S7T8V9W",
      taskId: "tsk_01HZXK6R8N2M3P4Q5R6S7T8V9X",
      revisionId: "trev_01HZXK6R8N2M3P4Q5R6S7T8V9Y",
    });
  });

  it("rejects non-scene routes", () => {
    expect(parseSceneStudioRoute("/projects/prj_1")).toBeNull();
    expect(parseSceneStudioRoute("/models/mdl_1/revisions/mrev_2")).toBeNull();
  });
});
