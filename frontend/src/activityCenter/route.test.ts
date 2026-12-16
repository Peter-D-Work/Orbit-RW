import { describe, expect, it } from "vitest";
import { activityCenterHref, parseActivityCenterRoute } from "./route";

describe("activity center routes", () => {
  it("parses global and project activity routes", () => {
    expect(parseActivityCenterRoute("/activity")).toEqual({ kind: "global" });
    expect(parseActivityCenterRoute("/activity/")).toEqual({ kind: "global" });
    expect(parseActivityCenterRoute("/projects/prj_01HZX4T2V3M4N5P6Q7R8S9T0VW/activity")).toEqual({
      kind: "project",
      projectId: "prj_01HZX4T2V3M4N5P6Q7R8S9T0VW",
    });
  });

  it("rejects unrelated or invalid project IDs", () => {
    expect(parseActivityCenterRoute("/")).toBeNull();
    expect(parseActivityCenterRoute("/projects/not-a-valid-id/activity")).toBeNull();
    expect(parseActivityCenterRoute("/projects/prj_01HZX4T2V3M4N5P6Q7R8S9T0VW/policies")).toBeNull();
  });

  it("builds global and project activity hrefs", () => {
    expect(activityCenterHref()).toBe("/activity");
    expect(activityCenterHref("prj_01HZX4T2V3M4N5P6Q7R8S9T0VW")).toBe(
      "/projects/prj_01HZX4T2V3M4N5P6Q7R8S9T0VW/activity",
    );
  });
});
