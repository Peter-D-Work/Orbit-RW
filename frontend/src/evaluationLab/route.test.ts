import { describe, expect, it } from "vitest";
import { parseEvaluationLabRoute } from "./route";

describe("parseEvaluationLabRoute", () => {
  it("parses evaluation lab paths", () => {
    expect(parseEvaluationLabRoute("/projects/p1/tasks/t1/revisions/r1/evaluation")).toEqual({
      projectId: "p1",
      taskId: "t1",
      revisionId: "r1",
    });
  });

  it("rejects unrelated paths", () => {
    expect(parseEvaluationLabRoute("/projects/p1/tasks/t1/revisions/r1/training")).toBeNull();
  });
});
