import { describe, expect, it } from "vitest";
import { parseModelStudioRoute } from "./route";

describe("parseModelStudioRoute", () => {
  it("parses model and revision ids from the path", () => {
    expect(parseModelStudioRoute("/models/mdl_1/revisions/mrev_2")).toEqual({
      modelId: "mdl_1",
      revisionId: "mrev_2",
    });
  });

  it("returns null for unrelated paths", () => {
    expect(parseModelStudioRoute("/")).toBeNull();
    expect(parseModelStudioRoute("/models/only")).toBeNull();
  });
});
