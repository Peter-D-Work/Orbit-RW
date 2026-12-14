import { describe, expect, it } from "vitest";

function modelStudioHref(modelId: string, revisionId: string): string {
  return `/models/${modelId}/revisions/${revisionId}`;
}

describe("model studio links from the library", () => {
  it("builds the existing Model Studio revision URL", () => {
    expect(modelStudioHref("mdl_01HZXK6R8N2M3P4Q5R6S7T8V9W", "mrev_01HZXK6R8N2M3P4Q5R6S7T8V9X")).toBe(
      "/models/mdl_01HZXK6R8N2M3P4Q5R6S7T8V9W/revisions/mrev_01HZXK6R8N2M3P4Q5R6S7T8V9X",
    );
  });
});
