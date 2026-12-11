import { describe, expect, it } from "vitest";
import { getServiceLabel } from "./App";

describe("App", () => {
  it("returns the ORBIT workbench label", () => {
    expect(getServiceLabel()).toBe("ORBIT Robot Training Workbench");
  });
});
