import { describe, expect, it } from "vitest";
import { DEBUGGER_ACTIONS, DISABLED_DEBUGGER_ACTIONS } from "./types";

describe("debugger action separation", () => {
  it("keeps four distinct actions", () => {
    expect(DEBUGGER_ACTIONS).toEqual([
      "static_validate",
      "single_env_debug",
      "gpu_smoke",
      "formal_training",
    ]);
  });

  it("does not allow GPU smoke or formal training from this page", () => {
    expect(DISABLED_DEBUGGER_ACTIONS).toContain("gpu_smoke");
    expect(DISABLED_DEBUGGER_ACTIONS).toContain("formal_training");
    for (const action of DISABLED_DEBUGGER_ACTIONS) {
      expect(DEBUGGER_ACTIONS).toContain(action);
    }
  });
});
