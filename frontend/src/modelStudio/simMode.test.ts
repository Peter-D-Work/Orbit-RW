import { describe, expect, it } from "vitest";
import {
  MAX_EXTERNAL_FORCE,
  MAX_EXTERNAL_TORQUE,
  actuatorCommandAllowed,
  externalWrenchAllowed,
  nextStudioMode,
  studioModeLabel,
  playTickPlan,
} from "./simMode";

describe("studio mode", () => {
  it("toggles between static preview and physics simulation", () => {
    expect(nextStudioMode("static")).toBe("simulation");
    expect(nextStudioMode("simulation")).toBe("static");
    expect(studioModeLabel("static")).toBe("Static preview");
    expect(studioModeLabel("simulation")).toBe("Physics simulation");
  });
});

describe("command bounds", () => {
  it("accepts actuator commands inside ctrlrange", () => {
    expect(actuatorCommandAllowed(0, [-1, 1])).toBe(true);
    expect(actuatorCommandAllowed(1, [-1, 1])).toBe(true);
    expect(actuatorCommandAllowed(-1, [-1, 1])).toBe(true);
    expect(actuatorCommandAllowed(1.01, [-1, 1])).toBe(false);
    expect(actuatorCommandAllowed(Number.NaN, [-1, 1])).toBe(false);
  });

  it("rejects external wrenches past the force and torque caps", () => {
    expect(externalWrenchAllowed([0, 0, -9.8], [0, 0, 0])).toBe(true);
    expect(externalWrenchAllowed([MAX_EXTERNAL_FORCE, 0, 0], [0, 0, 0])).toBe(true);
    expect(externalWrenchAllowed([MAX_EXTERNAL_FORCE, 1, 0], [0, 0, 0])).toBe(false);
    expect(externalWrenchAllowed([0, 0, 0], [0, 0, MAX_EXTERNAL_TORQUE])).toBe(true);
    expect(externalWrenchAllowed([0, 0, 0], [0, 0, MAX_EXTERNAL_TORQUE + 1])).toBe(false);
    expect(externalWrenchAllowed([Number.POSITIVE_INFINITY, 0, 0], [0, 0, 0])).toBe(false);
    expect(externalWrenchAllowed([1, 0], [0, 0, 0])).toBe(false);
  });
});

describe("playTickPlan", () => {
  it("scales wall-clock sim rate with speed", () => {
    const base = playTickPlan(1);
    const half = playTickPlan(0.5);
    const double = playTickPlan(2);
    const rate = (plan: { steps: number; intervalMs: number }) => plan.steps / plan.intervalMs;
    expect(rate(half) / rate(base)).toBeCloseTo(0.5, 5);
    expect(rate(double) / rate(base)).toBeCloseTo(2, 5);
  });
});
