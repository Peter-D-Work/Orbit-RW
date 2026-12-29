import { describe, expect, it } from "vitest";
import { LatestRequestGuard } from "./blenderPanel";

describe("LatestRequestGuard", () => {
  it("accepts only the newest request", () => {
    const guard = new LatestRequestGuard();
    const first = guard.next();
    const second = guard.next();
    expect(guard.isCurrent(first)).toBe(false);
    expect(guard.isCurrent(second)).toBe(true);
  });

  it("drops in-flight requests after invalidation (revision change / cancel)", () => {
    const guard = new LatestRequestGuard();
    const pending = guard.next();
    guard.invalidate();
    expect(guard.isCurrent(pending)).toBe(false);
  });
});
