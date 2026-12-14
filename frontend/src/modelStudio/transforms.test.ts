import { describe, expect, it } from "vitest";
import { bodyWorldPoses, composePose } from "./transforms";
import type { SceneBody } from "./types";

describe("transforms", () => {
  it("composes nested body translations for arm-like chains", () => {
    const bodies: SceneBody[] = [
      { name: "world", parent: null, pos: [0, 0, 0], quat: [1, 0, 0, 0] },
      { name: "base", parent: "world", pos: [0, 0, 0], quat: [1, 0, 0, 0] },
      { name: "link1", parent: "base", pos: [0, 0, 0.08], quat: [1, 0, 0, 0] },
      { name: "link2", parent: "link1", pos: [0, 0, 0.2], quat: [1, 0, 0, 0] },
    ];
    const poses = bodyWorldPoses(bodies);
    expect(poses.get("link1")?.pos[2]).toBeCloseTo(0.08);
    expect(poses.get("link2")?.pos[2]).toBeCloseTo(0.28);
  });

  it("applies parent rotation when composing local geom offsets", () => {
    // 90deg about Z: local +X becomes world +Y
    const parent = { pos: [0, 0, 0] as [number, number, number], quat: [Math.SQRT1_2, 0, 0, Math.SQRT1_2] as [number, number, number, number] };
    const world = composePose(parent, [1, 0, 0], [1, 0, 0, 0]);
    expect(world.pos[0]).toBeCloseTo(0, 5);
    expect(world.pos[1]).toBeCloseTo(1, 5);
  });
});
