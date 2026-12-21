import { describe, expect, it } from "vitest";
import { pointsFor } from "./MetricChart";

describe("training chart", () => {
  it("keeps real iteration offsets, zero and negative rewards across a resumed run", () => {
    const samples = [
      {iteration: 12032, reward: 0},
      {iteration: 12004, reward: -1.5},
      {iteration: 12007, fps: 2048},
      {iteration: 12008, reward: Infinity},
      {reward: 12},
    ];
    expect(pointsFor(samples, "reward")).toEqual([{x:12004, y:-1.5}, {x:12032, y:0}]);
    expect(pointsFor(samples, "fps")).toEqual([{x:12007, y:2048}]);
    expect(pointsFor(samples, "episode_length")).toEqual([]);
  });
});
