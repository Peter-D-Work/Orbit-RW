import { describe, expect, it } from "vitest";
import { filterGeomsForViewport, toggleHidden } from "./visibility";

const geoms = [
  { name: "vis", body: "base", visual: true },
  { name: "col", body: "base", visual: false },
];

describe("visibility", () => {
  it("filters by visual/collision layers", () => {
    expect(
      filterGeomsForViewport(geoms, { showVisual: true, showCollision: false }, new Set()).map(
        (g) => g.name,
      ),
    ).toEqual(["vis"]);
    expect(
      filterGeomsForViewport(geoms, { showVisual: false, showCollision: true }, new Set()).map(
        (g) => g.name,
      ),
    ).toEqual(["col"]);
  });

  it("applies the hidden name set", () => {
    const hidden = toggleHidden(new Set(), "vis");
    expect(hidden.has("vis")).toBe(true);
    expect(
      filterGeomsForViewport(geoms, { showVisual: true, showCollision: true }, hidden).map(
        (g) => g.name,
      ),
    ).toEqual(["col"]);
    expect(toggleHidden(hidden, "vis").has("vis")).toBe(false);
  });
});
