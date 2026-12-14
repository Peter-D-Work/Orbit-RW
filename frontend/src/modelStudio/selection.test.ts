import { describe, expect, it } from "vitest";
import {
  buildTreeNodes,
  entryMatchesHighlight,
  makeSelectionId,
  parseSelectionId,
  selectionFromGeomName,
  selectionHighlightTarget,
} from "./selection";
import type { ModelStructure } from "./types";

const structure: ModelStructure = {
  bodies: [{ name: "base", mass: 1 }],
  joints: [{ name: "shoulder", type: "hinge", range: [-1, 1], damping: 0 }],
  geoms: [
    { name: "base_col", type: "box", visual: false },
    { name: "base_vis", type: "box", visual: true },
  ],
  sites: [{ name: "ee" }],
  actuators: [{ name: "shoulder_motor", ctrlrange: [-1, 1], gear: 1 }],
  sensors: [{ name: "shoulder_pos" }],
  tendons: [],
};

describe("selection", () => {
  it("builds tree nodes across structure sections", () => {
    const nodes = buildTreeNodes(structure);
    expect(nodes.some((n) => n.id === "bodies:base")).toBe(true);
    expect(nodes.some((n) => n.id === "geoms:base_col")).toBe(true);
    expect(nodes.some((n) => n.kind === "joints")).toBe(true);
  });

  it("shares selection ids between tree and viewport geom picks", () => {
    const fromTree = makeSelectionId("geoms", "base_col");
    const fromViewport = selectionFromGeomName("base_col");
    expect(fromTree).toBe(fromViewport);
    expect(parseSelectionId(fromTree)).toEqual({ kind: "geoms", name: "base_col" });
    expect(selectionHighlightTarget(fromTree)).toEqual({ kind: "geoms", name: "base_col" });
    expect(selectionHighlightTarget(makeSelectionId("joints", "shoulder"))).toBeNull();
  });

  it("highlights child geoms when a body node is selected", () => {
    const target = selectionHighlightTarget(makeSelectionId("bodies", "base"));
    expect(entryMatchesHighlight({ name: "base_col", body: "base" }, target)).toBe(true);
    expect(entryMatchesHighlight({ name: "link1_col", body: "link1" }, target)).toBe(false);
  });
});
