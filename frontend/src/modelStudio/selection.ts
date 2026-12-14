import type { ModelStructure, SelectionId, TreeKind, TreeNode } from "./types";

export function makeSelectionId(kind: TreeKind, name: string): SelectionId {
  return `${kind}:${name}`;
}

export function parseSelectionId(id: SelectionId | null): { kind: TreeKind; name: string } | null {
  if (!id) return null;
  const index = id.indexOf(":");
  if (index <= 0) return null;
  const kind = id.slice(0, index) as TreeKind;
  const name = id.slice(index + 1);
  if (!name) return null;
  return { kind, name };
}

export function buildTreeNodes(structure: ModelStructure): TreeNode[] {
  const sections: Array<{ kind: TreeKind; items: Array<{ name: string }> }> = [
    { kind: "bodies", items: structure.bodies },
    { kind: "joints", items: structure.joints },
    { kind: "geoms", items: structure.geoms },
    { kind: "sites", items: structure.sites },
    { kind: "actuators", items: structure.actuators },
    { kind: "sensors", items: structure.sensors },
    { kind: "tendons", items: structure.tendons },
  ];
  const nodes: TreeNode[] = [];
  for (const section of sections) {
    for (const item of section.items) {
      const name = item.name || "(unnamed)";
      nodes.push({
        id: makeSelectionId(section.kind, name),
        kind: section.kind,
        name,
        label: name,
      });
    }
  }
  return nodes;
}

export type HighlightTarget =
  | { kind: "geoms"; name: string }
  | { kind: "bodies"; name: string };

/** Viewport highlight target for geom/body tree selections. */
export function selectionHighlightTarget(id: SelectionId | null): HighlightTarget | null {
  const parsed = parseSelectionId(id);
  if (!parsed) return null;
  if (parsed.kind === "geoms" || parsed.kind === "bodies") {
    return { kind: parsed.kind, name: parsed.name };
  }
  return null;
}

/** @deprecated prefer selectionHighlightTarget */
export function selectionHighlightName(id: SelectionId | null): string | null {
  const target = selectionHighlightTarget(id);
  return target?.name ?? null;
}

export function selectionFromGeomName(name: string): SelectionId {
  return makeSelectionId("geoms", name);
}

export function entryMatchesHighlight(
  entry: { name: string; body: string },
  target: HighlightTarget | null,
): boolean {
  if (!target) return false;
  if (target.kind === "geoms") return entry.name === target.name;
  return entry.body === target.name;
}
