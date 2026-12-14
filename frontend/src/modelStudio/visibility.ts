import type { SceneGeom } from "./types";

export type LayerFilters = {
  showVisual: boolean;
  showCollision: boolean;
};

export function isGeomLayerVisible(geom: Pick<SceneGeom, "visual">, filters: LayerFilters): boolean {
  if (geom.visual) return filters.showVisual;
  return filters.showCollision;
}

export function filterGeomsForViewport<T extends Pick<SceneGeom, "name" | "body" | "visual">>(
  geoms: T[],
  filters: LayerFilters,
  hiddenNames: ReadonlySet<string>,
): T[] {
  return geoms.filter(
    (geom) =>
      isGeomLayerVisible(geom, filters) &&
      !hiddenNames.has(geom.name) &&
      !hiddenNames.has(geom.body),
  );
}

export function toggleHidden(hiddenNames: ReadonlySet<string>, name: string): Set<string> {
  const next = new Set(hiddenNames);
  if (next.has(name)) next.delete(name);
  else next.add(name);
  return next;
}
