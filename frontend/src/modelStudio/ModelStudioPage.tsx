import { useEffect, useMemo, useState } from "react";
import { fetchRevision, fetchScene } from "./api";
import { DiagnosticsBar } from "./DiagnosticsBar";
import { Inspector } from "./Inspector";
import { ModelTree } from "./ModelTree";
import { buildTreeNodes } from "./selection";
import type { ModelRevision, ModelScene, SelectionId } from "./types";
import { Viewport } from "./Viewport";
import { toggleHidden, type LayerFilters } from "./visibility";
import "./modelStudio.css";

type ModelStudioPageProps = {
  modelId: string;
  revisionId: string;
};

export function ModelStudioPage(props: ModelStudioPageProps) {
  const [revision, setRevision] = useState<ModelRevision | null>(null);
  const [scene, setScene] = useState<ModelScene | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<SelectionId | null>(null);
  const [hiddenNames, setHiddenNames] = useState<Set<string>>(() => new Set());
  const [filters, setFilters] = useState<LayerFilters>({ showVisual: true, showCollision: true });
  const [frameToken, setFrameToken] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setError(null);
    setRevision(null);
    setScene(null);
    setSelectedId(null);
    setHiddenNames(new Set());

    void (async () => {
      try {
        const [rev, scn] = await Promise.all([
          fetchRevision(props.modelId, props.revisionId),
          fetchScene(props.modelId, props.revisionId),
        ]);
        if (cancelled) return;
        setRevision(rev);
        setScene(scn);
      } catch (err) {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : String(err));
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [props.modelId, props.revisionId]);

  const nodes = useMemo(
    () => (revision ? buildTreeNodes(revision.structure) : []),
    [revision],
  );

  return (
    <div className="ms-root" data-testid="model-studio">
      <header className="ms-header">
        <div>
          <h1>Model Studio</h1>
          <p>
            {revision?.name ?? "Loading…"} · {props.modelId} / {props.revisionId}
          </p>
        </div>
        <div className="ms-toolbar">
          <label>
            <input
              type="checkbox"
              checked={filters.showVisual}
              onChange={(event) =>
                setFilters((prev) => ({ ...prev, showVisual: event.target.checked }))
              }
            />
            Visual
          </label>
          <label>
            <input
              type="checkbox"
              checked={filters.showCollision}
              onChange={(event) =>
                setFilters((prev) => ({ ...prev, showCollision: event.target.checked }))
              }
            />
            Collision
          </label>
          <button type="button" onClick={() => setFrameToken((value) => value + 1)}>
            Frame selection
          </button>
        </div>
      </header>

      {error ? <p className="ms-error">{error}</p> : null}

      <div className="ms-main">
        <ModelTree
          nodes={nodes}
          selectedId={selectedId}
          hiddenNames={hiddenNames}
          onSelect={setSelectedId}
          onToggleHidden={(name) => setHiddenNames((prev) => toggleHidden(prev, name))}
        />
        <div className="ms-viewport-wrap">
          <Viewport
            modelId={props.modelId}
            revisionId={props.revisionId}
            scene={scene}
            filters={filters}
            hiddenNames={hiddenNames}
            selectedId={selectedId}
            frameToken={frameToken}
            onSelect={setSelectedId}
          />
        </div>
        <Inspector structure={revision?.structure ?? null} selectedId={selectedId} />
      </div>

      <DiagnosticsBar diagnostics={revision?.diagnostics ?? []} />
    </div>
  );
}
