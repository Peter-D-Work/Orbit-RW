import { useT } from "../i18n";
import { ActionLabel, Badge, Brand, Button, Feedback, ProjectNav } from "../design";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  SimulationRequestError,
  controlSimulation,
  createOverrideRevision,
  createSimulation,
  diffRevisions,
  fetchRevision,
  fetchScene,
  listRevisions,
  pauseSimulation,
  playSimulation,
  resetSimulation,
  rollbackRevision,
  stepSimulation,
} from "./api";
import { DiagnosticsBar } from "./DiagnosticsBar";
import { Inspector } from "./Inspector";
import { ModelTree } from "./ModelTree";
import { SimulationPanel } from "./SimulationPanel";
import { buildTreeNodes } from "./selection";
import { type StudioMode, playTickPlan } from "./simMode";
import type { ModelRevision, ModelScene, RevisionDiff, RevisionSummary, SelectionId, SimulationState } from "./types";
import type { OverrideDraft } from "./undoStack";
import { Viewport } from "./Viewport";
import { toggleHidden, type LayerFilters } from "./visibility";

type ModelStudioPageProps = {
  modelId: string;
  revisionId: string;
};

export function ModelStudioPage(props: ModelStudioPageProps) {
  const t = useT();
  const [focused, setFocused] = useState(false);
  const [revision, setRevision] = useState<ModelRevision | null>(null);
  const [scene, setScene] = useState<ModelScene | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<SelectionId | null>(null);
  const [hiddenNames, setHiddenNames] = useState<Set<string>>(() => new Set());
  const [filters, setFilters] = useState<LayerFilters>({ showVisual: true, showCollision: true });
  const [frameToken, setFrameToken] = useState(0);
  const [busy, setBusy] = useState(false);
  const [history, setHistory] = useState<RevisionSummary[]>([]);
  const [diff, setDiff] = useState<RevisionDiff | null>(null);
  const [diffTarget, setDiffTarget] = useState<string>("");
  const [redoRevisionId, setRedoRevisionId] = useState<string | null>(null);
  const [mode, setMode] = useState<StudioMode>("static");
  const [sim, setSim] = useState<SimulationState | null>(null);
  const [simError, setSimError] = useState<string | null>(null);
  const [simBusy, setSimBusy] = useState(false);
  const simEpoch = useRef(0);

  useEffect(() => {
    let cancelled = false;
    setError(null);
    setRevision(null);
    setScene(null);
    setSelectedId(null);
    setHiddenNames(new Set());
    setDiff(null);
    setMode("static");
    setSim(null);
    setSimError(null);
    simEpoch.current += 1;

    void (async () => {
      try {
        const [rev, scn, revisions] = await Promise.all([
          fetchRevision(props.modelId, props.revisionId),
          fetchScene(props.modelId, props.revisionId),
          listRevisions(props.modelId),
        ]);
        if (cancelled) return;
        setRevision(rev);
        setScene(scn);
        setHistory(revisions);
        setDiffTarget(revisions.find((item) => item.revision_id !== props.revisionId)?.revision_id ?? "");
      } catch (err) {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : String(err));
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [props.modelId, props.revisionId]);

  useEffect(() => {
    if (mode !== "simulation" || sim?.status !== "playing" || simBusy) return;
    const epoch = simEpoch.current;
    const { steps: stepsPerTick, intervalMs } = playTickPlan(sim.speed || 1);
    const timer = window.setInterval(() => {
      void stepSimulation(props.modelId, props.revisionId, stepsPerTick)
        .then((next) => {
          if (simEpoch.current === epoch) setSim(next);
        })
        .catch((err: unknown) => {
          if (simEpoch.current !== epoch) return;
          setSimError(err instanceof Error ? err.message : String(err));
          setSim((current) => (current ? { ...current, status: "stopped" } : current));
        });
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [mode, sim?.status, sim?.speed, simBusy, props.modelId, props.revisionId]);

  const nodes = useMemo(
    () => (revision ? buildTreeNodes(revision.structure) : []),
    [revision],
  );

  function navigateToRevision(revisionId: string) {
    window.location.assign(`/models/${props.modelId}/revisions/${revisionId}`);
  }

  async function onOverride(draft: OverrideDraft) {
    setBusy(true);
    setError(null);
    try {
      // Instant recompile via dry-run preview, then commit a new immutable revision.
      await createOverrideRevision(props.modelId, props.revisionId, [draft], true);
      const committed = await createOverrideRevision(props.modelId, props.revisionId, [draft], false);
      setRedoRevisionId(null);
      navigateToRevision(committed.revision_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setBusy(false);
    }
  }

  async function onUndo() {
    const parentId = revision?.parent_revision_id;
    if (!parentId) {
      return;
    }
    setBusy(true);
    setError(null);
    try {
      setRedoRevisionId(props.revisionId);
      navigateToRevision(parentId);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setBusy(false);
    }
  }

  function onRedo() {
    if (!redoRevisionId) {
      return;
    }
    const target = redoRevisionId;
    setRedoRevisionId(null);
    navigateToRevision(target);
  }

  async function onShowDiff() {
    if (!diffTarget) {
      return;
    }
    setBusy(true);
    setError(null);
    try {
      setDiff(await diffRevisions(props.modelId, props.revisionId, diffTarget));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function onRollback(targetRevisionId: string) {
    setBusy(true);
    setError(null);
    try {
      const result = await rollbackRevision(props.modelId, props.revisionId, targetRevisionId);
      navigateToRevision(result.revision_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setBusy(false);
    }
  }

  async function runSim(action: () => Promise<SimulationState>) {
    const epoch = ++simEpoch.current;
    setSimBusy(true);
    setSimError(null);
    try {
      const next = await action();
      if (simEpoch.current === epoch) setSim(next);
    } catch (err) {
      if (simEpoch.current !== epoch) return;
      setSimError(err instanceof Error ? err.message : String(err));
      if (err instanceof SimulationRequestError && err.status === 409) {
        setSim((current) => (current ? { ...current, status: "stopped" } : current));
      }
    } finally {
      if (simEpoch.current === epoch) setSimBusy(false);
    }
  }

  async function onMode(next: StudioMode) {
    if (next === mode) return;
    setSimError(null);
    if (next === "static") {
      const epoch = ++simEpoch.current;
      if (sim?.status === "playing") {
        try {
          const paused = await pauseSimulation(props.modelId, props.revisionId);
          if (simEpoch.current === epoch) setSim(paused);
        } catch (err) {
          if (simEpoch.current === epoch) {
            setSimError(err instanceof Error ? err.message : String(err));
          }
        }
      }
      setMode("static");
      return;
    }
    const epoch = ++simEpoch.current;
    setMode("simulation");
    setSimBusy(true);
    try {
      const created = await createSimulation(props.modelId, props.revisionId);
      if (simEpoch.current === epoch) setSim(created);
    } catch (err) {
      if (simEpoch.current === epoch) {
        setSim(null);
        setSimError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (simEpoch.current === epoch) setSimBusy(false);
    }
  }

  return (
    <div className="ms-root" data-focused={focused} data-testid="model-studio">
      <header className="ms-header">
        <Brand />
        <div className="ms-title">
          <h1><ActionLabel name="Model Studio" /></h1>
          {revision && <Badge tone="neutral">r{revision.revision_number}</Badge>}
          <span data-testid="studio-mode" data-mode={mode}>
            <Badge tone={mode === "simulation" ? "lime" : "neutral"}><ActionLabel name={mode === "simulation" ? "Physics simulation" : "Static preview"} /></Badge>
          </span>
          {revision ? <p title={`${props.modelId} / ${props.revisionId}`}>
            {revision.name}
          </p> : !error && <Feedback kind="loading">{t("Loading…")}</Feedback>}
        </div>
        <ProjectNav projectId={scene?.project_id} />
      </header>

      {error ? <Feedback kind="error" request>{error}</Feedback> : null}

      <main className="ms-main">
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
            liveBodies={mode === "simulation" ? (sim?.bodies ?? null) : null}
            onSelect={setSelectedId}
          />
        </div>
        <div className="ms-tools">
          <SimulationPanel
            mode={mode}
            session={sim}
            bodies={scene?.bodies ?? []}
            busy={simBusy}
            error={simError}
            onMode={(next) => void onMode(next)}
            onPlay={() => void runSim(() => playSimulation(props.modelId, props.revisionId, sim?.speed ?? 1))}
            onPause={() => void runSim(() => pauseSimulation(props.modelId, props.revisionId))}
            onReset={() => void runSim(() => resetSimulation(props.modelId, props.revisionId))}
            onStep={() => void runSim(() => stepSimulation(props.modelId, props.revisionId))}
            onSpeed={(speed) =>
              void runSim(() => controlSimulation(props.modelId, props.revisionId, { speed }))
            }
            onActuator={(name, ctrl) =>
              void runSim(() =>
                controlSimulation(props.modelId, props.revisionId, { actuators: [{ name, ctrl }] }),
              )
            }
            onForce={(body, force, torque) =>
              void runSim(() =>
                controlSimulation(props.modelId, props.revisionId, {
                  forces: [{ body, force, torque }],
                }),
              )
            }
          />
          <Inspector
            structure={revision?.structure ?? null}
            selectedId={selectedId}
            disabled={busy}
            onOverride={(draft) => void onOverride(draft)}
          />
          <aside className="ms-history" data-testid="revision-history">
            <h2>{t("Revisions")}</h2>
            <ul>
              {history.map((item) => (
                <li key={item.revision_id}>
                  <Button
                    type="button"
                    aria-current={item.revision_id === props.revisionId ? "page" : undefined}
                    disabled={busy || item.revision_id === props.revisionId}
                    onClick={() => navigateToRevision(item.revision_id)}
                  >
                    r{item.revision_number}
                  </Button>
                  {item.revision_id !== props.revisionId && (
                    <Button disabled={busy} onClick={() => void onRollback(item.revision_id)}>
                      {t("Rollback")}
                    </Button>
                  )}
                </li>
              ))}
            </ul>
            {history.length > 1 && (
              <div className="ms-diff-controls">
                <label>
                  {t("Diff against")}
                  <select
                    value={diffTarget}
                    onChange={(event) => { setDiff(null); setDiffTarget(event.target.value); }}
                    disabled={busy}
                  >
                    <option value="">{t("Select…")}</option>
                    {history
                      .filter((item) => item.revision_id !== props.revisionId)
                      .map((item) => (
                        <option key={item.revision_id} value={item.revision_id}>
                          r{item.revision_number}
                        </option>
                      ))}
                  </select>
                </label>
                <Button type="button" disabled={busy || !diffTarget} onClick={() => void onShowDiff()}>
                  {t("Show Diff")}
                </Button>
              </div>
            )}
            {diff ? (
              <div className="ms-diff" data-testid="revision-diff">
                <p>
                  {t("Diff")} {diff.from_revision_id.slice(-6)} → {diff.to_revision_id.slice(-6)}
                </p>
                <p>{t("Added:")} {diff.added.length}</p>
                <ul>
                  {diff.added.map((item) => (
                    <li key={`a-${item.target_type}-${item.target_name}-${item.attribute}`}>
                      + {item.target_type}.{item.target_name}.{item.attribute} = {String(item.value)}
                    </li>
                  ))}
                </ul>
                <p>{t("Changed:")} {diff.changed.length}</p>
                <ul>
                  {diff.changed.map((item) => (
                    <li key={`c-${item.target_type}-${item.target_name}-${item.attribute}`}>
                      ~ {item.target_type}.{item.target_name}.{item.attribute}: {String(item.from_value)} →{" "}
                      {String(item.to_value)}
                    </li>
                  ))}
                </ul>
                <p>{t("Removed:")} {diff.removed.length}</p>
                <ul>
                  {diff.removed.map((item) => (
                    <li key={`r-${item.target_type}-${item.target_name}-${item.attribute}`}>
                      - {item.target_type}.{item.target_name}.{item.attribute}
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}
            <details className="ms-ids">
              <summary>{t("Identifiers")}</summary>
              <code>{props.modelId}</code>
              <code>{props.revisionId}</code>
            </details>
          </aside>
        </div>
      </main>

      <footer className="ms-dock">
        <div className="ms-toolbar">
          <label>
            <input
              type="checkbox"
              checked={filters.showVisual}
              onChange={(event) =>
                setFilters((prev) => ({ ...prev, showVisual: event.target.checked }))
              }
            />
            <ActionLabel name="Visual" />
          </label>
          <label>
            <input
              type="checkbox"
              checked={filters.showCollision}
              onChange={(event) =>
                setFilters((prev) => ({ ...prev, showCollision: event.target.checked }))
              }
            />
            <ActionLabel name="Collision" />
          </label>
          <Button type="button" onClick={() => setFrameToken((value) => value + 1)}>
            <ActionLabel name={selectedId?.startsWith("geoms:") || selectedId?.startsWith("bodies:") ? "Frame selection" : "Fit model"} />
          </Button>
          <Button
            type="button"
            data-testid="undo-button"
            disabled={busy || !revision?.parent_revision_id}
            onClick={() => void onUndo()}
          >
            <ActionLabel name="Undo" />
          </Button>
          <Button
            type="button"
            data-testid="redo-button"
            disabled={busy || !redoRevisionId}
            onClick={onRedo}
          >
            <ActionLabel name="Redo" />
          </Button>
          <Button aria-pressed={focused} onClick={() => setFocused(!focused)}>
            <ActionLabel name={focused ? "Show panels" : "Hide panels"} />
          </Button>
        </div>
        <DiagnosticsBar diagnostics={revision?.diagnostics ?? []} />
      </footer>
    </div>
  );
}
