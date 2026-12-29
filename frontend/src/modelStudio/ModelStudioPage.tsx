import { useT } from "../i18n";
import { ActionLabel, Badge, Brand, Button, Feedback, ProjectLink, ProjectNav } from "../design";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { subscribeAgentEvents } from "../activityCenter/api";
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
import { BlenderPanel } from "./BlenderPanel";
import { DiagnosticsBar } from "./DiagnosticsBar";
import { Inspector } from "./Inspector";
import { ModelTree } from "./ModelTree";
import {
  detectExternalRevisionChange,
  formatUnsavedEdit,
  type RevisionConflict,
  type UnsavedInspectorEdit,
} from "./revisionSync";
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
  const [activeRevisionId, setActiveRevisionId] = useState(props.revisionId);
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
  const [unsavedEdits, setUnsavedEdits] = useState<UnsavedInspectorEdit[]>([]);
  const [revisionConflict, setRevisionConflict] = useState<RevisionConflict | null>(null);
  const [draftResetToken, setDraftResetToken] = useState(0);

  const simEpoch = useRef(0);
  const knownRevisionIdsRef = useRef<Set<string>>(new Set([props.revisionId]));
  const unsavedEditsRef = useRef<UnsavedInspectorEdit[]>([]);
  const localSubmittingRef = useRef(false);
  const activeRevisionIdRef = useRef(props.revisionId);
  const loadedRevisionIdRef = useRef<string | null>(null);
  const historyReadyRef = useRef(false);

  useEffect(() => {
    setActiveRevisionId(props.revisionId);
  }, [props.revisionId]);

  useEffect(() => {
    activeRevisionIdRef.current = activeRevisionId;
  }, [activeRevisionId]);

  useEffect(() => {
    unsavedEditsRef.current = unsavedEdits;
  }, [unsavedEdits]);

  const loadRevisionData = useCallback(
    async (
      targetRevisionId: string,
      opts?: { preserveSelection?: boolean; updateUrl?: boolean },
    ) => {
      const [rev, scn, revisions] = await Promise.all([
        fetchRevision(props.modelId, targetRevisionId),
        fetchScene(props.modelId, targetRevisionId),
        listRevisions(props.modelId),
      ]);
      for (const item of revisions) {
        knownRevisionIdsRef.current.add(item.revision_id);
      }
      knownRevisionIdsRef.current.add(rev.revision_id);
      loadedRevisionIdRef.current = rev.revision_id;
      setRevision(rev);
      setScene(scn);
      setHistory(revisions);
      setDiffTarget(revisions.find((item) => item.revision_id !== targetRevisionId)?.revision_id ?? "");
      if (!opts?.preserveSelection) {
        setSelectedId(null);
        setHiddenNames(new Set());
      }
      setDiff(null);
      if (opts?.updateUrl) {
        window.history.replaceState({}, "", `/models/${props.modelId}/revisions/${targetRevisionId}`);
      }
    },
    [props.modelId],
  );

  useEffect(() => {
    if (loadedRevisionIdRef.current === activeRevisionId) {
      return;
    }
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
    setRevisionConflict(null);
    simEpoch.current += 1;
    historyReadyRef.current = false;
    knownRevisionIdsRef.current = new Set([activeRevisionId]);

    void (async () => {
      try {
        const [rev, scn, revisions] = await Promise.all([
          fetchRevision(props.modelId, activeRevisionId),
          fetchScene(props.modelId, activeRevisionId),
          listRevisions(props.modelId),
        ]);
        if (cancelled) return;
        const known = new Set<string>([activeRevisionId, rev.revision_id]);
        for (const item of revisions) {
          known.add(item.revision_id);
        }
        knownRevisionIdsRef.current = known;
        historyReadyRef.current = true;
        loadedRevisionIdRef.current = rev.revision_id;
        setRevision(rev);
        setScene(scn);
        setHistory(revisions);
        setDiffTarget(revisions.find((item) => item.revision_id !== activeRevisionId)?.revision_id ?? "");
      } catch (err) {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : String(err));
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [props.modelId, activeRevisionId]);

  const handleIncomingRevision = useCallback(
    async (
      incomingRevisionId: string,
      meta?: { revisionNumber?: number | null; actor?: string | null; action?: string | null },
    ) => {
      if (!historyReadyRef.current) {
        return;
      }
      const decision = detectExternalRevisionChange({
        currentRevisionId: activeRevisionIdRef.current,
        knownRevisionIds: knownRevisionIdsRef.current,
        incomingRevisionId,
        incomingRevisionNumber: meta?.revisionNumber ?? null,
        actor: meta?.actor ?? null,
        action: meta?.action ?? null,
        localSubmitting: localSubmittingRef.current,
        unsavedEdits: unsavedEditsRef.current,
      });
      if (decision.kind === "ignore") {
        return;
      }
      if (decision.kind === "conflict") {
        setRevisionConflict(decision.conflict);
        // Refresh history list only; never overwrite revision, scene, or unsaved inspector input.
        void listRevisions(props.modelId)
          .then((revisions) => {
            setHistory(revisions);
            const matched = revisions.find((item) => item.revision_id === incomingRevisionId);
            if (matched) {
              setRevisionConflict((current) =>
                current && current.latestRevisionId === incomingRevisionId
                  ? { ...current, latestRevisionNumber: matched.revision_number }
                  : current,
              );
            }
          })
          .catch(() => {});
        return;
      }
      try {
        knownRevisionIdsRef.current.add(decision.revisionId);
        activeRevisionIdRef.current = decision.revisionId;
        await loadRevisionData(decision.revisionId, {
          preserveSelection: true,
          updateUrl: true,
        });
        setActiveRevisionId(decision.revisionId);
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      }
    },
    [loadRevisionData, props.modelId],
  );

  useEffect(() => {
    let disposed = false;
    const unsubscribe = subscribeAgentEvents(
      (event) => {
        if (disposed || event.type !== "model.updated") return;
        const payload = event.payload;
        if (payload.model_id !== props.modelId) return;
        const incomingId = typeof payload.revision_id === "string" ? payload.revision_id : "";
        if (!incomingId) return;
        void handleIncomingRevision(incomingId, {
          actor: typeof payload.actor === "string" ? payload.actor : null,
          action: typeof payload.action === "string" ? payload.action : null,
        });
      },
      { eventTypes: ["model.updated"] },
    );

    const pollTimer = window.setInterval(() => {
      if (disposed || localSubmittingRef.current) return;
      void listRevisions(props.modelId)
        .then((revisions) => {
          if (disposed || revisions.length === 0) return;
          const newest = revisions.reduce((best, item) =>
            item.revision_number > best.revision_number ? item : best,
          );
          if (!knownRevisionIdsRef.current.has(newest.revision_id)) {
            void handleIncomingRevision(newest.revision_id, {
              revisionNumber: newest.revision_number,
            });
          }
        })
        .catch(() => {});
    }, 5000);

    return () => {
      disposed = true;
      unsubscribe();
      window.clearInterval(pollTimer);
    };
  }, [handleIncomingRevision, props.modelId]);

  useEffect(() => {
    if (mode !== "simulation" || sim?.status !== "playing" || simBusy) return;
    const epoch = simEpoch.current;
    const { steps: stepsPerTick, intervalMs } = playTickPlan(sim.speed || 1);
    const timer = window.setInterval(() => {
      void stepSimulation(props.modelId, activeRevisionId, stepsPerTick)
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
  }, [mode, sim?.status, sim?.speed, simBusy, props.modelId, activeRevisionId]);

  const nodes = useMemo(
    () => (revision ? buildTreeNodes(revision.structure) : []),
    [revision],
  );

  function navigateToRevision(revisionId: string) {
    window.location.assign(`/models/${props.modelId}/revisions/${revisionId}`);
  }

  async function onOverride(draft: OverrideDraft) {
    localSubmittingRef.current = true;
    setBusy(true);
    setError(null);
    try {
      // Instant recompile via dry-run preview, then commit a new immutable revision.
      await createOverrideRevision(props.modelId, activeRevisionId, [draft], true);
      const committed = await createOverrideRevision(props.modelId, activeRevisionId, [draft], false);
      knownRevisionIdsRef.current.add(committed.revision_id);
      setRedoRevisionId(null);
      navigateToRevision(committed.revision_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setBusy(false);
      localSubmittingRef.current = false;
    }
  }

  async function onReloadLatestRevision() {
    if (!revisionConflict) return;
    const targetId = revisionConflict.latestRevisionId;
    setBusy(true);
    setError(null);
    try {
      knownRevisionIdsRef.current.add(targetId);
      setRevisionConflict(null);
      setUnsavedEdits([]);
      setDraftResetToken((token) => token + 1);
      activeRevisionIdRef.current = targetId;
      await loadRevisionData(targetId, { preserveSelection: true, updateUrl: true });
      setActiveRevisionId(targetId);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  function onKeepLocalEdits() {
    if (!revisionConflict) return;
    knownRevisionIdsRef.current.add(revisionConflict.latestRevisionId);
    setRevisionConflict(null);
  }

  async function onUndo() {
    const parentId = revision?.parent_revision_id;
    if (!parentId) {
      return;
    }
    setBusy(true);
    setError(null);
    try {
      setRedoRevisionId(activeRevisionId);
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
      setDiff(await diffRevisions(props.modelId, activeRevisionId, diffTarget));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function onRollback(targetRevisionId: string) {
    localSubmittingRef.current = true;
    setBusy(true);
    setError(null);
    try {
      const result = await rollbackRevision(props.modelId, activeRevisionId, targetRevisionId);
      knownRevisionIdsRef.current.add(result.revision_id);
      navigateToRevision(result.revision_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setBusy(false);
      localSubmittingRef.current = false;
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
          const paused = await pauseSimulation(props.modelId, activeRevisionId);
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
      const created = await createSimulation(props.modelId, activeRevisionId);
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
        {scene?.project_id && <ProjectLink projectId={scene.project_id} />}
        <div className="ms-title">
          <h1><ActionLabel name="Model Studio" /></h1>
          {revision && <Badge tone="neutral">r{revision.revision_number}</Badge>}
          <span data-testid="studio-mode" data-mode={mode}>
            <Badge tone={mode === "simulation" ? "lime" : "neutral"}><ActionLabel name={mode === "simulation" ? "Physics simulation" : "Static preview"} /></Badge>
          </span>
          {revision ? <p title={`${props.modelId} / ${activeRevisionId}`}>
            {revision.name}
          </p> : !error && <Feedback kind="loading">{t("Loading…")}</Feedback>}
        </div>
        <ProjectNav projectId={scene?.project_id} />
      </header>

      {revisionConflict ? (
        <div
          className="ms-conflict"
          role="alert"
          data-testid="revision-conflict-banner"
        >
          <div className="ms-conflict-text">
            <strong>
              <Badge tone="yellow">{t("Revision conflict")}</Badge>{" "}
              {t(
                "Model updated in the background ({0}). Your unsaved inspector input was preserved.",
                revisionConflict.latestRevisionNumber
                  ? `r${revisionConflict.latestRevisionNumber}`
                  : revisionConflict.latestRevisionId.slice(-8),
              )}
              {revisionConflict.actor ? ` · ${revisionConflict.actor.toUpperCase()}` : ""}
            </strong>
            <span className="ms-muted">
              {t("Unsaved local edits:")}{" "}
              {revisionConflict.unsavedEdits.map(formatUnsavedEdit).join(", ")}
            </span>
          </div>
          <div className="ms-conflict-actions">
            <Button
              type="button"
              variant="primary"
              disabled={busy}
              onClick={() => void onReloadLatestRevision()}
            >
              <ActionLabel name="Reload latest revision" />
            </Button>
            <Button
              type="button"
              disabled={busy}
              onClick={onKeepLocalEdits}
            >
              <ActionLabel name="Keep local edits" />
            </Button>
          </div>
        </div>
      ) : null}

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
            revisionId={activeRevisionId}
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
            onPlay={() => void runSim(() => playSimulation(props.modelId, activeRevisionId, sim?.speed ?? 1))}
            onPause={() => void runSim(() => pauseSimulation(props.modelId, activeRevisionId))}
            onReset={() => void runSim(() => resetSimulation(props.modelId, activeRevisionId))}
            onStep={() => void runSim(() => stepSimulation(props.modelId, activeRevisionId))}
            onSpeed={(speed) =>
              void runSim(() => controlSimulation(props.modelId, activeRevisionId, { speed }))
            }
            onActuator={(name, ctrl) =>
              void runSim(() =>
                controlSimulation(props.modelId, activeRevisionId, { actuators: [{ name, ctrl }] }),
              )
            }
            onForce={(body, force, torque) =>
              void runSim(() =>
                controlSimulation(props.modelId, activeRevisionId, {
                  forces: [{ body, force, torque }],
                }),
              )
            }
          />
          <BlenderPanel
            modelId={props.modelId}
            revisionId={activeRevisionId}
            disabled={busy}
            onApplied={(revisionId) => {
              knownRevisionIdsRef.current.add(revisionId);
              navigateToRevision(revisionId);
            }}
          />
          <Inspector
            structure={revision?.structure ?? null}
            selectedId={selectedId}
            disabled={busy}
            conflictActive={revisionConflict !== null}
            draftResetToken={draftResetToken}
            onDirtyChange={setUnsavedEdits}
            onOverride={(draft) => void onOverride(draft)}
          />
          <aside className="ms-history" data-testid="revision-history">
            <h2>{t("Revisions")}</h2>
            <ul>
              {history.map((item) => (
                <li key={item.revision_id}>
                  <Button
                    type="button"
                    aria-current={item.revision_id === activeRevisionId ? "page" : undefined}
                    disabled={busy || item.revision_id === activeRevisionId}
                    onClick={() => navigateToRevision(item.revision_id)}
                  >
                    r{item.revision_number}
                  </Button>
                  {item.revision_id !== activeRevisionId && (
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
                      .filter((item) => item.revision_id !== activeRevisionId)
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
              <code>{activeRevisionId}</code>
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
