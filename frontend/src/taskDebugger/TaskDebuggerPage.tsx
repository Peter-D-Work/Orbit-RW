import { useEffect, useState } from "react";
import { Brand, Button, Feedback, Form, NumericInput, ProjectNav } from "../design";
import { validateTaskRevision } from "../taskStudio/api";
import type { ValidationReport } from "../taskStudio/types";
import { listProjectModels } from "../workspace/api";
import { openDebugSession, resetDebugSession, stepDebugSession, taskDebuggerHref } from "./api";
import type { DebugSnapshot, ModelOption } from "./types";

type Props = {
  projectId: string;
  taskId: string;
  revisionId: string;
};

export function TaskDebuggerPage(props: Props) {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [models, setModels] = useState<ModelOption[]>([]);
  const [modelRevisionId, setModelRevisionId] = useState("");
  const [maxSteps, setMaxSteps] = useState(32);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [snapshot, setSnapshot] = useState<DebugSnapshot | null>(null);
  const [validation, setValidation] = useState<ValidationReport | null>(null);
  const [actionText, setActionText] = useState("0,0");

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    listProjectModels(props.projectId)
      .then((items) => {
        if (cancelled) return;
        const options: ModelOption[] = [];
        for (const model of items) {
          const latest = model.revisions[0];
          if (!latest || model.archived_at) continue;
          options.push({
            modelId: model.id,
            modelName: model.name,
            revisionId: latest.id,
            revisionNumber: latest.revision_number,
          });
        }
        setModels(options);
        setModelRevisionId(options[0]?.revisionId ?? "");
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(err instanceof Error ? err.message : "Failed to load models");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [props.projectId]);

  function parseActions(): number[] | undefined {
    const parts = actionText
      .split(/[\s,]+/)
      .map((item) => item.trim())
      .filter(Boolean);
    if (parts.length === 0) return undefined;
    return parts.map((item) => Number(item));
  }

  async function onValidate() {
    if (!modelRevisionId) {
      setError("Select a model revision for static validation");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const report = await validateTaskRevision(props.taskId, props.revisionId, modelRevisionId);
      setValidation(report);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Validation failed");
    } finally {
      setBusy(false);
    }
  }

  async function onOpenSession() {
    if (!modelRevisionId) {
      setError("Select a model revision for single-environment debug");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const next = await openDebugSession(props.taskId, props.revisionId, modelRevisionId, maxSteps);
      setSessionId(next.session_id);
      setSnapshot(next);
      window.history.replaceState(
        {},
        "",
        taskDebuggerHref(props.projectId, props.taskId, props.revisionId),
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to open debug session");
    } finally {
      setBusy(false);
    }
  }

  async function onReset() {
    if (!sessionId) return;
    setBusy(true);
    setError(null);
    try {
      setSnapshot(await resetDebugSession(sessionId));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Reset failed");
    } finally {
      setBusy(false);
    }
  }

  async function onStep() {
    if (!sessionId) return;
    setBusy(true);
    setError(null);
    try {
      setSnapshot(await stepDebugSession(sessionId, 1, parseActions()));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Step failed");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="ws task-debugger" data-testid="task-debugger">
      <header className="ws-bar">
        <Brand />
        <ProjectNav projectId={props.projectId} />
      </header>

      <main className="ws-shell task-debugger-layout">
        <header className="ws-header">
          <div>
            <h1>Task Debugger</h1>
            <p>
              Single-environment CPU rollout for commands, observations, actions, rewards, and
              terminations · <code>{props.revisionId}</code>
            </p>
          </div>
          <a href={`/projects/${props.projectId}`}>Back to project</a>
        </header>

        {loading ? <Feedback kind="loading">Loading debugger…</Feedback> : null}
        {error ? <Feedback kind="error">{error}</Feedback> : null}

        {!loading ? (
          <div className="task-debugger-grid">
            <Form className="orbit-stack ws-panel" onSubmit={(event) => event.preventDefault()}>
              <h2>Actions</h2>
              <p className="ws-muted">
                Static validation, single-env debug, GPU smoke, and formal training stay separate.
                GPU smoke and formal training belong to Experiment Manager (PET-43) and cannot start
                here.
              </p>

              <label className="binding-field">
                <span>Model revision</span>
                <select
                  name="model_revision_id"
                  value={modelRevisionId}
                  onChange={(event) => setModelRevisionId(event.target.value)}
                >
                  <option value="">Select model revision</option>
                  {models.map((model) => (
                    <option key={model.revisionId} value={model.revisionId}>
                      {model.modelName} · rev #{model.revisionNumber}
                    </option>
                  ))}
                </select>
              </label>

              <label className="binding-field">
                <span>Max steps</span>
                <NumericInput
                  label="Max steps"
                  name="max_steps"
                  value={maxSteps}
                  min={1}
                  max={64}
                  onChange={(event) => setMaxSteps(Number(event.target.value))}
                />
              </label>

              <div className="task-debugger-actions">
                <Button type="button" onClick={() => void onValidate()} disabled={busy || !modelRevisionId}>
                  Static validation
                </Button>
                <Button
                  type="button"
                  variant="primary"
                  onClick={() => void onOpenSession()}
                  disabled={busy || !modelRevisionId}
                >
                  Open single-env debug
                </Button>
                <Button type="button" disabled title="Owned by Experiment Manager (PET-43)">
                  GPU smoke (unavailable)
                </Button>
                <Button type="button" disabled title="Owned by Experiment Manager (PET-43)">
                  Formal training (unavailable)
                </Button>
              </div>

              {validation ? (
                <p className="ws-muted" data-testid="debug-validation">
                  Validation: {validation.status} · obs {validation.observation_dim ?? "—"} · act{" "}
                  {validation.action_dim ?? "—"}
                </p>
              ) : null}

              {sessionId ? (
                <>
                  <label className="binding-field">
                    <span>Manual / test actions</span>
                    <input
                      name="actions"
                      value={actionText}
                      onChange={(event) => setActionText(event.target.value)}
                      placeholder="0,0"
                    />
                  </label>
                  <div className="task-debugger-actions">
                    <Button type="button" onClick={() => void onReset()} disabled={busy}>
                      Reset
                    </Button>
                    <Button type="button" variant="primary" onClick={() => void onStep()} disabled={busy}>
                      Step
                    </Button>
                  </div>
                </>
              ) : null}
            </Form>

            <aside className="ws-panel orbit-stack" aria-label="Debug readout">
              <h2>Step readout</h2>
              {!snapshot ? (
                <Feedback kind="empty">Open a single-env debug session to inspect task quantities.</Feedback>
              ) : (
                <>
                  <p
                    className="task-debugger-status"
                    data-status={snapshot.status}
                    data-testid="debug-status"
                  >
                    Status: {snapshot.status} · step {snapshot.step}/{snapshot.max_steps} · t=
                    {snapshot.sim_time.toFixed(3)}s
                  </p>
                  <p>
                    Observation dim: <strong>{snapshot.observation_dim}</strong>
                  </p>
                  {snapshot.stop_reason ? <p>Stop reason: {snapshot.stop_reason}</p> : null}
                  {snapshot.non_finite_field ? (
                    <Feedback kind="error">Non-finite field: {snapshot.non_finite_field}</Feedback>
                  ) : null}

                  <section>
                    <h3>Commands</h3>
                    <ul className="task-debugger-list">
                      {snapshot.commands.map((item) => (
                        <li key={`cmd-${item.name}`}>
                          {item.name} ({item.component_type}) dim={item.dim ?? 0} [{(item.values ?? []).join(", ")}]
                        </li>
                      ))}
                    </ul>
                  </section>

                  <section>
                    <h3>Observations</h3>
                    <ul className="task-debugger-list">
                      {snapshot.observations.map((item) => (
                        <li key={`obs-${item.name}`}>
                          {item.name} dim={item.dim ?? 0} [{(item.values ?? []).map((v) => v.toFixed(3)).join(", ")}]
                        </li>
                      ))}
                    </ul>
                  </section>

                  <section>
                    <h3>Actions</h3>
                    <ul className="task-debugger-list">
                      {snapshot.actions.map((item) => (
                        <li key={`act-${item.name}`}>
                          {item.name} → {(item.actuator_names ?? []).join(", ") || "—"} [
                          {(item.values ?? []).join(", ")}]
                        </li>
                      ))}
                    </ul>
                  </section>

                  <section>
                    <h3>Rewards</h3>
                    <ul className="task-debugger-list">
                      {snapshot.rewards.map((item) => (
                        <li key={`rew-${item.name}`}>
                          {item.name} value={item.value} × weight={item.weight} = {item.weighted}
                        </li>
                      ))}
                    </ul>
                  </section>

                  <section>
                    <h3>Terminations</h3>
                    <ul className="task-debugger-list">
                      {snapshot.terminations.map((item) => (
                        <li key={`term-${item.name}`}>
                          {item.name}: {item.triggered ? `triggered — ${item.reason}` : "inactive"}
                        </li>
                      ))}
                    </ul>
                  </section>
                </>
              )}
            </aside>
          </div>
        ) : null}
      </main>
    </div>
  );
}
