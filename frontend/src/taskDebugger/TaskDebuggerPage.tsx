import { useT } from "../i18n";
import { useEffect, useState } from "react";
import { Badge, TaskNav, StudioHeader, Button, Feedback, Form, NumericInput } from "../design";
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
  const t = useT();
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [models, setModels] = useState<ModelOption[]>([]);
  const [modelRevisionId, setModelRevisionId] = useState("");
  const [maxSteps, setMaxSteps] = useState(32);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [snapshot, setSnapshot] = useState<DebugSnapshot | null>(null);
  const [validation, setValidation] = useState<ValidationReport | null>(null);
  const [actionText, setActionText] = useState("");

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
      setActionText((next.actions[0]?.values ?? []).join(", "));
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
      <StudioHeader projectId={props.projectId} />

      <main className="ws-shell task-debugger-layout">
        <header className="ws-header">
          <div>
            <h1>{t("Task Debugger")}</h1>
            <p>
              {t("Single-environment CPU session ·")} <code>{props.revisionId}</code>
            </p>
          </div>
          <TaskNav {...props} current="Debugger" />
        </header>

        {loading ? <Feedback kind="loading">{t("Loading debugger…")}</Feedback> : null}
        {error ? <Feedback kind="error" request>{error}</Feedback> : null}

        {!loading ? (
          <div className="task-debugger-grid">
            <Form className="orbit-stack ws-panel" onSubmit={(event) => event.preventDefault()}>
              <h2>{t("Session")}</h2>
              <p className="ws-muted">
                {t("Select a model to validate the task or step through a CPU session.")}
              </p>

              <label className="binding-field">
                <span>{t("Model revision")}</span>
                <select
                  name="model_revision_id"
                  value={modelRevisionId}
                  disabled={busy}
                  onChange={(event) => {
                    setModelRevisionId(event.target.value);
                    setSessionId(null);
                    setSnapshot(null);
                    setValidation(null);
                  }}
                >
                  <option value="">{t("Select model revision")}</option>
                  {models.map((model) => (
                    <option key={model.revisionId} value={model.revisionId}>
                      {model.modelName} {t("· rev #")}{model.revisionNumber}
                    </option>
                  ))}
                </select>
              </label>
                {!models.length && <Feedback kind="empty"><a href={`/projects/${props.projectId}#models`}>{t("Import a model first")}</a></Feedback>}

              <label className="binding-field">
                <span>{t("Max steps")}</span>
                <NumericInput
                  label={t("Max steps")}
                  name="max_steps"
                  value={maxSteps}
                  min={1}
                  max={64}
                  onChange={(event) => setMaxSteps(Number(event.target.value))}
                />
              </label>

              <div className="task-debugger-actions">
                <Button type="button" onClick={() => void onValidate()} disabled={busy || !modelRevisionId}>
                  {t("Static validation")}
                </Button>
                <Button
                  type="button"
                  variant={sessionId ? "default" : "primary"}
                  onClick={() => void onOpenSession()}
                  disabled={busy || !modelRevisionId}
                >
                  {sessionId ? t("Restart session") : t("Open single-env debug")}
                </Button>
              </div>

              {validation ? (
                <p className="ws-muted" data-testid="debug-validation">
                  {t("Validation:")} {validation.status} {t("· obs")} {validation.observation_dim ?? "—"} {t("· act")}{" "}
                  {validation.action_dim ?? "—"}
                </p>
              ) : null}

              {sessionId ? (
                <>
                  <label className="binding-field">
                    <span>{t("Manual / test actions")}</span>
                    <input
                      name="actions"
                      value={actionText}
                      onChange={(event) => setActionText(event.target.value)}
                    />
                  </label>
                  <div className="task-debugger-actions">
                    <Button type="button" onClick={() => void onReset()} disabled={busy}>
                      {t("Reset")}
                    </Button>
                    <Button type="button" variant="primary" onClick={() => void onStep()} disabled={busy}>
                      {t("Step")}
                    </Button>
                  </div>
                </>
              ) : null}
            </Form>

            <aside className="ws-panel orbit-stack" aria-label={t("Debug readout")}>
              <h2>{t("Step readout")}</h2>
              {!snapshot ? (
                <Feedback kind="empty">{t("Open a single-env debug session to inspect task quantities.")}</Feedback>
              ) : (
                <>
                  <p
                    className="task-debugger-status"
                    data-status={snapshot.status}
                    data-testid="debug-status"
                  >
                    <strong>{t("Status:")} {snapshot.status}</strong>
                    <span>{t("· step")} {snapshot.step}/{snapshot.max_steps}</span>
                    <code>t=
                    {snapshot.sim_time.toFixed(3)}s</code>
                  </p>
                  <p>
                    {t("Observation dim:")} <strong>{snapshot.observation_dim}</strong>
                  </p>
                  {snapshot.stop_reason ? <p>{t("Stop reason:")} {snapshot.stop_reason}</p> : null}
                  {snapshot.non_finite_field ? (
                    <Feedback kind="error">{t("Non-finite field:")} {snapshot.non_finite_field}</Feedback>
                  ) : null}

                  <section>
                    <h3>{t("Commands")} <Badge tone="neutral">{snapshot.commands.length}</Badge></h3>
                    <ul className="task-debugger-list">
                      {snapshot.commands.map((item) => (
                        <li key={`cmd-${item.name}`}>
                          <span>{item.name} <small>({item.component_type})</small></span>
                          <small>dim={item.dim ?? 0}</small>
                          <code>[{(item.values ?? []).join(", ")}]</code>
                        </li>
                      ))}
                    </ul>
                  </section>

                  <section>
                    <h3>{t("Observations")} <Badge tone="neutral">{snapshot.observations.length}</Badge></h3>
                    <ul className="task-debugger-list">
                      {snapshot.observations.map((item) => (
                        <li key={`obs-${item.name}`}>
                          <span>{item.name}</span>
                          <small>dim={item.dim ?? 0}</small>
                          <code>[{(item.values ?? []).map((v) => v.toFixed(3)).join(", ")}]</code>
                        </li>
                      ))}
                    </ul>
                  </section>

                  <section>
                    <h3>{t("Actions")} <Badge tone="neutral">{snapshot.actions.length}</Badge></h3>
                    <ul className="task-debugger-list">
                      {snapshot.actions.map((item) => (
                        <li key={`act-${item.name}`}>
                          <span>{item.name}</span>
                          <small>→ {(item.actuator_names ?? []).join(", ") || "—"}</small>
                          <code>[{(item.values ?? []).join(", ")}]</code>
                        </li>
                      ))}
                    </ul>
                  </section>

                  <section>
                    <h3>{t("Rewards")} <Badge tone="neutral">{snapshot.rewards.length}</Badge></h3>
                    <ul className="task-debugger-list">
                      {snapshot.rewards.map((item) => (
                        <li key={`rew-${item.name}`}>
                          <span>{item.name}</span>
                          <small>{t("value=")}{item.value} {t("× weight=")}{item.weight}</small>
                          <code>= {item.weighted}</code>
                        </li>
                      ))}
                    </ul>
                  </section>

                  <section>
                    <h3>{t("Terminations")} <Badge tone="neutral">{snapshot.terminations.length}</Badge></h3>
                    <ul className="task-debugger-list">
                      {snapshot.terminations.map((item) => (
                        <li key={`term-${item.name}`}>
                          <span>{item.name}</span>
                          <code>{item.triggered ? t("triggered — {0}", item.reason) : t("inactive")}</code>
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
