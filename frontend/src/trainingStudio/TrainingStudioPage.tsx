import "../experimentLayout.css";
import { useEffect, useState } from "react";
import {
  ActionLabel,
  Badge,
  Button,
  Feedback,
  Form,
  NumericInput,
  StudioHeader,
  TaskNav,
} from "../design";
import { useT } from "../i18n";
import { listProjectModels } from "../workspace/api";
import {
  compareRuns,
  createExperiment,
  getRunMetrics,
  listExperiments,
  listRuns,
  pauseRun,
  resumeRun,
  startRun,
  stopRun,
  trainingStudioHref,
} from "./api";
import type { CompareResult, ExperimentRun, ExperimentSpec, RunMetrics } from "./types";

type Props = {
  projectId: string;
  taskId: string;
  revisionId: string;
};

export function TrainingStudioPage(props: Props) {
  const t = useT();
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [experiments, setExperiments] = useState<ExperimentSpec[]>([]);
  const [selectedExpId, setSelectedExpId] = useState("");
  const [runs, setRuns] = useState<ExperimentRun[]>([]);
  const [selectedRunId, setSelectedRunId] = useState("");
  const [metrics, setMetrics] = useState<RunMetrics | null>(null);
  const [pauseWarning, setPauseWarning] = useState<string | null>(null);
  const [compare, setCompare] = useState<CompareResult | null>(null);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [revisionOptions, setRevisionOptions] = useState<Array<{ id: string; name: string }>>([]);
  const [modelRevisionId, setModelRevisionId] = useState("");
  const [name, setName] = useState("experiment");
  const [numEnvs, setNumEnvs] = useState(512);
  const [maxIterations, setMaxIterations] = useState(1000);
  const [saveInterval, setSaveInterval] = useState(50);
  const [seed, setSeed] = useState(42);

  function selectRun(id: string) {
    setSelectedRunId(id);
    setMetrics(null);
    setPauseWarning(null);
  }

  function selectExperiment(id: string) {
    setSelectedExpId(id);
    setRuns([]);
    selectRun("");
    setCompare(null);
  }

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    Promise.all([listExperiments(props.projectId), listProjectModels(props.projectId)])
      .then(([exps, models]) => {
        if (cancelled) return;
        setExperiments(exps);
        const forTask = exps.filter((item) => item.task_revision_id === props.revisionId);
        const initial = forTask[0] ?? exps[0];
        setSelectedExpId(initial?.id ?? "");
        const options = models
          .filter((model) => !model.archived_at && model.revisions[0])
          .map((model) => ({ id: model.revisions[0]!.id, name: model.name }));
        setRevisionOptions(options);
        setModelRevisionId(options[0]?.id ?? "");
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(err instanceof Error ? err.message : "Failed to load training studio");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [props.projectId, props.revisionId]);

  useEffect(() => {
    if (!selectedExpId) {
      setRuns([]);
      return;
    }
    let cancelled = false;
    listRuns(selectedExpId)
      .then((items) => {
        if (cancelled) return;
        setRuns(items);
        selectRun(items[0]?.id ?? "");
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(err instanceof Error ? err.message : "Failed to list runs");
      });
    return () => {
      cancelled = true;
    };
  }, [selectedExpId]);

  useEffect(() => {
    if (!selectedRunId) {
      setMetrics(null);
      return;
    }
    let cancelled = false;
    const tick = () => {
      getRunMetrics(selectedRunId)
        .then((payload) => {
          if (cancelled) return;
          setMetrics(payload);
          setPauseWarning(payload.pause_warning);
          setRuns((prev) =>
            prev.map((run) => (run.id === payload.run.id ? payload.run : run)),
          );
        })
        .catch(() => {
          /* polling soft-fail */
        });
    };
    tick();
    const handle = window.setInterval(tick, 2000);
    return () => {
      cancelled = true;
      window.clearInterval(handle);
    };
  }, [selectedRunId]);

  async function onCreateExperiment() {
    if (!modelRevisionId) {
      setError("Select a model revision for the experiment");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const created = await createExperiment(props.projectId, {
        name,
        model_revision_id: modelRevisionId,
        task_revision_id: props.revisionId,
        num_envs: numEnvs,
        max_iterations: maxIterations,
        save_interval: saveInterval,
        seed,
      });
      const next = await listExperiments(props.projectId);
      setExperiments(next);
      selectExperiment(created.id);
      window.history.replaceState({}, "", trainingStudioHref(props.projectId, props.taskId, props.revisionId));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create experiment");
    } finally {
      setBusy(false);
    }
  }

  async function onStart(kind: "smoke" | "train") {
    if (!selectedExpId) return;
    setBusy(true);
    setError(null);
    setPauseWarning(null);
    try {
      const run = await startRun(selectedExpId, kind);
      const next = await listRuns(selectedExpId);
      setRuns(next);
      selectRun(run.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start run");
    } finally {
      setBusy(false);
    }
  }

  async function onPause() {
    if (!selectedRunId) return;
    setBusy(true);
    setError(null);
    try {
      const result = await pauseRun(selectedRunId);
      setPauseWarning(result.warning);
      setMetrics((prev) => (prev ? { ...prev, run: result.run, pause_warning: result.warning } : prev));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to pause run");
    } finally {
      setBusy(false);
    }
  }

  async function onResume() {
    if (!selectedRunId) return;
    setBusy(true);
    setError(null);
    try {
      const run = await resumeRun(selectedRunId);
      setPauseWarning(null);
      setMetrics((prev) => (prev ? { ...prev, run, pause_warning: null } : prev));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to resume run");
    } finally {
      setBusy(false);
    }
  }

  async function onStop() {
    if (!selectedRunId) return;
    setBusy(true);
    setError(null);
    try {
      const run = await stopRun(selectedRunId);
      setPauseWarning(null);
      setMetrics((prev) => (prev ? { ...prev, run, pause_warning: null } : prev));
      setRuns(await listRuns(selectedExpId));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to stop run");
    } finally {
      setBusy(false);
    }
  }

  async function onCompare() {
    const ids = runs.slice(0, 2).map((run) => run.id);
    if (ids.length < 2) {
      setError("Compare needs at least two runs");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      setCompare(await compareRuns(ids));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to compare runs");
    } finally {
      setBusy(false);
    }
  }

  const rewardSeries = (metrics?.metrics ?? [])
    .map((row) => row.reward)
    .filter((value): value is number => typeof value === "number");
  const lengthSeries = (metrics?.metrics ?? [])
    .map((row) => row.episode_length)
    .filter((value): value is number => typeof value === "number");
  const fpsSeries = (metrics?.metrics ?? [])
    .map((row) => row.fps)
    .filter((value): value is number => typeof value === "number");

  return (
    <div className="ws training-studio" data-testid="training-studio">
      <StudioHeader projectId={props.projectId} />
      <main className="ws-shell experiment-layout training-studio-layout">
        <header className="ws-header">
          <div>
            <h1>{t("Training Studio")}</h1>
            <p className="ws-muted">{t("Smoke run, formal training, live curves, and experiment compare.")}</p>
          </div>
          <TaskNav {...props} current="Training" />
        </header>

        {loading ? <Feedback kind="loading">{t("Loading training studio…")}</Feedback> : null}
        {error ? <Feedback kind="error" request>{error}</Feedback> : null}
        {pauseWarning ? (
          <p className="orbit-feedback" data-kind="error" role="status">
            {t("Pause keeps GPU VRAM allocated (SIGSTOP).")}
          </p>
        ) : null}

        <section className="ws-panel experiment-setup" aria-label={t("Create experiment")}>
          <h2>{t("Create experiment")}</h2>
          <p className="ws-muted">{t("Copies the task revision scene into the run snapshot. No separate environment config.")}</p>
          <Form
            className="orbit-stack"
            onSubmit={(event) => {
              event.preventDefault();
              void onCreateExperiment();
            }}
          >
            <label>
              {t("Name")}
              <input value={name} onChange={(event) => setName(event.target.value)} />
            </label>
            <label>
              {t("Model revision")}
              <input
                value={modelRevisionId}
                onChange={(event) => setModelRevisionId(event.target.value)}
                list="model-revisions"
                placeholder={t("Select model revision…")}
              />
            </label>
            <datalist id="model-revisions">
              {revisionOptions.map(option => <option key={option.id} value={option.id} label={option.name} />)}
            </datalist>
            <div className="training-param-row">
              <label>{t("Num envs")}<NumericInput label={t("Num envs")} value={numEnvs} onChange={(e) => setNumEnvs(Number(e.target.value))} /></label>
              <label>{t("Max iterations")}<NumericInput
                label={t("Max iterations")}
                value={maxIterations}
                onChange={(e) => setMaxIterations(Number(e.target.value))}
              /></label>
            </div>
            <Button type="button" aria-expanded={showAdvanced} onClick={() => setShowAdvanced((value) => !value)}>
              <ActionLabel name={showAdvanced ? "Hide advanced parameters" : "Show advanced parameters"} />
            </Button>
            {showAdvanced ? (
              <div className="training-param-row">
                <label>{t("Save interval")}<NumericInput
                  label={t("Save interval")}
                  value={saveInterval}
                  onChange={(e) => setSaveInterval(Number(e.target.value))}
                /></label>
                <label>{t("Seed")}<NumericInput label={t("Seed")} value={seed} onChange={(e) => setSeed(Number(e.target.value))} /></label>
              </div>
            ) : null}
            <Button type="submit" variant="primary" disabled={busy || loading || !modelRevisionId}>
              <ActionLabel name="Create experiment" />
            </Button>
          </Form>
        </section>

        <div className="experiment-results">
          <section className="ws-panel" aria-label={t("Experiments")}>
            <h2>{t("Experiments")} <Badge tone="violet">{experiments.length}</Badge></h2>
            {experiments.length === 0 ? <Feedback kind="empty">{t("Create an experiment to start a smoke run.")}</Feedback> : null}
            <ul className="orbit-stack experiment-list">
              {experiments.map((exp) => (
                <li key={exp.id}>
                  <Button
                    type="button"
                    className="experiment-choice"
                    aria-pressed={exp.id === selectedExpId}
                    disabled={busy}
                    onClick={() => exp.id !== selectedExpId && selectExperiment(exp.id)}
                  >
                    <strong>{exp.name}</strong> <span>{t("{0} envs · {1} iters", exp.num_envs, exp.max_iterations)}</span>
                  </Button>
                </li>
              ))}
            </ul>
            <div className="training-actions">
              <Button type="button" variant="primary" disabled={busy || !selectedExpId} onClick={() => void onStart("smoke")}>
                <ActionLabel name="Smoke Run" />
              </Button>
              <Button type="button" disabled={busy || !selectedExpId} onClick={() => void onStart("train")}>
                <ActionLabel name="Start training" />
              </Button>
            </div>
          </section>

          <section className="ws-panel" aria-label={t("Runs")}>
            <h2>{t("Runs")} <Badge tone="violet">{runs.length}</Badge></h2>
            {runs.length === 0 ? <Feedback kind="empty">{t("Start a run to collect metrics.")}</Feedback> : null}
            <ul className="orbit-stack experiment-list">
              {runs.map((run) => (
                <li key={run.id}>
                  <button type="button" className="experiment-choice" aria-pressed={run.id === selectedRunId} disabled={busy} onClick={() => run.id !== selectedRunId && selectRun(run.id)}>
                    <Badge tone="violet">{run.kind}</Badge> {run.id.slice(-10)}{" "}
                    <Badge tone={run.status === "failed" ? "yellow" : "neutral"}>{run.status}</Badge>
                  </button>
                </li>
              ))}
            </ul>
            <div className="training-actions">
              <Button type="button" disabled={busy || !selectedRunId} onClick={() => void onPause()}>
                <ActionLabel name="Pause" />
              </Button>
              <Button type="button" disabled={busy || !selectedRunId} onClick={() => void onResume()}>
                <ActionLabel name="Resume" />
              </Button>
              <Button type="button" disabled={busy || !selectedRunId} className="training-stop" onClick={() => void onStop()}>
                <ActionLabel name="Stop" />
              </Button>
              <Button type="button" disabled={busy || runs.length < 2} onClick={() => void onCompare()}>
                <ActionLabel name="Compare experiments" />
              </Button>
            </div>
          </section>

          <section className="ws-panel" aria-label={t("Live metrics")}>
            <h2>{t("Live metrics")}</h2>
            <div className="training-metrics-grid">
              <MetricSpark title={t("Reward")} values={rewardSeries} />
              <MetricSpark title={t("Episode length")} values={lengthSeries} />
              <MetricSpark title={t("FPS")} values={fpsSeries} />
              {metrics && <>
                <div>
                  <h3>{t("Resources")}</h3>
                  <p className="ws-muted">
                    {t(
                      "CPU load {0} / {1} cores",
                      metrics.resources.cpu?.load1 ?? "—",
                      metrics.resources.cpu?.cores ?? "—",
                    )}
                  </p>
                  <p className="ws-muted">
                    {t("Mem avail {0} KiB", metrics.resources.memory?.available_kib ?? "—")}
                  </p>
                  <p className="ws-muted">
                    {t(
                      "GPU {0}% · {1} / {2} MiB",
                      metrics.resources.gpu?.devices?.[0]?.utilization_pct ?? "—",
                      metrics.resources.gpu?.devices?.[0]?.memory_used_mib ?? "—",
                      metrics.resources.gpu?.devices?.[0]?.memory_total_mib ?? "—",
                    )}
                  </p>
                  {metrics.resources.gpu?.error ? (
                    <p className="ws-muted">{metrics.resources.gpu.error}</p>
                  ) : null}
                </div>
                <div>
                  <h3>{t("Checkpoints")}</h3>
                  {metrics.checkpoints.length === 0 ? <p className="ws-muted">{t("No checkpoints yet.")}</p> : null}
                  <ul>
                    {metrics.checkpoints.map((ckpt) => (
                      <li key={ckpt.id}>
                        {t("iter {0}", ckpt.iteration)}
                        {ckpt.verified_finite ? ` ${t("· finite")}` : ""}
                      </li>
                    ))}
                  </ul>
                </div>
                <div className="training-log">
                  <h3>{t("Logs")}</h3>
                  <pre>{(metrics.log_tail ?? []).slice(-40).join("\n") || t("No logs yet.")}</pre>
                </div>
              </>}
            </div>
          </section>

          {compare ? (
            <section className="ws-panel" aria-label={t("Compare")}>
              <h2>{t("Compare")}</h2>
              <ul className="orbit-stack">
                {compare.runs.map((item) => (
                  <li key={String(item.run_id)}>
                    {String(item.run_id)} · {String(item.status)} · {t("Num envs")} {String(item.num_envs)}
                  </li>
                ))}
              </ul>
            </section>
          ) : null}
        </div>
      </main>
    </div>
  );
}

function MetricSpark({ title, values }: { title: string; values: number[] }) {
  const latest = values.length ? values[values.length - 1] : null;
  const max = values.length ? Math.max(...values) : 1;
  const min = values.length ? Math.min(...values) : 0;
  const span = Math.max(max - min, 1e-6);
  return (
    <div className="training-spark">
      <h3>{title}</h3>
      <p className="training-spark-value">{latest == null ? "—" : latest.toFixed(3)}</p>
      <svg viewBox="0 0 100 32" role="img" aria-label={title}>
        <polyline
          fill="none"
          stroke="currentColor"
          strokeWidth="1.5"
          points={values
            .slice(-40)
            .map((value, index, arr) => {
              const x = arr.length <= 1 ? 0 : (index / (arr.length - 1)) * 100;
              const y = 30 - ((value - min) / span) * 28;
              return `${x},${y}`;
            })
            .join(" ")}
        />
      </svg>
    </div>
  );
}
