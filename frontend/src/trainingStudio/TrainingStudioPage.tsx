import { readTrainingSelection, trainingQuery } from "../design/useTrainingContext";
import "../experimentLayout.css";
import { useEffect, useRef, useState } from "react";
import {
  ActionLabel,
  Badge,
  Button,
  Feedback,
  Form,
  NumericInput,
} from "../design";
import { TaskContext } from "../design/TaskContext";
import { SystemResources } from "./SystemResources";
import { MetricChart } from "./MetricChart";
import { evaluationLabHref } from "../evaluationLab/api";
import { useLanguage, useT } from "../i18n";
import { listProjectModels } from "../workspace/api";
import {
  compareRuns,
  createExperiment,
  getRunMetrics,
  listAlgorithmProfiles,
  listExperiments,
  listRuns,
  listTeachers,
  pauseRun,
  resumeRun,
  startRun,
  stopRun,
  type DistillationTeacherOption,
} from "./api";
import type { AlgorithmProfile, CompareResult, ExperimentRun, ExperimentSpec, RunMetrics } from "./types";

type Props = {
  projectId: string;
  taskId: string;
  revisionId: string;
};

export function TrainingStudioPage(props: Props) {
  const t = useT();
  const { language } = useLanguage();
  const runDialog = useRef<HTMLDialogElement>(null);
  const [creating, setCreating] = useState(false);
  const [loadingRuns, setLoadingRuns] = useState(false);
  const [stale, setStale] = useState(false);
  const [compareId, setCompareId] = useState("");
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
  const [algorithmProfiles, setAlgorithmProfiles] = useState<AlgorithmProfile[]>([]);
  const [algorithmProfileId, setAlgorithmProfileId] = useState("ppo_default");
  const [teachers, setTeachers] = useState<DistillationTeacherOption[]>([]);
  const [teacherRows, setTeacherRows] = useState([
    { expert_id: "", policy_artifact_id: "" },
    { expert_id: "", policy_artifact_id: "" },
  ]);
  const [expertRuleJson, setExpertRuleJson] = useState("{\n  \"experts\": [],\n  \"no_match_policy\": {\"strategy\": \"none\"}\n}");
  const [warmStartCheckpointId, setWarmStartCheckpointId] = useState("");

  function selectRun(id: string) {
    const url = new URL(location.href);
    if (id) url.searchParams.set("run", id);
    else url.searchParams.delete("run");
    history.replaceState(null, "", url);
    setCompare(null);
    setCompareId("");
    setError(null);
    setStale(false);
    setSelectedRunId(id);
    setMetrics(null);
    setPauseWarning(null);
  }

  function selectExperiment(id: string) {
    const url = new URL(location.href);
    url.searchParams.delete("new");
    if (id) url.searchParams.set("experiment", id);
    else url.searchParams.delete("experiment");
    history.replaceState(null, "", url);
    setLoadingRuns(!!id);
    setSelectedExpId(id);
    setRuns([]);
    selectRun("");
  }

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    Promise.all([listExperiments(props.projectId), listProjectModels(props.projectId), listAlgorithmProfiles(), listTeachers(props.projectId)])
      .then(([exps, models, algorithms, teacherRowsLoaded]) => {
        if (cancelled) return;
        const matching = exps.filter(item => item.task_revision_id === props.revisionId);
        setExperiments(matching);
        const profiles = Array.isArray(algorithms.profiles) ? algorithms.profiles : [];
        setAlgorithmProfiles(profiles);
        setTeachers(teacherRowsLoaded.filter(item => item.frozen));
        if (profiles.some(item => item.id === "ppo_default")) {
          setAlgorithmProfileId("ppo_default");
        } else if (profiles[0]) {
          setAlgorithmProfileId(profiles[0].id);
        }
        const params = new URLSearchParams(location.search);
        const requested = params.get("experiment");
        if (!requested && params.get("new") === "1") setCreating(true);
        if (requested && matching.some(item => item.id === requested)) {
          setLoadingRuns(true);
          setSelectedExpId(requested);
        }
        const options = models
          .filter(model => !model.archived_at)
          .flatMap(model => model.revisions.map(revision => ({
            id: revision.id, name: `${model.name} · r${revision.revision_number}`,
          })));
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
        items.sort((a,b) => b.created_at.localeCompare(a.created_at));
        setRuns(items);
        const requested = new URLSearchParams(location.search).get("run");
        if (requested && !items.some(item => item.id === requested)) {
          setError(t("Run unavailable. Select another run."));
          return;
        }
        selectRun(requested || items[0]?.id || "");
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(err instanceof Error ? err.message : "Failed to list runs");
      }).finally(() => { if (!cancelled) setLoadingRuns(false); });
    return () => {
      cancelled = true;
    };
  }, [selectedExpId]);

  useEffect(() => {
    if (busy) return;
    if (!selectedRunId) {
      setMetrics(null);
      return;
    }
    let cancelled = false;
    let handle: number;
    const tick = () => {
      getRunMetrics(selectedRunId)
        .then((payload) => {
          if (cancelled) return;
          setStale(false);
          setMetrics(payload);
          setPauseWarning(payload.pause_warning);
          setRuns((prev) =>
            prev.map((run) => (run.id === payload.run.id ? payload.run : run)),
          );
        })
        .catch(() => {
          if (!cancelled) setStale(true);
        })
        .finally(() => {
          if (!cancelled) handle = window.setTimeout(tick, 2000);
        });
    };
    tick();
    return () => {
      cancelled = true;
      window.clearTimeout(handle);
    };
  }, [selectedRunId, busy]);

  async function onCreateExperiment() {
    if (!modelRevisionId) {
      setError("Select a model revision for the experiment");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const created = await createExperiment(props.projectId, {
        name: name.trim(),
        model_revision_id: modelRevisionId,
        task_revision_id: props.revisionId,
        num_envs: numEnvs,
        max_iterations: maxIterations,
        save_interval: saveInterval,
        seed,
        algorithm_profile_id: algorithmProfileId,
        algorithm: algorithmProfiles.find(item => item.id === algorithmProfileId)?.algorithm,
      });
      setExperiments(prev => [created, ...prev]);
      setName("");
      setCreating(false);
      selectExperiment(created.id);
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
      const algorithm = algorithmProfiles.find(item => item.id === experiment?.algorithm_profile_id)?.algorithm;
      let fields;
      if (algorithm === "distillation") {
        let expertRule: Record<string, unknown>;
        try {
          expertRule = JSON.parse(expertRuleJson) as Record<string, unknown>;
        } catch {
          throw new Error("Expert rule JSON is invalid");
        }
        fields = {
          teachers: teacherRows.filter(row => row.expert_id.trim() && row.policy_artifact_id),
          expert_rule_config: expertRule,
          warm_start_checkpoint_id: warmStartCheckpointId.trim() || undefined,
        };
      }
      const run = await startRun(selectedExpId, kind, fields);
      setRuns(prev => [run, ...prev]);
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
      setRuns(prev => prev.map(item => item.id === result.run.id ? result.run : item));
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
      if (run.id !== selectedRunId) {
        setRuns(prev => [run, ...prev]);
        selectRun(run.id);
        return;
      }
      setRuns(prev => prev.map(item => item.id === run.id ? run : item));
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
      setRuns(prev => prev.map(item => item.id === run.id ? run : item));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to stop run");
    } finally {
      setBusy(false);
    }
  }

  async function onCompare(id: string) {
    setCompareId(id);
    setCompare(null);
    if (!id) return;
    setBusy(true);
    setError(null);
    try {
      setCompare(await compareRuns([selectedRunId, id]));
    } catch (err) {
      setCompareId("");
      setError(err instanceof Error ? err.message : "Failed to compare runs");
    } finally {
      setBusy(false);
    }
  }

  const createButton = (
    <Button variant="primary" disabled={busy || loading}
      onClick={() => { setCreating(true); setError(null); }}>
      <ActionLabel name="New experiment" />
    </Button>
  );

  const experiment = experiments.find(item => item.id === selectedExpId);
  const selected = runs.find(item => item.id === selectedRunId);
  const pending = loading || loadingRuns ? readTrainingSelection() : undefined;
  const training = experiment
    ? { id: experiment.id, name: experiment.name, runId: selected?.id ?? pending?.runId }
    : pending;
  const model = revisionOptions.find(option => option.id === experiment?.model_revision_id);
  const status = selected?.status ?? "";
  const active = ["starting", "running", "paused"].includes(status);
  const canResume = status === "paused" || (["stopped", "failed", "interrupted"].includes(status) && !!metrics?.checkpoints.length);
  const snapshot = selected?.spec_snapshot;
  const approval = snapshot?._approval as { status?: string; rejection_reason?: string } | undefined;
  const runtime = snapshot?._runtime as { error?: string; error_target?: string } | undefined;
  const failure = snapshot?.error as { code?: string; message?: string; target?: string } | undefined;
  const otherCurve = compare?.curves.find(item => item.run_id === compareId);
  const date = (timestamp: string) => new Date(timestamp).toLocaleString(language, { dateStyle: "short", timeStyle: "medium" });
  const kind = (run: ExperimentRun) => t(run.kind === "smoke" ? "Smoke" : "Training");

  return (
    <>
      <TaskContext {...props} current="Training" training={training}>
        {creating && (
          <Button disabled={busy} onClick={() => { setCreating(false); selectExperiment(""); }}>
            <span aria-hidden="true">←</span> <ActionLabel name="Experiments" />
          </Button>
        )}
      </TaskContext>
      <main className="ws-shell experiment-layout training-studio-layout">
        {loading && <Feedback kind="loading">{t("Loading training studio…")}</Feedback>}
        {error && <Feedback kind="error" request>{error}</Feedback>}

        {creating ? (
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
                <input required value={name} onChange={(event) => setName(event.target.value)} />
              </label>
              <label>
                {t("Model revision")}
                <select value={modelRevisionId} onChange={event => setModelRevisionId(event.target.value)}>
                  <option value="">{t("Select model revision…")}</option>
                  {revisionOptions.map(option => <option key={option.id} value={option.id}>{option.name}</option>)}
                </select>
              </label>
              {!revisionOptions.length && <Feedback kind="empty">
                <a href={`/projects/${props.projectId}#models`}>{t("Import a model first")}</a>
              </Feedback>}
              <label>
                {t("Algorithm")}
                <select
                  value={algorithmProfileId}
                  onChange={event => setAlgorithmProfileId(event.target.value)}
                  aria-label={t("Algorithm")}
                >
                  {algorithmProfiles.map(profile => (
                    <option key={profile.id} value={profile.id}>
                      {profile.algorithm} · {profile.id}
                    </option>
                  ))}
                </select>
              </label>
              <div className="training-param-row">
                <label>{t("Num envs")}<NumericInput min={1} step={1} required label={t("Num envs")} value={numEnvs} onChange={(e) => setNumEnvs(Number(e.target.value))} /></label>
                <label>{t("Max iterations")}<NumericInput min={1} step={1} required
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
                  <label>{t("Save interval")}<NumericInput min={1} step={1} required
                    label={t("Save interval")}
                    value={saveInterval}
                    onChange={(e) => setSaveInterval(Number(e.target.value))}
                  /></label>
                  <label>{t("Seed")}<NumericInput step={1} required label={t("Seed")} value={seed} onChange={(e) => setSeed(Number(e.target.value))} /></label>
                </div>
              ) : null}
              <Button type="submit" variant="primary" disabled={busy || loading || !modelRevisionId || !name.trim()}>
                <ActionLabel name="Create experiment" />
              </Button>
            </Form>
          </section>
        ) : !experiment ? (
          <section className="ws-panel experiment-index">
            <div className="training-line">
              <h2>{t("Experiments")} <Badge tone="violet">{experiments.length}</Badge></h2>
              {experiments.length > 0 && createButton}
            </div>
            {!loading && !error && !experiments.length && (
              <div className="first-experiment">
                <svg viewBox="0 0 96 72" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                  <path d="M4 4v62h88M4 45h88M4 24h88" stroke="var(--line)" strokeDasharray="3 4" />
                  <path d="M4 57 24 46 40 48 57 25 70 24 87 10" />
                  <circle cx="87" cy="10" r="5" fill="var(--plate)" />
                </svg>
                <div>
                  <strong>{t("No matching experiments for this revision.")}</strong>
                  <p>{t("Create an experiment to start a smoke run.")}</p>
                </div>
                {createButton}
              </div>
            )}
            <ul className="experiment-cards">
              {experiments.map(item => <li key={item.id}>
                <button className="experiment-choice" disabled={busy} onClick={() => selectExperiment(item.id)}>
                  <strong>{item.name}</strong>
                  <code>{item.id}</code>
                  <span>{t("{0} envs · {1} iters", item.num_envs, item.max_iterations)} ↗</span>
                </button>
              </li>)}
            </ul>
          </section>
        ) : (
          <>
            <div className="training-line experiment-heading">
              <Button disabled={busy} onClick={() => selectExperiment("")}>
                <span aria-hidden="true">←</span> <ActionLabel name="Experiments" />
              </Button>
              <Button aria-haspopup="dialog" disabled={busy || !runs.length} onClick={() => runDialog.current?.showModal()}>
                <ActionLabel name="Runs" /> <Badge tone="violet">{runs.length}</Badge>
              </Button>
              <div>
                <strong title={experiment.id}>
                  <svg width="16" height="16" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.7" fill="none" strokeLinejoin="round" aria-label={t("Model")} role="img">
                    <path d="M12 2 2 7v10l10 5 10-5V7L12 2Zm0 20V12L2 7m10 5 10-5"/>
                  </svg>
                  {model?.name || experiment.model_revision_id || experiment.id}
                </strong>
                <p className="ws-muted">{t("{0} envs · {1} iters", experiment.num_envs, experiment.max_iterations)}</p>
                <p className="ws-muted">
                  {t("Algorithm")}: {(algorithmProfiles.find(item => item.id === experiment.algorithm_profile_id)?.algorithm)
                    ?? (typeof snapshot?.algorithm === "object" && snapshot?.algorithm && "algorithm" in (snapshot.algorithm as Record<string, unknown>)
                      ? String((snapshot.algorithm as { algorithm?: string }).algorithm ?? "")
                      : experiment.algorithm_profile_id)}
                </p>
              </div>
              <div className="training-actions">
                <Button disabled={busy || loadingRuns} onClick={() => void onStart("smoke")}>
                  <ActionLabel name="Smoke Run" />
                </Button>
                <Button variant="primary" disabled={busy || loadingRuns} onClick={() => void onStart("train")}>
                  <ActionLabel name="Start training" />
                </Button>
              </div>
            </div>
            {(algorithmProfiles.find(item => item.id === experiment.algorithm_profile_id)?.algorithm === "distillation") && (
              <section className="ws-panel">
                <h2>{t("Distillation start")}</h2>
                <p className="ws-muted">{t("Distillation uses teachers, expert rules, and optional student warm start. Resume keeps the same teachers and never re-applies the warm start.")}</p>
                {teacherRows.map((row, index) => (
                  <div className="training-param-row" key={index}>
                    <label>
                      {t("Expert id")}
                      <input
                        value={row.expert_id}
                        onChange={event => setTeacherRows(prev => prev.map((item, itemIndex) => itemIndex === index ? { ...item, expert_id: event.target.value } : item))}
                      />
                    </label>
                    <label>
                      {t("Teacher artifact")}
                      <select
                        value={row.policy_artifact_id}
                        onChange={event => setTeacherRows(prev => prev.map((item, itemIndex) => itemIndex === index ? { ...item, policy_artifact_id: event.target.value } : item))}
                      >
                        <option value="">{t("Select teacher…")}</option>
                        {teachers.map(teacher => (
                          <option key={teacher.id} value={teacher.id}>
                            {teacher.name} · {teacher.observation_contract?.policy_id || teacher.id}
                          </option>
                        ))}
                      </select>
                    </label>
                  </div>
                ))}
                <label>
                  {t("Expert rule JSON")}
                  <textarea rows={8} value={expertRuleJson} onChange={event => setExpertRuleJson(event.target.value)} />
                </label>
                <label>
                  {t("Warm start checkpoint")}
                  <input value={warmStartCheckpointId} onChange={event => setWarmStartCheckpointId(event.target.value)} />
                </label>
              </section>
            )}
            <dialog ref={runDialog} className="orbit-settings run-index" aria-label={t("Run history")}>
              <header>
                <h2>{t("Run history")}</h2>
                <Button aria-label={t("Close")} onClick={() => runDialog.current?.close()}>×</Button>
              </header>
              <p>{experiment.name}</p>
              <ul className="orbit-stack">
                {runs.map(run => (
                  <li key={run.id}>
                    <button type="button" className="experiment-choice" aria-pressed={run.id === selectedRunId}
                      disabled={busy} onClick={() => {
                        runDialog.current?.close();
                        if (run.id !== selectedRunId) selectRun(run.id);
                      }}>
                      <strong>{kind(run)}</strong>
                      <Badge tone={statusTone(run.status)}>{statusLabel(run.status, t)}</Badge>
                      <code title={run.id}>…{run.id.slice(-10)} · {date(run.created_at)}</code>
                    </button>
                  </li>
                ))}
              </ul>
            </dialog>
            {selected && <SystemResources data={metrics?.resources} stale={stale} active={active} />}

            <section className="ws-panel run-dashboard" data-empty={!selected} aria-label={t("Live metrics")}>
              <div className="training-line">
                <h2>{t("Live metrics")}</h2>
                {selected && <>
                  <Badge tone={statusTone(status)}>{statusLabel(status,t)}</Badge>
                  <div className="training-actions">
                    {runs.length > 1 && (
                      <select aria-label={t("Compare with")} disabled={busy} value={compareId}
                        onChange={event => void onCompare(event.target.value)}>
                        <option value="">{t("Compare runs")}</option>
                        {runs.filter(run => run.id !== selectedRunId).map(run =>
                          <option key={run.id} value={run.id}>{t("Compare")} · …{run.id.slice(-10)}</option>)}
                      </select>
                    )}
                    {(active || canResume || status === "pending_approval") && <>
                    <Button disabled={busy || status !== "running"} onClick={() => void onPause()}><ActionLabel name="Pause" /></Button>
                    <Button disabled={busy || !canResume} onClick={() => void onResume()}><ActionLabel name="Resume" /></Button>
                    <Button disabled={busy || !active} className="training-stop" onClick={() => void onStop()}><ActionLabel name="Stop" /></Button>
                    </>}
                  </div>
                </>}
              </div>
              {loadingRuns && <Feedback kind="loading">{t("Loading…")}</Feedback>}
              {!selected && !loadingRuns && !error && <Feedback kind="empty">{t("Start a run to collect metrics.")}</Feedback>}
              {selected && <>
                <p className="ws-muted run-stamp" title={selected.id}>{kind(selected)} · {date(selected.created_at)}</p>
                {stale && <Feedback kind="error">{t("Metrics unavailable. Retrying…")}</Feedback>}
                {pauseWarning && <p className="training-note" role="status">{t("Pause keeps GPU VRAM allocated (SIGSTOP).")}</p>}
                {(status === "pending_approval" || approval?.status) && (
                  <p className="training-note">
                    {t("Approval queue")} · {approval?.status === "approved" ? t("Approved") : approval?.status === "rejected" ? t("Rejected") : t("Pending")} {approval?.rejection_reason}
                    {" "}<a href={`/projects/${props.projectId}/activity`}>{t("Open approvals")} ↗</a>
                  </p>
                )}
                {status === "failed" && (
                  <Feedback kind="error">
                    {t("Run failed. Check the logs and task validation.")}
                    <br />{runtime?.error ?? [failure?.code, failure?.message].filter(Boolean).join(" · ")}
                    {" "}{runtime?.error_target ?? failure?.target}
                  </Feedback>
                )}
                {!metrics && !stale && <Feedback kind="loading">{t("Loading…")}</Feedback>}
                {metrics && <>
                  <MetricChart key={selected.id} experimentName={experiment.name} running={active} primary={{ run_id: selected.id, metrics: metrics.metrics }}
                    comparison={otherCurve} max={Number(snapshot?.max_iterations ?? experiment.max_iterations)} />
                  <section className="training-checkpoints">
                    <h3>{t("Checkpoints")} <Badge tone="neutral">{metrics.checkpoints.length}</Badge></h3>
                    {metrics.checkpoints.length === 0 ? <p className="ws-muted">{t("No checkpoints yet.")}</p> :
                      <ul>{metrics.checkpoints.map(ckpt => (
                        <li key={ckpt.id}>
                          <a href={evaluationLabHref(props.projectId, props.taskId, props.revisionId) + trainingQuery(training, ckpt.id)}>
                            {t("iter {0}", ckpt.iteration)} {ckpt.verified_finite && t("· finite")} ↗
                          </a>
                        </li>
                      ))}</ul>}
                  </section>
                  <details className="training-log" key={selected.id}>
                    <summary>{t("Logs")}</summary>
                    <pre>{metrics.log_tail.slice(-40).join("\n") || t("No logs yet.")}</pre>
                  </details>
                </>}
                <details className="training-log" key={"config-" + selected.id}>
                  <summary>{t("Run configuration")}</summary>
                  <pre>{JSON.stringify({
                    model_revision_id: experiment.model_revision_id,
                    task_revision_id: experiment.task_revision_id,
                    backend_id: experiment.backend_id,
                    num_envs: snapshot?.num_envs ?? experiment.num_envs,
                    max_iterations: snapshot?.max_iterations ?? experiment.max_iterations,
                    seed: experiment.seed,
                    save_interval: experiment.save_interval,
                    engine_defaults: snapshot?.engine_defaults ?? t("See run_manifest.json for engine defaults."),
                    dependency_versions: selected.dependency_versions,
                  }, null, 2)}</pre>
                </details>
              </>}
            </section>
          </>
        )}
      </main>
    </>
  );
}

function statusTone(status: string) {
  if (status === "failed" || status === "pending_approval") return "yellow";
  if (status === "running" || status === "completed") return "mint";
  return "neutral";
}

function statusLabel(status: string, t: ReturnType<typeof useT>) {
  const labels = {
    starting: "Starting", running: "Running", paused: "Paused", stopping: "Stopping", stopped: "Stopped",
    failed: "Failed", completed: "Completed", interrupted: "Interrupted", pending_approval: "Pending",
  } as const;
  return Object.hasOwn(labels, status) ? t(labels[status as keyof typeof labels]) : status;
}
