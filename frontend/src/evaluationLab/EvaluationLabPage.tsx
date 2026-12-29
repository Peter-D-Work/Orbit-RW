import { trainingQuery, useTrainingContext } from "../design/useTrainingContext";
import { TaskContext } from "../design/TaskContext";
import "../experimentLayout.css";
import { memo, useEffect, useMemo, useRef, useState } from "react";
import {
  ActionLabel,
  Badge,
  Button,
  Feedback,
  Form,
  NumericInput,
} from "../design";
import { useT } from "../i18n";
import {
  artifactContentHref,
  compareProtocolRegression,
  createEvaluationProtocol,
  evaluationLabHref,
  getEvaluation,
  getExport,
  listEvaluations,
  listProjectCheckpoints,
  startEvaluation,
  startProtocolEvaluation,
  startExport,
} from "./api";
import { TrajectoryReplay } from "./TrajectoryReplay";
import type {
  CheckpointRow,
  Evaluation,
  EvaluationDetail,
  EvaluationProtocol,
  PolicyExport,
  ProtocolRegression,
  TwistOverride,
  TwistOverrideInput,
} from "./types";

type Props = {
  projectId: string;
  taskId: string;
  revisionId: string;
};

type TrajectoryPayload = {
  dt: number;
  body_names: string[];
  frames: Array<{
    joint_pos: number[];
    joint_vel: number[];
    imu: number[];
    contact: number[];
    reward: number;
    reward_terms: number[];
    body_pos: number[][];
    body_quat: number[][];
    twist?: number[];
    head_pose?: number[];
    body_pose?: number[];
  }>;
  num_frames: number;
};

type TwistPresetChoice = "none" | "straight" | "turn_in_place" | "custom";

function twistOverridePayload(
  preset: TwistPresetChoice,
  vx: number,
  vy: number,
  wz: number,
): TwistOverrideInput | undefined {
  if (preset === "none") return undefined;
  if (preset === "custom") return { vx, vy, wz };
  return { preset };
}

function formatTwistOverride(override: TwistOverride): string {
  return `${override.preset} · vx ${override.vx.toFixed(2)} · vy ${override.vy.toFixed(2)} · wz ${override.wz.toFixed(2)}`;
}

function TwistOverrideFields(props: {
  label: string;
  prefix: string;
  preset: TwistPresetChoice;
  onPreset: (value: TwistPresetChoice) => void;
  vx: number;
  onVx: (value: number) => void;
  vy: number;
  onVy: (value: number) => void;
  wz: number;
  onWz: (value: number) => void;
  disabled?: boolean;
}) {
  const t = useT();
  return (
    <>
      <label>
        {props.label}
        <select
          aria-label={props.label}
          value={props.preset}
          disabled={props.disabled}
          onChange={(event) => props.onPreset(event.target.value as TwistPresetChoice)}
        >
          <option value="none">{t("Random commands")}</option>
          <option value="straight">{t("Straight vx=0.2")}</option>
          <option value="turn_in_place">{t("Turn in place")}</option>
          <option value="custom">{t("Custom twist")}</option>
        </select>
      </label>
      {props.preset === "custom" && (
        <>
          <label>vx<NumericInput
            label={`${props.prefix} vx`}
            value={props.vx}
            disabled={props.disabled}
            onChange={(event) => props.onVx(Number(event.target.value))}
          /></label>
          <label>vy<NumericInput
            label={`${props.prefix} vy`}
            value={props.vy}
            disabled={props.disabled}
            onChange={(event) => props.onVy(Number(event.target.value))}
          /></label>
          <label>wz<NumericInput
            label={`${props.prefix} wz`}
            value={props.wz}
            disabled={props.disabled}
            onChange={(event) => props.onWz(Number(event.target.value))}
          /></label>
        </>
      )}
    </>
  );
}

export function EvaluationLabPage(props: Props) {
  const t = useT();
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [rows, setRows] = useState<CheckpointRow[]>([]);
  const [selectedCkptId, setSelectedCkptId] = useState("");
  const [evaluations, setEvaluations] = useState<Evaluation[]>([]);
  const [detail, setDetail] = useState<EvaluationDetail | null>(null);
  const [exportJob, setExportJob] = useState<PolicyExport | null>(null);
  const [trajectory, setTrajectory] = useState<TrajectoryPayload | null>(null);
  const [frameIndex, setFrameIndex] = useState(0);
  const [monitor, setMonitor] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [recordVideo, setRecordVideo] = useState(true);
  const [numEpisodes, setNumEpisodes] = useState(1);
  const [seed, setSeed] = useState(42);
  const [maxSteps, setMaxSteps] = useState(250);
  const [twistPreset, setTwistPreset] = useState<TwistPresetChoice>("none");
  const [twistVx, setTwistVx] = useState(0.2);
  const [twistVy, setTwistVy] = useState(0);
  const [twistWz, setTwistWz] = useState(0.5);
  const [protocolTwistPreset, setProtocolTwistPreset] = useState<TwistPresetChoice>("none");
  const [protocolTwistVx, setProtocolTwistVx] = useState(0.2);
  const [protocolTwistVy, setProtocolTwistVy] = useState(0);
  const [protocolTwistWz, setProtocolTwistWz] = useState(0.5);
  const [protocolJson, setProtocolJson] = useState("");
  const [protocol, setProtocol] = useState<EvaluationProtocol | null>(null);
  const [protocolEvalIds, setProtocolEvalIds] = useState<string[]>([]);
  const [regression, setRegression] = useState<ProtocolRegression | null>(null);

  const origin = useTrainingContext(props.projectId, props.revisionId);
  function contextFor(row?: CheckpointRow) {
    return row?.experiment_id ? {
      id: row.experiment_id, name: row.experiment_name, runId: row.run_id || row.checkpoint.run_id,
    } : origin;
  }
  const training = origin || new URLSearchParams(location.search).has("checkpoint")
    ? contextFor(rows.find(row => row.checkpoint.id === selectedCkptId))
    : undefined;
  const selection = useRef(0);

  function resetReplay() {
    selection.current++;
    setMonitor(false);
    setPlaying(false);
    setFrameIndex(0);
    setTrajectory(null);
    setDetail(null);
  }

  function selectCheckpoint(id: string) {
    if (id === selectedCkptId) return;
    resetReplay();
    const next = contextFor(rows.find(row => row.checkpoint.id === id));
    history.replaceState(null, "", evaluationLabHref(props.projectId, props.taskId, props.revisionId) + trainingQuery(next, id));
    setSelectedCkptId(id);
    setExportJob(null);
    setEvaluations([]);
    setError(null);
  }

  const filtered = useMemo(
    () => rows.filter((row) => row.task_revision_id === props.revisionId),
    [rows, props.revisionId],
  );

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    listProjectCheckpoints(props.projectId)
      .then((items) => {
        if (cancelled) return;
        setRows(items);
        const forTask = items.filter((row) => row.task_revision_id === props.revisionId);
        const params = new URLSearchParams(location.search);
        const requested = params.get("checkpoint");
        const experiment = params.get("experiment");
        const run = params.get("run");
        const scoped = forTask.find(row =>
          (!experiment || row.experiment_id === experiment) && (!run || (row.run_id || row.checkpoint.run_id) === run)
        );
        const match = forTask.find(row => row.checkpoint.id === requested);
        setSelectedCkptId((requested ? match : scoped)?.checkpoint.id ?? "");
        if (requested && !match) setError("Checkpoint unavailable for this revision.");
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(err instanceof Error ? err.message : "Failed to load evaluation lab");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [props.projectId, props.revisionId]);

  useEffect(() => {
    if (!selectedCkptId) {
      setEvaluations([]);
      return;
    }
    let cancelled = false;
    const version = selection.current;
    listEvaluations(selectedCkptId)
      .then((items) => {
        if (cancelled || version !== selection.current) return;
        setEvaluations(items);
        const latest = items[0];
        if (latest) void onSelectEvaluation(latest.id);
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(err instanceof Error ? err.message : "Failed to list evaluations");
      });
    return () => {
      cancelled = true;
    };
  }, [selectedCkptId]);

  useEffect(() => {
    const active = detail?.evaluation;
    if (!active || active.status !== "running") return;
    const version = selection.current;
    let cancelled = false;
    let handle: number;
    const poll = () => {
      void getEvaluation(active.id)
        .then((payload) => {
          if (cancelled || selection.current !== version) return;
          setDetail(payload);
          if (payload.evaluation.status === "running") {
            handle = window.setTimeout(poll, payload.live_frame && monitor ? 50 : 350);
            return;
          }
          setMonitor(false);
          if (payload.evaluation.status === "completed") void loadTrajectory(payload.evaluation.id).catch(() => {
            if (selection.current === version) setError("Failed to load trajectory");
          });
          void listEvaluations(selectedCkptId).then(items => {
            if (selection.current === version) setEvaluations(items);
          }).catch(() => {
            if (selection.current === version) setError("Failed to list evaluations");
          });
        })
        .catch(() => {
          if (!cancelled) handle = window.setTimeout(poll, 1000);
        });
    };
    poll();
    return () => { cancelled = true; window.clearTimeout(handle); };
  }, [detail?.evaluation?.id, detail?.evaluation?.status, selectedCkptId, monitor]);

  useEffect(() => {
    if (!exportJob || exportJob.status !== "running") return;
    const handle = window.setInterval(() => {
      void getExport(exportJob.id)
        .then(job => setExportJob(current => current?.id === job.id ? job : current))
        .catch(() => {
          /* soft fail */
        });
    }, 1500);
    return () => window.clearInterval(handle);
  }, [exportJob?.id, exportJob?.status]);

  useEffect(() => {
    if (!playing || !trajectory) return;
    const handle = window.setInterval(() => {
      setFrameIndex((prev) => {
        if (!trajectory.frames.length) return 0;
        return (prev + 1) % trajectory.frames.length;
      });
    }, Math.max(16, Math.round((trajectory.dt || 0.02) * 1000)));
    return () => window.clearInterval(handle);
  }, [playing, trajectory]);

  async function loadTrajectory(evaluationId: string) {
    const version = selection.current;
    const response = await fetch(`/api/v1/evaluations/${evaluationId}/trajectory`);
    if (!response.ok) throw new Error("Failed to load trajectory");
    const payload = (await response.json()) as TrajectoryPayload;
    if (selection.current !== version) return;
    if (!payload.frames.length) throw new Error("Failed to load trajectory");
    setTrajectory(payload);
    setFrameIndex(0);
  }

  async function onEvaluate() {
    if (!selectedCkptId || running) return;
    selection.current++;
    setBusy(true);
    setError(null);
    try {
      const twistOverride = twistOverridePayload(twistPreset, twistVx, twistVy, twistWz);
      const created = await startEvaluation(selectedCkptId, {
        num_episodes: numEpisodes,
        record_video: recordVideo,
        seed,
        max_steps: maxSteps,
        ...(twistOverride ? { twist_override: twistOverride } : {}),
      });
      const payload = await getEvaluation(created.id);
      resetReplay();
      setMonitor(payload.evaluation.status === "running");
      setDetail(payload);
      setEvaluations(await listEvaluations(selectedCkptId));
      if (payload.evaluation.status === "completed") await loadTrajectory(created.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start evaluation");
    } finally {
      setBusy(false);
    }
  }

  async function onCreateProtocol() {
    if (!selectedRow) return;
    setBusy(true);
    setError(null);
    try {
      const protocolTwist = twistOverridePayload(
        protocolTwistPreset, protocolTwistVx, protocolTwistVy, protocolTwistWz,
      );
      let payload: Record<string, unknown>;
      if (protocolJson.trim()) {
        payload = JSON.parse(protocolJson) as Record<string, unknown>;
        // The selector always wins over a hand-written twist_override in the JSON.
        if (protocolTwist) payload = { ...payload, twist_override: protocolTwist };
      } else {
        payload = {
          name: "lab-protocol",
          model_revision_id: selectedRow.model_revision_id,
          task_revision_id: selectedRow.task_revision_id,
          seeds: [seed, seed + 1],
          scenes: [{ scene_id: "flat", scene: {} }],
          num_episodes: numEpisodes,
          max_steps: maxSteps,
          metrics: [
            { metric_id: "locomotion_return", group: "locomotion", kind: "episode_return" },
            { metric_id: "recovery_success", group: "recovery", kind: "survival_rate" },
          ],
          regression_thresholds: { locomotion_return: 0.1, recovery_success: 0.05 },
          ...(protocolTwist ? { twist_override: protocolTwist } : {}),
        };
      }
      const created = await createEvaluationProtocol(props.projectId, payload);
      setProtocol(created);
      setProtocolJson(JSON.stringify({
        name: created.name,
        model_revision_id: created.model_revision_id,
        task_revision_id: created.task_revision_id,
        seeds: created.seeds,
        scenes: created.scenes,
        num_episodes: created.num_episodes,
        max_steps: created.max_steps,
        metrics: created.metrics,
        regression_thresholds: created.regression_thresholds,
        pass_criteria: created.pass_criteria,
        ...(created.twist_override ? { twist_override: created.twist_override } : {}),
      }, null, 2));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create evaluation protocol");
    } finally {
      setBusy(false);
    }
  }

  async function onProtocolEvaluate() {
    if (!protocol || !selectedCkptId) return;
    setBusy(true);
    setError(null);
    try {
      const created = await startProtocolEvaluation(protocol.id, {
        checkpoint_id: selectedCkptId,
        prefer_gpu: true,
      });
      setProtocolEvalIds((current) => [created.id, ...current.filter((id) => id !== created.id)]);
      await onSelectEvaluation(created.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start protocol evaluation");
    } finally {
      setBusy(false);
    }
  }

  async function onCompareProtocol() {
    if (!protocol || protocolEvalIds.length < 2) return;
    setBusy(true);
    setError(null);
    try {
      setRegression(await compareProtocolRegression(protocol.id, {
        left_evaluation_id: protocolEvalIds[1],
        right_evaluation_id: protocolEvalIds[0],
      }));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to compare protocol evaluations");
    } finally {
      setBusy(false);
    }
  }

  async function onExport() {
    if (!selectedCkptId) return;
    setBusy(true);
    setError(null);
    try {
      const created = await startExport(selectedCkptId);
      setExportJob(created);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start export");
    } finally {
      setBusy(false);
    }
  }

  async function onSelectEvaluation(evaluationId: string) {
    setError(null);
    setBusy(true);
    try {
      const payload = await getEvaluation(evaluationId);
      resetReplay();
      setMonitor(payload.evaluation.status === "running");
      setDetail(payload);
      if (payload.evaluation.status === "completed") {
        await loadTrajectory(evaluationId);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load evaluation");
    } finally {
      setBusy(false);
    }
  }

  const selectedRow = filtered.find(row => row.checkpoint.id === selectedCkptId);
  const live = detail?.live_frame;
  const running = detail?.evaluation.status === "running";
  const metrics = detail?.evaluation.summary_metrics;
  const meanReward = typeof metrics?.mean_reward === "number" ? metrics.mean_reward : null;
  const videoSkipReason = typeof metrics?.video_skipped_reason === "string" ? metrics.video_skipped_reason : null;
  const evaluationTwist = metrics?.twist_override;
  const frame = trajectory?.frames[frameIndex];


  return (
    <>
      <TaskContext {...props} current="Evaluation" training={training} />
      <main className="ws-shell experiment-layout evaluation-lab">

        {loading ? <Feedback kind="loading">{t("Loading evaluation lab…")}</Feedback> : null}
        {error ? (
          <Feedback kind="error" request={error !== "Checkpoint unavailable for this revision."}>
            {error === "Checkpoint unavailable for this revision." ? t(error) : error}
          </Feedback>
        ) : null}

        <div className="experiment-results">
          <section className="ws-panel" aria-label={t("Checkpoints")}>
            <h2>{t("Checkpoints")}</h2>
            {!loading && !error && !!filtered.length && !selectedCkptId &&
              <Feedback kind="empty">{t("No checkpoint for this run. Select another checkpoint to switch runs.")}</Feedback>}
            {filtered.length === 0 ? <Feedback kind="empty">{t("Train this revision to generate a checkpoint.")}</Feedback> : null}
            <ul className="orbit-stack experiment-list">
              {filtered.map((row) => (
                <li key={row.checkpoint.id}>
                  <button
                    type="button"
                    className="experiment-choice"
                    aria-pressed={selectedCkptId === row.checkpoint.id}
                    disabled={busy}
                    onClick={() => selectCheckpoint(row.checkpoint.id)}
                  >
                    <strong>{row.experiment_name}</strong>
                    <span>{t("iter {0}", row.checkpoint.iteration)} · …{row.checkpoint.id.slice(-6)}</span>
                  </button>
                </li>
              ))}
            </ul>
            <Form
              className="evaluation-controls"
              onSubmit={(event) => {
                event.preventDefault();
                void onEvaluate();
              }}
            >
              <label>{t("Episodes")}<NumericInput
                label={t("Episodes")}
                value={numEpisodes}
                onChange={(e) => setNumEpisodes(Number(e.target.value))}
              /></label>
              <label>{t("Seed")}<NumericInput label={t("Seed")} value={seed} onChange={(e) => setSeed(Number(e.target.value))} /></label>
              <label>{t("Max steps")}<NumericInput
                label={t("Max steps")}
                value={maxSteps}
                onChange={(e) => setMaxSteps(Number(e.target.value))}
              /></label>
              <TwistOverrideFields
                label={t("Twist command")}
                prefix="evaluation"
                preset={twistPreset}
                onPreset={setTwistPreset}
                vx={twistVx}
                onVx={setTwistVx}
                vy={twistVy}
                onVy={setTwistVy}
                wz={twistWz}
                onWz={setTwistWz}
                disabled={busy || running}
              />
              <label className="evaluation-record">
                <input type="checkbox" checked={recordVideo} disabled={busy || running}
                  onChange={event => setRecordVideo(event.target.checked)} />
                {t("Record MP4")} <small>{t("Turn off for smoother monitoring")}</small>
              </label>
              <Button type="submit" variant="primary" disabled={busy || !selectedCkptId || running}>
                <ActionLabel name="Run evaluation" />
              </Button>
            </Form>
          </section>

          <section className="ws-panel" aria-label={t("Evaluation Protocol")}>
            <h2>{t("Evaluation Protocol")}</h2>
            <p className="ws-muted">{t("Protocol fields are shared with REST, CLI and MCP. Legacy checkpoint evaluation stays single-seed.")}</p>
            <label>
              {t("Protocol JSON")}
              <textarea
                aria-label={t("Protocol JSON")}
                rows={8}
                value={protocolJson}
                onChange={(event) => setProtocolJson(event.target.value)}
                placeholder='{"name":"lab-protocol","seeds":[42,43],"scenes":[{"scene_id":"flat","scene":{}}]}'
              />
            </label>
            <TwistOverrideFields
              label={t("Protocol twist command")}
              prefix="protocol"
              preset={protocolTwistPreset}
              onPreset={setProtocolTwistPreset}
              vx={protocolTwistVx}
              onVx={setProtocolTwistVx}
              vy={protocolTwistVy}
              onVy={setProtocolTwistVy}
              wz={protocolTwistWz}
              onWz={setProtocolTwistWz}
              disabled={busy}
            />
            <div className="evaluation-controls">
              <Button type="button" disabled={busy || !selectedRow} onClick={() => void onCreateProtocol()}>
                <ActionLabel name="Create protocol" />
              </Button>
              <Button type="button" disabled={busy || !protocol || !selectedCkptId} onClick={() => void onProtocolEvaluate()}>
                <ActionLabel name="Run protocol evaluation" />
              </Button>
              <Button type="button" disabled={busy || protocolEvalIds.length < 2} onClick={() => void onCompareProtocol()}>
                <ActionLabel name="Compare protocol results" />
              </Button>
            </div>
            {protocol ? <p>{protocol.id} · {protocol.seeds.join(", ")}</p> : null}
            {protocol?.twist_override ? (
              <p className="ws-muted" data-testid="protocol-twist-override">
                {t("Twist override: {0}", formatTwistOverride(protocol.twist_override))}
              </p>
            ) : null}
            {detail?.evaluation.protocol_result ? (
              <ul>
                {Object.entries(detail.evaluation.protocol_result.aggregates).map(([metricId, value]) => (
                  <li key={metricId}>{metricId}: {value}</li>
                ))}
              </ul>
            ) : null}
            {regression ? (
              <ul>
                {regression.items.map((item) => (
                  <li key={item.metric_id}>
                    {item.metric_id}: Δ {item.delta} {item.exceeded ? t("exceeded") : t("within threshold")}
                  </li>
                ))}
              </ul>
            ) : null}
          </section>

          <section className="ws-panel" aria-label={t("Evaluations")}>
            <h2>{t("Evaluations")}</h2>
            {evaluations.length === 0 ? <Feedback kind="empty">{t("No evaluations yet.")}</Feedback> : null}
            <ul className="orbit-stack experiment-list">
              {evaluations.map((item) => (
                <li key={item.id}>
                  <Button className="experiment-choice" aria-pressed={detail?.evaluation.id === item.id} disabled={busy} onClick={() => {
                    if (item.id === detail?.evaluation.id && running) setMonitor(true);
                    else void onSelectEvaluation(item.id);
                  }}>
                    …{item.id.slice(-10)} <Badge tone="violet">{t(item.status === "failed" ? "Failed" : item.status === "completed" ? "Completed" : item.status === "interrupted" ? "Interrupted" : "Running")}</Badge>
                  </Button>
                </li>
              ))}
            </ul>
          </section>

          <section className="ws-panel" aria-label={t("Export")}>
            <h2>{t("Export")}</h2>
            <Button type="button" disabled={busy || !selectedCkptId || exportJob?.status === "running"} onClick={() => void onExport()}>
              <ActionLabel name="Export ONNX bundle" />
            </Button>
            {exportJob ? (
              <div className="orbit-stack">
                <p>
                  <Badge tone={exportJob.status === "completed" ? "lime" : "yellow"}>{t(exportJob.status === "failed" ? "Failed" : exportJob.status === "completed" ? "Completed" : "Running")}</Badge>{" "}
                  {t("Checkpoint")} · …{exportJob.checkpoint_id.slice(-6)}
                </p>
                {exportJob.max_abs_error != null ? (
                  <p className="ws-muted">
                    {t("PT/ONNX max abs error {0}", exportJob.max_abs_error.toExponential(2))}
                  </p>
                ) : null}
                {exportJob.bundle_artifact_id ? (
                  <a href={artifactContentHref(exportJob.bundle_artifact_id)}>
                    <ActionLabel name="Download export bundle" />
                  </a>
                ) : null}
                {exportJob.error ? <Feedback kind="error">{exportJob.error}</Feedback> : null}
              </div>
            ) : null}
          </section>
        </div>
        <div className="evaluation-grid">
          <section className="ws-panel" aria-label={t("3D trajectory replay")}>
            <div className="evaluation-switch">
              <Button aria-pressed={!monitor} onClick={() => setMonitor(false)}>{t("Evaluation results")}</Button>
              <Button aria-pressed={monitor} onClick={() => {setPlaying(false); setMonitor(true);}}>
                <span className={live ? "monitor-active" : "monitor-idle"} />{t("Live monitor")}
              </Button>
            </div>
            <div className="evaluation-stage">
              <TrajectoryReplay key={selectedRow?.model_revision_id}
                modelId={selectedRow?.model_id} revisionId={selectedRow?.model_revision_id}
                frame={monitor ? live : frame} bodyNames={monitor ? live?.body_names : trajectory?.body_names}
              />
              {monitor && (live ? <div className="evaluation-controls live-readout" data-testid="live-telemetry">
                <b>● LIVE</b><span>{t("Episodes")} {live.episode}</span>
                <span>{t("Steps")} {live.step}</span><span>{t("Reward")} {live.reward.toFixed(4)}</span>
                <span>{t("Terminated episodes")} {live.terminations}</span>
              </div> : <p className="evaluation-hint">{running ? t("Waiting for simulation…") : t("Run evaluation to monitor this checkpoint.")}</p>)}
              {!monitor && !trajectory && <p className="evaluation-hint">
                {detail?.evaluation.status === "failed" ? t("Evaluation failed. No trajectory is available.") :
                  detail?.evaluation.status === "interrupted" ? t("Interrupted") :
                  detail?.evaluation.status === "running" ? t("Running") : t("Select a completed evaluation to replay.")}
              </p>}
              {!monitor && <div className="evaluation-controls">
                <Button type="button" disabled={!trajectory} onClick={() => setPlaying((value) => !value)}>
                  <ActionLabel name={playing ? "Pause replay" : "Play replay"} />
                </Button>
                <label>
                  {t("Frame")}
                  <input
                    disabled={!trajectory}
                    type="range"
                    min={0}
                    max={Math.max((trajectory?.frames.length ?? 1) - 1, 0)}
                    value={frameIndex}
                    onChange={(e) => {
                      setPlaying(false);
                      setFrameIndex(Number(e.target.value));
                    }}
                  />
                </label>
                {frame && <output>{t("Frame {0} / {1}", frameIndex + 1, trajectory?.frames.length ?? 0)}</output>}
              </div>}
            </div>
            {!monitor && metrics && meanReward != null && <div className="evaluation-summary">
              <span>{t("Mean reward")} <b>{meanReward.toFixed(4)}</b></span>
              <span>{t("Steps")} <b>{metrics.steps}</b></span>
              <span>{t("Episodes")} <b>{metrics.episodes}</b></span>
              <span>{t("Terminated episodes")} <b>{metrics.terminated_episodes}</b></span>
            </div>}
            {!monitor && evaluationTwist && <p className="evaluation-twist" data-testid="evaluation-twist-override">
              {t("Twist override: {0}", formatTwistOverride(evaluationTwist))}
            </p>}
          </section>

          {!monitor && trajectory && <Signals trajectory={trajectory} />}

          {!monitor && detail?.video_url && <section className="ws-panel" aria-label={t("Video")}>
            <h2>{t("Video")}</h2>
            <video controls src={detail.video_url} data-testid="evaluation-video" />
          </section>}

          {!monitor && !detail?.video_url && videoSkipReason && <section className="ws-panel" aria-label={t("Video")} data-testid="evaluation-video-skipped">
            <h2>{t("Video")}</h2>
            <p className="ws-muted">{t("No video: {0}", videoSkipReason)}</p>
          </section>}

        </div>
      </main>
    </>
  );
}

const Signals = memo(function Signals({trajectory}: {trajectory: TrajectoryPayload}) {
  const t = useT();
  const jointSeries = trajectory.frames.map((item) => item.joint_pos[0] ?? 0);
  const imuSeries = trajectory.frames.map((item) => item.imu[0] ?? 0);
  const contactSeries = trajectory.frames.map((item) => {
    const row = item.contact ?? [];
    if (!row.length) return 0;
    return row.reduce((sum, value) => sum + Number(value), 0);
  });
  const rewardSeries = trajectory.frames.map((item) => item.reward);
  const rewardTermCount = trajectory.frames.reduce((n, item) => Math.max(n, item.reward_terms?.length ?? 0), 0);
  const rewardTermSeries = Array.from({ length: rewardTermCount }, (_, termIndex) =>
    trajectory.frames.map((item) => item.reward_terms?.[termIndex] ?? 0),
  );
  return (
    <section className="ws-panel evaluation-charts" aria-label={t("Signals")}>
      <h2>{t("Signals")}</h2>
      <MetricSpark title={t("Joint position")} values={jointSeries} />
      <MetricSpark title={t("IMU")} values={imuSeries} />
      <MetricSpark title={t("Contact")} values={contactSeries} />
      <MetricSpark title={t("Reward")} values={rewardSeries} />
      {rewardTermSeries.map((values, index) => (
        <MetricSpark key={`reward-term-${index}`} title={t("Reward term {0}", index + 1)} values={values} />
      ))}
    </section>
  );
});

function MetricSpark({ title, values }: { title: string; values: number[] }) {
  const latest = values.length ? values[values.length - 1] : null;
  const max = values.length ? values.reduce((a,b) => Math.max(a,b)) : 1;
  const min = values.length ? values.reduce((a,b) => Math.min(a,b)) : 0;
  const span = Math.max(max - min, 1e-6);
  return (
    <div className="evaluation-spark">
      <h3>{title}</h3>
      <p className="evaluation-spark-value">{latest == null ? "—" : latest.toFixed(3)}</p>
      <svg viewBox="0 0 100 32" role="img" aria-label={title}>
        <polyline
          fill="none"
          stroke="currentColor"
          strokeWidth="1.5"
          points={values
            .slice(-80)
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
