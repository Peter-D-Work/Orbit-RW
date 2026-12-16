import { useEffect, useMemo, useState } from "react";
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
import {
  artifactContentHref,
  evaluationLabHref,
  getEvaluation,
  getExport,
  listEvaluations,
  listProjectCheckpoints,
  startEvaluation,
  startExport,
} from "./api";
import { TrajectoryReplay } from "./TrajectoryReplay";
import type { CheckpointRow, Evaluation, EvaluationDetail, PolicyExport } from "./types";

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
  }>;
  num_frames: number;
};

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
  const [playing, setPlaying] = useState(false);
  const [numEpisodes, setNumEpisodes] = useState(1);
  const [seed, setSeed] = useState(42);
  const [maxSteps, setMaxSteps] = useState(250);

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
        setSelectedCkptId(forTask[0]?.checkpoint.id ?? items[0]?.checkpoint.id ?? "");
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
    listEvaluations(selectedCkptId)
      .then((items) => {
        if (!cancelled) setEvaluations(items);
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
    const handle = window.setInterval(() => {
      void getEvaluation(active.id)
        .then((payload) => {
          setDetail(payload);
          if (payload.evaluation.status === "completed") {
            void loadTrajectory(payload.evaluation.id);
            void listEvaluations(selectedCkptId).then(setEvaluations);
          }
        })
        .catch(() => {
          /* soft fail */
        });
    }, 1500);
    return () => window.clearInterval(handle);
  }, [detail?.evaluation?.id, detail?.evaluation?.status, selectedCkptId]);

  useEffect(() => {
    if (!exportJob || exportJob.status !== "running") return;
    const handle = window.setInterval(() => {
      void getExport(exportJob.id)
        .then(setExportJob)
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
    }, Math.max(30, Math.round((trajectory.dt || 0.02) * 1000)));
    return () => window.clearInterval(handle);
  }, [playing, trajectory]);

  async function loadTrajectory(evaluationId: string) {
    const response = await fetch(`/api/v1/evaluations/${evaluationId}/trajectory`);
    if (!response.ok) throw new Error("Failed to load trajectory");
    const payload = (await response.json()) as TrajectoryPayload;
    setTrajectory(payload);
    setFrameIndex(0);
  }

  async function onEvaluate() {
    if (!selectedCkptId) return;
    setBusy(true);
    setError(null);
    try {
      const created = await startEvaluation(selectedCkptId, {
        num_episodes: numEpisodes,
        seed,
        max_steps: maxSteps,
      });
      const payload = await getEvaluation(created.id);
      setDetail(payload);
      setEvaluations(await listEvaluations(selectedCkptId));
      window.history.replaceState({}, "", evaluationLabHref(props.projectId, props.taskId, props.revisionId));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start evaluation");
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
    try {
      const payload = await getEvaluation(evaluationId);
      setDetail(payload);
      if (payload.evaluation.status === "completed") {
        await loadTrajectory(evaluationId);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load evaluation");
    }
  }

  const frame = trajectory?.frames[frameIndex];
  const jointSeries = trajectory?.frames.map((item) => item.joint_pos[0] ?? 0) ?? [];
  const imuSeries = trajectory?.frames.map((item) => item.imu[0] ?? 0) ?? [];
  const contactSeries = trajectory?.frames.map((item) => {
    const row = item.contact ?? [];
    if (!row.length) return 0;
    return row.reduce((sum, value) => sum + Number(value), 0);
  }) ?? [];
  const rewardSeries = trajectory?.frames.map((item) => item.reward) ?? [];
  const rewardTermCount = Math.max(
    0,
    ...(trajectory?.frames.map((item) => item.reward_terms?.length ?? 0) ?? [0]),
  );
  const rewardTermSeries = Array.from({ length: rewardTermCount }, (_, termIndex) =>
    (trajectory?.frames ?? []).map((item) => item.reward_terms?.[termIndex] ?? 0),
  );

  return (
    <div className="ws evaluation-lab" data-testid="evaluation-lab">
      <StudioHeader projectId={props.projectId} />
      <main className="ws-shell evaluation-lab">
        <header className="ws-header">
          <div>
            <h1>{t("Evaluation Lab")}</h1>
            <p className="ws-muted">
              {t("Checkpoint rollout, trajectory replay, video, and ONNX export.")}
            </p>
          </div>
          <TaskNav
            projectId={props.projectId}
            taskId={props.taskId}
            revisionId={props.revisionId}
            current="Evaluation"
          />
        </header>

        {loading ? <Feedback kind="loading">{t("Loading evaluation lab…")}</Feedback> : null}
        {error ? (
          <Feedback kind="error" request>
            {error}
          </Feedback>
        ) : null}

        <section className="ws-panel" aria-label={t("Checkpoints")}>
          <h2>{t("Checkpoints")}</h2>
          {filtered.length === 0 ? <Feedback kind="empty">{t("No checkpoints yet.")}</Feedback> : null}
          <ul className="orbit-stack evaluation-ckpt-list">
            {filtered.map((row) => (
              <li key={row.checkpoint.id}>
                <button
                  type="button"
                  className="evaluation-ckpt-link"
                  onClick={() => setSelectedCkptId(row.checkpoint.id)}
                >
                  <Badge tone={row.checkpoint.id === selectedCkptId ? "lime" : "neutral"}>
                    {row.experiment_name}
                  </Badge>{" "}
                  {t("iter {0}", row.checkpoint.iteration)} · {row.checkpoint.id.slice(0, 12)}…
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
            <NumericInput
              label={t("Episodes")}
              value={numEpisodes}
              onChange={(e) => setNumEpisodes(Number(e.target.value))}
            />
            <NumericInput label={t("Seed")} value={seed} onChange={(e) => setSeed(Number(e.target.value))} />
            <NumericInput
              label={t("Max steps")}
              value={maxSteps}
              onChange={(e) => setMaxSteps(Number(e.target.value))}
            />
            <Button type="submit" variant="primary" disabled={busy || !selectedCkptId}>
              <ActionLabel name="Run evaluation" />
            </Button>
            <Button type="button" disabled={busy || !selectedCkptId} onClick={() => void onExport()}>
              <ActionLabel name="Export ONNX bundle" />
            </Button>
          </Form>
        </section>

        <section className="ws-panel" aria-label={t("Evaluations")}>
          <h2>{t("Evaluations")}</h2>
          {evaluations.length === 0 ? <Feedback kind="empty">{t("No evaluations yet.")}</Feedback> : null}
          <ul className="orbit-stack">
            {evaluations.map((item) => (
              <li key={item.id}>
                <Button type="button" onClick={() => void onSelectEvaluation(item.id)}>
                  {item.id.slice(0, 12)}… <Badge tone="violet">{item.status}</Badge>
                </Button>
              </li>
            ))}
          </ul>
        </section>

        <div className="evaluation-grid">
          <section className="ws-panel" aria-label={t("3D trajectory replay")}>
            <h2>{t("3D trajectory replay")}</h2>
            <TrajectoryReplay
              frames={trajectory?.frames ?? []}
              bodyNames={trajectory?.body_names ?? []}
              frameIndex={frameIndex}
            />
            <div className="evaluation-controls">
              <Button type="button" disabled={!trajectory} onClick={() => setPlaying((value) => !value)}>
                <ActionLabel name={playing ? "Pause replay" : "Play replay"} />
              </Button>
              <label>
                {t("Frame")}
                <input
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
            </div>
          </section>

          <section className="ws-panel evaluation-charts" aria-label={t("Signals")}>
            <h2>{t("Signals")}</h2>
            <MetricSpark title={t("Joint position")} values={jointSeries} />
            <MetricSpark title={t("IMU")} values={imuSeries} />
            <MetricSpark title={t("Contact")} values={contactSeries} />
            <MetricSpark title={t("Reward")} values={rewardSeries} />
            {rewardTermSeries.map((values, index) => (
              <MetricSpark key={`reward-term-${index}`} title={t("Reward term {0}", index + 1)} values={values} />
            ))}
            {frame ? (
              <p className="ws-muted">
                {t("Frame {0} / {1}", frameIndex + 1, trajectory?.frames.length ?? 0)}
              </p>
            ) : (
              <Feedback kind="empty">{t("Select a completed evaluation to replay.")}</Feedback>
            )}
          </section>
        </div>

        <section className="ws-panel" aria-label={t("Video")}>
          <h2>{t("Video")}</h2>
          {detail?.video_url ? (
            <video controls src={detail.video_url} data-testid="evaluation-video" />
          ) : (
            <Feedback kind="empty">{t("No video yet.")}</Feedback>
          )}
        </section>

        <section className="ws-panel" aria-label={t("Export")}>
          <h2>{t("Export")}</h2>
          {!exportJob ? <Feedback kind="empty">{t("No export yet.")}</Feedback> : null}
          {exportJob ? (
            <div className="orbit-stack">
              <p>
                <Badge tone="lime">{exportJob.status}</Badge> {exportJob.id.slice(0, 14)}…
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
