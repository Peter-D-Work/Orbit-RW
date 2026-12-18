import "../experimentLayout.css";
import { ProjectSections } from "../workspace/ProjectSections";
import { getProjectOverview, type ProjectOverview } from "../workspace/api";
import "./policyLibrary.css";
import { useEffect, useMemo, useState, type FormEvent } from "react";
import {
  ActionLabel,
  Badge,
  Button,
  Feedback,
  Form,
  StudioHeader,
} from "../design";
import { evaluationLabHref } from "../evaluationLab/api";
import { useT, type Message } from "../i18n";
import { trainingStudioHref } from "../trainingStudio/api";
import {
  archivePolicy,
  comparePolicies,
  createPolicy,
  listPolicies,
  listProjectCheckpoints,
  policyLibraryHref,
} from "./api";
import type { CheckpointOption, PolicyCompare, PolicyLifecycleStatus, PolicyRow } from "./types";

type Props = {
  projectId: string;
};

const STATUS_MESSAGE: Record<PolicyLifecycleStatus, Message> = {
  unevaluated: "Unevaluated",
  evaluated: "Evaluated",
  sim_accepted: "Simulation acceptance met",
  exported: "Exported",
};

const STATUS_TONE: Record<PolicyLifecycleStatus, "neutral" | "violet" | "lime" | "yellow"> = {
  unevaluated: "neutral",
  evaluated: "violet",
  sim_accepted: "lime",
  exported: "yellow",
};

export function PolicyLibraryPage(props: Props) {
  const t = useT();
  const [overview, setOverview] = useState<ProjectOverview>();
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [rows, setRows] = useState<PolicyRow[]>([]);
  const [checkpoints, setCheckpoints] = useState<CheckpointOption[]>([]);
  const [name, setName] = useState("");
  const [checkpointId, setCheckpointId] = useState("");
  const [selected, setSelected] = useState<string[]>([]);
  const [compare, setCompare] = useState<PolicyCompare | null>(null);

  async function reload() {
    const [policyRows, ckpts] = await Promise.all([
      listPolicies(props.projectId),
      listProjectCheckpoints(props.projectId),
    ]);
    setRows(policyRows);
    setCheckpoints(ckpts);
    if (!checkpointId && ckpts[0]) {
      setCheckpointId(ckpts[0].checkpoint.id);
    }
  }

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    void getProjectOverview(props.projectId).then(data => { if (!cancelled) setOverview(data); }).catch(() => {});
    reload()
      .catch((err: unknown) => {
        if (!cancelled) setError(err instanceof Error ? err.message : "Failed to load policies");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [props.projectId]);

  useEffect(() => {
    window.history.replaceState({}, "", policyLibraryHref(props.projectId));
  }, [props.projectId]);

  const selectedRows = useMemo(
    () => rows.filter((row) => selected.includes(row.policy.id)),
    [rows, selected],
  );

  function toggleSelect(policyId: string) {
    setSelected((current) => {
      if (current.includes(policyId)) return current.filter((id) => id !== policyId);
      if (current.length >= 2) return [current[1]!, policyId];
      return [...current, policyId];
    });
    setCompare(null);
  }

  async function onCreate(event: FormEvent) {
    event.preventDefault();
    if (!name.trim() || !checkpointId) return;
    setBusy(true);
    setError(null);
    try {
      await createPolicy(props.projectId, { name: name.trim(), checkpoint_id: checkpointId });
      setName("");
      await reload();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create policy");
    } finally {
      setBusy(false);
    }
  }

  async function onArchive(policyId: string) {
    setBusy(true);
    setError(null);
    try {
      await archivePolicy(policyId);
      setSelected((current) => current.filter((id) => id !== policyId));
      setCompare(null);
      await reload();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to archive policy");
    } finally {
      setBusy(false);
    }
  }

  async function onCompare() {
    if (selected.length !== 2) return;
    setBusy(true);
    setError(null);
    try {
      const result = await comparePolicies([selected[0]!, selected[1]!]);
      setCompare(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to compare policies");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="ws policy-library" data-testid="policy-library">
      <StudioHeader projectId={props.projectId} />
      <main className="ws-shell experiment-layout project-hub">
        <ProjectSections projectId={props.projectId} current="policies" overview={overview}
          policies={loading || (error && !rows.length) ? undefined : rows.length} />

        {loading ? <Feedback kind="loading">{t("Loading policies…")}</Feedback> : null}
        {error ? (
          <Feedback kind="error" request>
            {error}
          </Feedback>
        ) : null}

        <section className="ws-panel experiment-setup" aria-label={t("Name a policy")}>
          <h2>{t("Name a policy")}</h2>
          <Form className="orbit-stack" onSubmit={(event) => void onCreate(event)}>
            <label>
              {t("Name")}
              <input
                className="orbit-number"
                value={name}
                onChange={(event) => setName(event.target.value)}
                aria-label={t("Policy name")}
              />
            </label>
            <label>
              {t("Checkpoint")}
              <select
                className="orbit-number"
                value={checkpointId}
                onChange={(event) => setCheckpointId(event.target.value)}
                aria-label={t("Checkpoint")}
              >
                {checkpoints.length === 0 ? <option value="">{t("No checkpoints yet.")}</option> : null}
                {checkpoints.map((row) => (
                  <option key={row.checkpoint.id} value={row.checkpoint.id}>
                    {row.experiment_name} · {t("iter {0}", row.checkpoint.iteration)} · …{row.checkpoint.id.slice(-8)}
                  </option>
                ))}
              </select>
            </label>
            <Button type="submit" variant="primary" disabled={busy || !name.trim() || !checkpointId}>
              <ActionLabel name="Save policy" />
            </Button>
          </Form>
        </section>

        <div className="experiment-results">
          <section className="ws-panel" aria-label={t("Policies")}>
            <div className="policy-toolbar">
              <h2>{t("Policies")} <Badge tone="neutral">{rows.length}</Badge></h2>
              <Button type="button" disabled={busy || selected.length !== 2} onClick={() => void onCompare()}>
                <ActionLabel name="Compare selected" /> <Badge tone={selected.length === 2 ? "lime" : "neutral"}>{selected.length}/2</Badge>
              </Button>
            </div>
            {compare ? (
              <section className="ws-panel" aria-label={t("Policy comparison")}>
                <h2>{t("Policy comparison")}</h2>
                <p className="ws-muted">
                  {compare.left.policy.name} ↔ {compare.right.policy.name}
                </p>
                <h3>{t("Source revision differences")}</h3>
                {Object.keys(compare.source_diff).length === 0 ? (
                  <Feedback kind="empty">{t("No source revision differences.")}</Feedback>
                ) : (
                  <ul className="orbit-stack">
                    {Object.entries(compare.source_diff).map(([key, value]) => (
                      <li key={key}>
                        <strong>{key}</strong>: {String(value.left)} → {String(value.right)}
                      </li>
                    ))}
                  </ul>
                )}
                <h3>{t("Evaluation summary differences")}</h3>
                {Object.keys(compare.evaluation_diff).length === 0 ? (
                  <Feedback kind="empty">{t("No evaluation summary differences.")}</Feedback>
                ) : (
                  <ul className="orbit-stack">
                    {Object.entries(compare.evaluation_diff).map(([key, value]) => (
                      <li key={key}>
                        <strong>{key}</strong>: {String(value.left)} → {String(value.right)}
                      </li>
                    ))}
                  </ul>
                )}
              </section>
            ) : null}

            {rows.length > 1 && !compare ? (
              <Feedback kind="empty">{t(selectedRows.length === 2 ? "Select Compare selected to view differences." : "Select two policies to compare.")}</Feedback>
            ) : null}
            {rows.length === 0 && !loading ? <Feedback kind="empty">{t("Save a checkpoint as a policy to compare results and download artifacts.")}</Feedback> : null}
            {rows.length > 0 ? (
              <ul className="policy-cards">
                {rows.map(row => (
                  <li key={row.policy.id}>
                    <label>
                      <input type="checkbox" checked={selected.includes(row.policy.id)}
                        disabled={busy} onChange={() => toggleSelect(row.policy.id)}
                        aria-label={t("Select {0}", row.policy.name)} />
                      <strong>{row.policy.name}</strong>
                      <Badge tone={STATUS_TONE[row.status]}>{t(STATUS_MESSAGE[row.status])}</Badge>
                    </label>
                    <dl>
                      <div><dt>{t("Experiment")}</dt><dd>{row.experiment_name}</dd></div>
                      <div><dt>{t("Model revision")}</dt><dd><code>{row.model_revision_id}</code></dd></div>
                      {row.evaluation_status === "failed" && <div><dt>{t("Evaluation")}</dt><dd><Badge tone="yellow">{t("Failed")}</Badge></dd></div>}
                      <div><dt>{t("Resume checkpoint")}</dt><dd><code>{row.resume_checkpoint_id}</code></dd></div>
                    </dl>
                    <div className="policy-links">
                      {row.latest_evaluation_id ? (
                        <a href={evaluationLabHref(props.projectId, row.task_id, row.task_revision_id) + "?checkpoint=" + encodeURIComponent(row.checkpoint_id)}>
                          <ActionLabel name="Open evaluation" />
                        </a>
                      ) : (
                        <a href={evaluationLabHref(props.projectId, row.task_id, row.task_revision_id) + "?checkpoint=" + encodeURIComponent(row.checkpoint_id)}>
                          <ActionLabel name="Open Evaluation Lab" />
                        </a>
                      )}
                      <a href={trainingStudioHref(props.projectId, row.task_id, row.task_revision_id) + "?experiment=" + encodeURIComponent(row.experiment_id)}>
                        <ActionLabel name="Continue training" />
                      </a>
                    </div>
                    <div className="policy-links policy-downloads">
                      {row.downloads.checkpoint_pt ? (
                        <a href={row.downloads.checkpoint_pt}><ActionLabel name="Download PT" /></a>
                      ) : null}
                      {row.downloads.policy_onnx ? (
                        <a href={row.downloads.policy_onnx}><ActionLabel name="Download ONNX" /></a>
                      ) : null}
                      {row.downloads.eval_video ? (
                        <a href={row.downloads.eval_video}><ActionLabel name="Download video" /></a>
                      ) : null}
                      {row.downloads.export_bundle ? (
                        <a href={row.downloads.export_bundle}><ActionLabel name="Download export bundle" /></a>
                      ) : null}
                    </div>
                    <Button className="policy-archive" disabled={busy} onClick={() => void onArchive(row.policy.id)}>
                      <ActionLabel name="Archive" />
                    </Button>
                  </li>
                ))}
              </ul>
            ) : null}
          </section>

        </div>
      </main>
    </div>
  );
}
