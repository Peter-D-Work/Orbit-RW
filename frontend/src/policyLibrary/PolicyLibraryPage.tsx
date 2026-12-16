import { useEffect, useMemo, useState, type FormEvent } from "react";
import {
  ActionLabel,
  Badge,
  Button,
  DataTable,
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
      <main className="ws-shell">
        <header className="ws-header">
          <div>
            <h1>{t("Policy library")}</h1>
            <p className="ws-muted">
              {t("Name checkpoints, open evaluations, and download existing artifacts.")}
            </p>
          </div>
        </header>

        {loading ? <Feedback kind="loading">{t("Loading policies…")}</Feedback> : null}
        {error ? (
          <Feedback kind="error" request>
            {error}
          </Feedback>
        ) : null}

        <section className="ws-panel" aria-label={t("Name a policy")}>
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
                    {row.experiment_name} · iter {row.checkpoint.iteration} · {row.checkpoint.id.slice(0, 12)}…
                  </option>
                ))}
              </select>
            </label>
            <Button type="submit" variant="primary" disabled={busy || !name.trim() || !checkpointId}>
              <ActionLabel name="Save policy" />
            </Button>
          </Form>
        </section>

        <section className="ws-panel" aria-label={t("Policies")}>
          <div className="evaluation-controls">
            <h2>{t("Policies")}</h2>
            <Button type="button" disabled={busy || selected.length !== 2} onClick={() => void onCompare()}>
              <ActionLabel name="Compare selected" />
            </Button>
          </div>
          {rows.length === 0 && !loading ? <Feedback kind="empty">{t("No named policies yet.")}</Feedback> : null}
          {rows.length > 0 ? (
            <DataTable
              label={t("Policies")}
              headings={[
                t("Select policy"),
                t("Name"),
                t("Experiment"),
                t("Model revision"),
                t("Policy status"),
                t("Policy actions"),
              ]}
            >
              {rows.map((row) => (
                <tr key={row.policy.id}>
                  <td>
                    <input
                      type="checkbox"
                      checked={selected.includes(row.policy.id)}
                      onChange={() => toggleSelect(row.policy.id)}
                      aria-label={t("Select {0}", row.policy.name)}
                    />
                  </td>
                  <td>{row.policy.name}</td>
                  <td>{row.experiment_name}</td>
                  <td>
                    <code>{row.model_revision_id.slice(0, 14)}…</code>
                  </td>
                  <td>
                    <Badge tone={STATUS_TONE[row.status]}>{t(STATUS_MESSAGE[row.status])}</Badge>
                  </td>
                  <td>
                    <div className="orbit-stack">
                      {row.latest_evaluation_id ? (
                        <a href={evaluationLabHref(props.projectId, row.task_id, row.task_revision_id)}>
                          <ActionLabel name="Open evaluation" />
                        </a>
                      ) : (
                        <a href={evaluationLabHref(props.projectId, row.task_id, row.task_revision_id)}>
                          <ActionLabel name="Open Evaluation Lab" />
                        </a>
                      )}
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
                      <a href={trainingStudioHref(props.projectId, row.task_id, row.task_revision_id)}>
                        <ActionLabel name="Continue training" />
                      </a>
                      <span className="ws-muted">
                        {t("Resume checkpoint")}: <code>{row.resume_checkpoint_id}</code>
                      </span>
                      <Button type="button" disabled={busy} onClick={() => void onArchive(row.policy.id)}>
                        <ActionLabel name="Archive" />
                      </Button>
                    </div>
                  </td>
                </tr>
              ))}
            </DataTable>
          ) : null}
        </section>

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

        {selectedRows.length === 2 && !compare ? (
          <Feedback kind="empty">{t("Select Compare selected to view differences.")}</Feedback>
        ) : null}
      </main>
    </div>
  );
}
