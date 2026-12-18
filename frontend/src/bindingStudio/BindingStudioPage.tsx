import { useTrainingContext } from "../design/useTrainingContext";
import { TaskContext } from "../design/TaskContext";
import { RevisionHistory } from "../design/RevisionHistory";
import { useT } from "../i18n";
import { useEffect, useState, type FormEvent } from "react";
import { Button, Feedback, Form } from "../design";
import { listProjectModels } from "../workspace/api";
import {
  bindingStudioHref,
  fetchBindingStatus,
  fetchBindingSuggestions,
  fetchTaskRevision,
  saveTaskRoleBinding,
} from "./api";
import {
  bindingFromApi,
  emptyBinding,
  type BindingStatusReport,
  type ModelOption,
  type TaskRoleBinding,
} from "./types";

type Props = {
  projectId: string;
  taskId: string;
  revisionId: string;
};

function linesToList(value: string): string[] {
  return value
    .split(/[\n,]/)
    .map((item) => item.trim())
    .filter(Boolean);
}

const roleFields = [
  ["controlled_joints", "Controlled joints"],
  ["actuators", "Actuators"],
  ["contact_bodies", "Contact bodies"],
  ["pose_sensors", "Pose sensors"],
  ["target_sites", "Target sites"],
] as const;

export function BindingStudioPage(props: Props) {
  const t = useT();
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [suggesting, setSuggesting] = useState(false);
  const [checking, setChecking] = useState(false);
  const [taskName, setTaskName] = useState("");
  const [revisionNumber, setRevisionNumber] = useState(1);
  const [currentRevisionId, setCurrentRevisionId] = useState(props.revisionId);
  const training = useTrainingContext(props.projectId, currentRevisionId);
  const [contentHash, setContentHash] = useState("");
  // Preserve delimiters and the caret until the user submits the draft.
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [binding, setBinding] = useState<TaskRoleBinding>(emptyBinding);
  const [models, setModels] = useState<ModelOption[]>([]);
  const [modelRevisionId, setModelRevisionId] = useState("");
  const [status, setStatus] = useState<BindingStatusReport | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    setCurrentRevisionId(props.revisionId);
    Promise.all([fetchTaskRevision(props.taskId, props.revisionId), listProjectModels(props.projectId)])
      .then(([revision, modelItems]) => {
        if (cancelled) return;
        setTaskName(revision.name);
        setRevisionNumber(revision.revision_number);
        setCurrentRevisionId(revision.revision_id);
        setContentHash(revision.content_sha256);
        const next = bindingFromApi(revision.role_binding);
        setBinding(next);
        const options: ModelOption[] = [];
        for (const model of modelItems) {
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
        const preferred =
          next.model_revision_id && options.some((item) => item.revisionId === next.model_revision_id)
            ? next.model_revision_id
            : (options[0]?.revisionId ?? "");
        setModelRevisionId(preferred);
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to load binding studio");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [props.projectId, props.taskId, props.revisionId]);

  async function applySuggestions() {
    if (!modelRevisionId) {
      setError("Select a model revision before applying suggestions");
      return;
    }
    setError(null);
    setStatus(null);
    setSuggesting(true);
    try {
      const suggestions = await fetchBindingSuggestions(modelRevisionId);
      setDrafts({});
      setBinding((current) => ({
        ...current,
        base_body: (suggestions.base_body as string | null | undefined) ?? current.base_body,
        controlled_joints: [...(suggestions.controlled_joints ?? current.controlled_joints)],
        actuators: [...(suggestions.actuators ?? current.actuators)],
        contact_bodies: [...(suggestions.contact_bodies ?? current.contact_bodies)],
        pose_sensors: [...(suggestions.pose_sensors ?? current.pose_sensors)],
        target_sites: [...(suggestions.target_sites ?? current.target_sites)],
      }));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to apply suggestions");
    } finally {
      setSuggesting(false);
    }
  }

  async function onCheckStatus() {
    if (!modelRevisionId) {
      setError("Select a model revision to evaluate binding status");
      return;
    }
    setChecking(true);
    setError(null);
    try {
      const report = await fetchBindingStatus(
        props.taskId,
        currentRevisionId,
        modelRevisionId,
        binding,
      );
      setStatus(report);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Status check failed");
    } finally {
      setChecking(false);
    }
  }

  async function onSave(event: FormEvent) {
    event.preventDefault();
    if (!modelRevisionId) {
      setError("Select a model revision before saving the binding");
      return;
    }
    setSaving(true);
    setError(null);
    try {
      const next = { ...binding };
      for (const [field] of roleFields) {
        if (drafts[field] !== undefined) next[field] = linesToList(drafts[field]);
      }
      const saved = await saveTaskRoleBinding(
        props.taskId,
        currentRevisionId,
        next,
        modelRevisionId,
      );
      setCurrentRevisionId(saved.revision_id);
      setRevisionNumber(saved.revision_number);
      setContentHash(saved.content_sha256);
      setBinding(bindingFromApi(saved.role_binding));
      setDrafts({});
      window.history.replaceState(
        {},
        "",
        bindingStudioHref(props.projectId, saved.task_id, saved.revision_id),
      );
      const report = await fetchBindingStatus(saved.task_id, saved.revision_id, modelRevisionId);
      setStatus(report);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save role binding");
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="ws binding-studio" data-testid="binding-studio">
      <TaskContext {...props} current="Role Binding" training={training} revisionId={currentRevisionId} name={taskName} revisionNumber={revisionNumber}>
        {contentHash && <RevisionHistory {...props} revisionId={currentRevisionId} href={bindingStudioHref} />}
      </TaskContext>
      <main className="ws-shell binding-studio-layout">

        {loading ? <Feedback kind="loading">{t("Loading binding…")}</Feedback> : null}
        {error ? <Feedback kind="error" request>{error}</Feedback> : null}

        {!loading && contentHash ? (
          <div className="binding-studio-grid">
            <Form id="binding-edit" className="orbit-stack" onChange={() => setStatus(null)} onSubmit={onSave} data-testid="binding-form">
              <section className="ws-panel" aria-label={t("Model revision")}>
                <h2>{t("Model revision")}</h2>
                <label className="binding-field">
                  <span>{t("Validate against")}</span>
                  <select
                    name="model_revision_id"
                    disabled={suggesting || saving || checking}
                    value={modelRevisionId}
                    onChange={(event) => setModelRevisionId(event.target.value)}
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
                <p className="ws-muted">
                  {t("Content hash:")} <code>{contentHash.slice(0, 12)}…</code>
                </p>
                <Button type="button" onClick={() => void applySuggestions()} disabled={suggesting || saving || checking || !modelRevisionId}>
                  {suggesting ? t("Loading…") : t("Apply suggestions")}
                </Button>
              </section>

              <section className="ws-panel" aria-label={t("Role slots")}>
                <h2>{t("Role slots")}</h2>
                <p className="ws-muted">{t("Enter one model name per line.")}</p>
                <label className="binding-field">
                  <span>{t("Base body")}</span>
                  <input
                    name="base_body"
                    disabled={suggesting || saving}
                    value={binding.base_body ?? ""}
                    onChange={(event) =>
                      setBinding((current) => ({
                        ...current,
                        base_body: event.target.value.trim() || null,
                      }))
                    }
                  />
                </label>
                {roleFields.map(([field, label]) => (
                  <label key={field} className="binding-field">
                    <span>{t(label)}</span>
                    <textarea
                      name={field}
                      disabled={suggesting || saving}
                      value={drafts[field] ?? binding[field].join("\n")}
                      onChange={event => setDrafts({ ...drafts, [field]: event.target.value })}
                    />
                  </label>
                ))}
              </section>
            </Form>

            <aside className="ws-panel orbit-stack" aria-label={t("Binding status")}>
              <Button form="binding-edit" type="submit" variant="primary" disabled={suggesting || saving || checking || !modelRevisionId}>
                {saving ? t("Saving…") : t("Save Role Binding")}
              </Button>
              <h2>{t("Binding status")}</h2>
              <p className="ws-muted">
                {t("Check the saved revision after changing model structure.")}
              </p>
              <Button type="button" onClick={() => void onCheckStatus()} disabled={suggesting || checking || saving || !modelRevisionId}>
                {checking ? t("Checking…") : t("Check status")}
              </Button>
              {status ? (
                <>
                  <p className="binding-status" data-status={status.status} data-testid="binding-status">
                    <span>{t("Status:")}</span><strong>{status.status === "valid" ? t("Valid") : status.status === "invalid" ? t("Invalid") : status.status === "unbound" ? t("Unbound") : status.status}</strong>
                  </p>
                  {status.diagnostics.length > 0 ? (
                    <ul className="binding-diagnostics">
                      {status.diagnostics.map((item) => (
                        <li key={`${item.code}-${item.target}-${item.message}`}>
                          <strong>{item.level}</strong> {item.message}
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="ws-muted">{t("No diagnostics.")}</p>
                  )}
                </>
              ) : (
                <Feedback kind="empty">{t("Run a status check against the selected model revision.")}</Feedback>
              )}
            </aside>
          </div>
        ) : null}
      </main>
    </div>
  );
}
