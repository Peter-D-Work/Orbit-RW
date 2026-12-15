import { useEffect, useState, type FormEvent } from "react";
import { Brand, Button, Feedback, Form, ProjectNav } from "../design";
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

function listToLines(values: string[]): string {
  return values.join("\n");
}

export function BindingStudioPage(props: Props) {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [checking, setChecking] = useState(false);
  const [taskName, setTaskName] = useState("");
  const [revisionNumber, setRevisionNumber] = useState(1);
  const [currentRevisionId, setCurrentRevisionId] = useState(props.revisionId);
  const [contentHash, setContentHash] = useState("");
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
    try {
      const suggestions = await fetchBindingSuggestions(modelRevisionId);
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
      const saved = await saveTaskRoleBinding(
        props.taskId,
        currentRevisionId,
        binding,
        modelRevisionId,
      );
      setCurrentRevisionId(saved.revision_id);
      setRevisionNumber(saved.revision_number);
      setContentHash(saved.content_sha256);
      setBinding(bindingFromApi(saved.role_binding));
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
      <header className="ws-bar">
        <Brand />
        <ProjectNav projectId={props.projectId} />
      </header>

      <main className="ws-shell binding-studio-layout">
        <header className="ws-header">
          <div>
            <h1>Role Binding</h1>
            <p>
              {taskName || "Task"} · revision #{revisionNumber} · map roles onto model names ·{" "}
              <code>{currentRevisionId}</code>
            </p>
          </div>
          <div className="task-header-links">
            <a href={`/projects/${props.projectId}`}>Back to project</a>
          </div>
        </header>

        {loading ? <Feedback kind="loading">Loading binding…</Feedback> : null}
        {error ? <Feedback kind="error">{error}</Feedback> : null}

        {!loading ? (
          <div className="binding-studio-grid">
            <Form className="orbit-stack" onSubmit={onSave} data-testid="binding-form">
              <section className="ws-panel" aria-label="Model revision">
                <h2>Model revision</h2>
                <label className="binding-field">
                  <span>Validate against</span>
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
                <p className="ws-muted">
                  Content hash: <code>{contentHash.slice(0, 12)}…</code>
                </p>
                <Button type="button" onClick={() => void applySuggestions()} disabled={!modelRevisionId}>
                  Apply suggestions
                </Button>
              </section>

              <section className="ws-panel" aria-label="Role slots">
                <h2>Role slots</h2>
                <label className="binding-field">
                  <span>Base body</span>
                  <input
                    name="base_body"
                    value={binding.base_body ?? ""}
                    onChange={(event) =>
                      setBinding((current) => ({
                        ...current,
                        base_body: event.target.value.trim() || null,
                      }))
                    }
                  />
                </label>
                <label className="binding-field">
                  <span>Controlled joints</span>
                  <textarea
                    name="controlled_joints"
                    value={listToLines(binding.controlled_joints)}
                    onChange={(event) =>
                      setBinding((current) => ({
                        ...current,
                        controlled_joints: linesToList(event.target.value),
                      }))
                    }
                  />
                </label>
                <label className="binding-field">
                  <span>Actuators</span>
                  <textarea
                    name="actuators"
                    value={listToLines(binding.actuators)}
                    onChange={(event) =>
                      setBinding((current) => ({
                        ...current,
                        actuators: linesToList(event.target.value),
                      }))
                    }
                  />
                </label>
                <label className="binding-field">
                  <span>Contact bodies</span>
                  <textarea
                    name="contact_bodies"
                    value={listToLines(binding.contact_bodies)}
                    onChange={(event) =>
                      setBinding((current) => ({
                        ...current,
                        contact_bodies: linesToList(event.target.value),
                      }))
                    }
                  />
                </label>
                <label className="binding-field">
                  <span>Pose sensors</span>
                  <textarea
                    name="pose_sensors"
                    value={listToLines(binding.pose_sensors)}
                    onChange={(event) =>
                      setBinding((current) => ({
                        ...current,
                        pose_sensors: linesToList(event.target.value),
                      }))
                    }
                  />
                </label>
                <label className="binding-field">
                  <span>Target sites</span>
                  <textarea
                    name="target_sites"
                    value={listToLines(binding.target_sites)}
                    onChange={(event) =>
                      setBinding((current) => ({
                        ...current,
                        target_sites: linesToList(event.target.value),
                      }))
                    }
                  />
                </label>
              </section>

              <Button type="submit" variant="primary" disabled={saving}>
                {saving ? "Saving…" : "Save Role Binding"}
              </Button>
            </Form>

            <aside className="ws-panel orbit-stack" aria-label="Binding status">
              <h2>Binding status</h2>
              <p className="ws-muted">
                Re-check after the model structure changes. Invalid bindings cannot be used silently.
              </p>
              <Button type="button" onClick={() => void onCheckStatus()} disabled={checking || !modelRevisionId}>
                {checking ? "Checking…" : "Check status"}
              </Button>
              {status ? (
                <>
                  <p className="binding-status" data-status={status.status} data-testid="binding-status">
                    Status: {status.status}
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
                    <p className="ws-muted">No diagnostics.</p>
                  )}
                </>
              ) : (
                <Feedback kind="empty">Run a status check against the selected model revision.</Feedback>
              )}
            </aside>
          </div>
        ) : null}
      </main>
    </div>
  );
}
