import { CheckRow, Button, Feedback, Form, DataTable } from "../design";
import { useEffect, useState, type FormEvent } from "react";
import {
  archiveProjectModel,
  importProjectModel,
  listProjectModels,
  renameProjectModel,
  type ApiError,
  type ModelLibraryItem,
  type ModelReadiness,
} from "./api";

type Props = {
  projectId: string;
  onCount: (count: number) => void;
};

const READINESS_LABELS: Array<{ key: keyof ModelReadiness; label: string }> = [
  { key: "files_archived", label: "Files archived" },
  { key: "mujoco_compile_ok", label: "MuJoCo compile" },
  { key: "cpu_simulation_ready", label: "CPU simulation" },
  { key: "mjlab_warp_compatible", label: "MJLab Warp compatibility" },
  { key: "task_configured", label: "Task configured" },
];

function readinessValue(value: boolean, key: keyof ModelReadiness): string {
  if (key === "task_configured") {
    return value ? "Configured" : "Not configured";
  }
  return value ? "Yes" : "No";
}

export function ModelLibraryPanel({ projectId, onCount }: Props) {
  const [models, setModels] = useState<ModelLibraryItem[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [progress, setProgress] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function refresh() {
    setError(null);
    try {
      const items = await listProjectModels(projectId);
      setModels(items);
      onCount(items.length);
    } catch (err) {
      const apiError = err as ApiError;
      setError(apiError.message || "Failed to load models");
      setModels([]);
    }
  }

  useEffect(() => {
    void refresh();
  }, [projectId]);

  async function onImport(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!file || busy) {
      return;
    }
    const form = event.currentTarget;
    setBusy(true);
    setError(null);
    setProgress(`Uploading ${file.name}…`);
    try {
      setProgress(`Importing ${file.name}…`);
      await importProjectModel(projectId, file, name);
      form.reset();
      setFile(null);
      setName("");
      setProgress(null);
      await refresh();
    } catch (err) {
      const apiError = err as ApiError;
      setError(apiError.message || "Import failed");
      setProgress(null);
    } finally {
      setBusy(false);
    }
  }

  async function onRename(model: ModelLibraryItem) {
    const next = window.prompt("Rename model", model.name);
    if (next == null) {
      return;
    }
    const trimmed = next.trim();
    if (!trimmed || trimmed === model.name) {
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await renameProjectModel(projectId, model.id, trimmed);
      await refresh();
    } catch (err) {
      const apiError = err as ApiError;
      setError(apiError.message || "Failed to rename model");
    } finally {
      setBusy(false);
    }
  }

  async function onArchive(model: ModelLibraryItem) {
    if (!window.confirm(`Archive model "${model.name}"?`)) {
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await archiveProjectModel(projectId, model.id);
      await refresh();
    } catch (err) {
      const apiError = err as ApiError;
      setError(apiError.message || "Failed to archive model");
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="ws-panel">
      <h2>Model library</h2>
      <p className="ws-muted">Import an MJCF XML or ZIP, then open a revision in Model Studio.</p>

      {error ? (
        <Feedback kind="error">
          {error}
        </Feedback>
      ) : null}
      {progress ? <Feedback kind="loading">{progress}</Feedback> : null}

      <Form className="ws-import-form" onSubmit={onImport}>
        <input
          aria-label="Model name"
          value={name}
          onChange={(event) => setName(event.target.value)}
          placeholder="Optional model name"
          disabled={busy}
        />
        <input
          aria-label="MJCF file"
          type="file"
          accept=".xml,.zip,application/zip,text/xml,application/xml"
          disabled={busy}
          onChange={(event) => setFile(event.target.files?.[0] ?? null)}
        />
        <Button variant="primary" type="submit" disabled={busy || !file}>
          Import
        </Button>
      </Form>

      {models === null ? <Feedback kind="loading">Loading models…</Feedback> : null}
      {!error && models && models.length === 0 ? (
        <Feedback kind="empty">No models yet. Choose an XML or ZIP above to import.</Feedback>
      ) : null}

      {models && models.length > 0 ? (
        <ul className="ws-list">
          {models.map((model) => (
            <li key={model.id} className="ws-model-item">
              <div className="ws-model-heading">
                <div>
                  <strong>{model.name}</strong>
                  <p className="ws-muted">
                    <code>{model.id}</code>
                    {model.original_sha256 ? ` · sha256 ${model.original_sha256.slice(0, 12)}…` : null}
                  </p>
                </div>
                <div className="ws-actions">
                  <Button type="button" disabled={busy} onClick={() => void onRename(model)}>
                    Rename
                  </Button>
                  <Button type="button" disabled={busy} onClick={() => void onArchive(model)}>
                    Archive
                  </Button>
                </div>
              </div>

              <dl className="ws-status-grid orbit-stack">
                {READINESS_LABELS.map(({ key, label }) => (
                  <CheckRow
                    key={key}
                    label={label}
                    ok={model.readiness[key]}
                    result={readinessValue(model.readiness[key], key)}
                  />
                ))}
              </dl>

              <DataTable label={`Revisions for ${model.name}`} headings={["Revision", "Validation", "Action"]}>
                {model.revisions.map((revision) => (
                  <tr key={revision.id}>
                    <th scope="row">r{revision.revision_number}</th>
                    <td>
                      {revision.validation_status}
                      {revision.validation_status === "invalid" && " · no simulation entry from this import"}
                    </td>
                    <td>
                      <a className="orbit-button" data-variant="primary" href={`/models/${model.id}/revisions/${revision.id}`}>
                        Open Model Studio
                      </a>
                    </td>
                  </tr>
                ))}
              </DataTable>
            </li>
          ))}
        </ul>
      ) : null}
    </section>
  );
}
