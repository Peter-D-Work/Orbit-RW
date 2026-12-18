import { useT, type Message } from "../i18n";
import { ActionLabel, CheckRow, Button, Feedback, Form, DataTable } from "../design";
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

const READINESS_LABELS: Array<{ key: keyof ModelReadiness; label: Message }> = [
  { key: "files_archived", label: "Files archived" },
  { key: "mujoco_compile_ok", label: "MuJoCo compile" },
  { key: "cpu_simulation_ready", label: "CPU simulation" },
  { key: "mjlab_warp_compatible", label: "MJLab Warp compatibility" },
  { key: "task_configured", label: "Task configured" },
];

function readinessValue(t: ReturnType<typeof useT>, value: boolean, key: keyof ModelReadiness): string {
  if (key === "task_configured") {
    return value ? t("Configured") : t("Not configured");
  }
  return value ? t("Yes") : t("No");
}

export function ModelLibraryPanel({ projectId, onCount }: Props) {
  const t = useT();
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

    try {
      setProgress(file.name);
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
    const next = window.prompt(t("Rename model"), model.name);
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
    if (!window.confirm(t("Archive model \"{0}\"?", model.name))) {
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
    <section id="project-models" className="ws-panel">
      <h2>{t("Model library")}</h2>


      {error ? (
        <Feedback kind="error" request>
          {error}
        </Feedback>
      ) : null}
      {progress ? <Feedback kind="loading">{t("Importing {0}…", progress)}</Feedback> : null}

      <Form className="ws-import-form" onSubmit={onImport}>
        <input
          aria-label={t("Model name")}
          value={name}
          onChange={(event) => setName(event.target.value)}
          placeholder={t("Optional model name")}
          disabled={busy}
        />
        <label className="ws-file">
          <span>{file?.name ?? t("Choose XML or ZIP")}</span>
          <input
            aria-label={t("MJCF file")}
            type="file"
            accept=".xml,.zip,application/zip,text/xml,application/xml"
            disabled={busy}
            onChange={(event) => setFile(event.target.files?.[0] ?? null)}
          />
        </label>
        <Button variant="primary" type="submit" disabled={busy || !file}>
          <ActionLabel name="Import" />
        </Button>
      </Form>

      {models === null ? <Feedback kind="loading">{t("Loading models…")}</Feedback> : null}
      {!error && models && models.length === 0 ? (
        <Feedback kind="empty">{t("No models yet. Choose an XML or ZIP above to import.")}</Feedback>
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
                    <ActionLabel name="Rename" />
                  </Button>
                  <Button type="button" disabled={busy} onClick={() => void onArchive(model)}>
                    <ActionLabel name="Archive" />
                  </Button>
                </div>
              </div>

              <DataTable label={t("Revisions for {0}", model.name)} headings={[t("Revision"), t("Validation"), t("Action")]}>
                {model.revisions.map((revision, index) => (
                  <tr key={revision.id}>
                    <th scope="row">r{revision.revision_number}</th>
                    <td>
                      {revision.validation_status}
                      {revision.validation_status === "invalid" && t(" · no simulation entry from this import")}
                    </td>
                    <td>
                      <a className="orbit-button" data-variant={index === 0 ? "primary" : "default"} href={`/models/${model.id}/revisions/${revision.id}`}>
                        <ActionLabel name="Open Model Studio" />
                      </a>
                    </td>
                  </tr>
                ))}
              </DataTable>

              <details open={models.length === 1}>
                <summary>{t("Readiness")}</summary>
                <dl className="ws-status-grid orbit-stack">
                  {READINESS_LABELS.map(({ key, label }) => (
                    <CheckRow
                      key={key}
                      label={t(label)}
                      ok={model.readiness[key]}
                      result={readinessValue(t, model.readiness[key], key)}
                    />
                  ))}
                </dl>
              </details>
            </li>
          ))}
        </ul>
      ) : null}
    </section>
  );
}
