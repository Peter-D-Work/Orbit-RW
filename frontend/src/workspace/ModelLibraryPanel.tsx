import { useT, type Message } from "../i18n";
import { ActionLabel, CheckRow, Button, Feedback, Form, DataTable } from "../design";
import { ModelPortrait } from "./ModelPortrait";
import { useRef, useEffect, useState, type FormEvent } from "react";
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
  visible: boolean;
  onModels: (items: ModelLibraryItem[]) => void;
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

export function ModelLibraryPanel({ projectId, onModels, visible }: Props) {
  const t = useT();
  const picker = useRef<HTMLDialogElement>(null);
  const [models, setModels] = useState<ModelLibraryItem[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [importError, setImportError] = useState<string | null>(null);
  const [progress, setProgress] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function refresh() {
    setError(null);
    try {
      const items = await listProjectModels(projectId);
      setModels(items);
      onModels(items);
    } catch (err) {
      const apiError = err as ApiError;
      setError(apiError.message || "Failed to load models");
      setModels([]);
      onModels([]);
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
    setImportError(null);
    setBusy(true);
    setError(null);

    try {
      setProgress(file.name);
      await importProjectModel(projectId, file, name);
      picker.current?.close();
      form.reset();
      setFile(null);
      setName("");
      setProgress(null);
      await refresh();
    } catch (err) {
      const apiError = err as ApiError;
      setImportError(apiError.message || "Import failed");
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
      <div className="hub-heading">
        <h2>{t("Model library")}</h2>
        <Button variant="primary" aria-haspopup="dialog" onClick={() => picker.current?.showModal()}>
          <ActionLabel name="Import model" />
        </Button>
      </div>
      {error && <Feedback kind="error" request>{error}</Feedback>}
      <dialog className="orbit-settings import-picker" ref={picker} aria-labelledby="import-title"
        onCancel={event => { if (busy) event.preventDefault(); }}>
        <header><h2 id="import-title">{t("Import model")}</h2>
          <Button disabled={busy} onClick={() => picker.current?.close()}><ActionLabel name="Close" /></Button>
        </header>
      {importError && <Feedback kind="error" request>{importError}</Feedback>}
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
            onChange={(event) => { setImportError(null); setFile(event.target.files?.[0] ?? null); }}
          />
        </label>
        <Button variant="primary" type="submit" disabled={busy || !file}>
          <ActionLabel name="Import" />
        </Button>
      </Form>
      </dialog>

      {models === null ? <Feedback kind="loading">{t("Loading models…")}</Feedback> : null}
      {!error && models && models.length === 0 ? (
        <Feedback kind="empty">{t("No models yet. Choose an XML or ZIP above to import.")}</Feedback>
      ) : null}

      {visible && models && models.length > 0 ? (
        <ul className="ws-list">
          {models.map((model) => (
            <li key={model.id} className="ws-model-item">
              {model.revisions[0] && <a className="model-shot" aria-label={model.name}
                href={`/models/${model.id}/revisions/${model.revisions[0].id}`}>
                <ModelPortrait model={model.id} revision={model.revisions[0].id} />
              </a>}
              <div className="model-info">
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

              <details>
                <summary>{t("Readiness")} · {READINESS_LABELS.filter(({key}) => model.readiness[key]).length}/{READINESS_LABELS.length}</summary>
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
              </div>
            </li>
          ))}
        </ul>
      ) : null}
    </section>
  );
}
