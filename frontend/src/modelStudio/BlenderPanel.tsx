import { useEffect, useRef, useState, type ChangeEvent } from "react";
import { useT } from "../i18n";
import { ActionLabel, Badge, Button, Feedback } from "../design";
import {
  applyGeometryPatch,
  blenderAddonUrl,
  blenderWorkspaceUrl,
  type GeometryPatchResponse,
} from "./blenderApi";
import { LatestRequestGuard } from "./blenderPanel";

type BlenderPanelProps = {
  modelId: string;
  revisionId: string;
  disabled?: boolean;
  onApplied: (revisionId: string) => void;
};

function formatProblem(item: unknown): string {
  if (typeof item === "string") return item;
  if (item && typeof item === "object" && "message" in item) {
    const message = (item as { message?: unknown }).message;
    if (typeof message === "string") return message;
  }
  try {
    return JSON.stringify(item);
  } catch {
    return String(item);
  }
}

export function BlenderPanel(props: BlenderPanelProps) {
  const t = useT();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const requestGuard = useRef(new LatestRequestGuard());
  const revisionRef = useRef(props.revisionId);
  revisionRef.current = props.revisionId;
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<GeometryPatchResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    requestGuard.current.invalidate();
    setFile(null);
    setPreview(null);
    setError(null);
    setBusy(false);
    if (fileInputRef.current) fileInputRef.current.value = "";
  }, [props.revisionId]);

  async function onPickFile(event: ChangeEvent<HTMLInputElement>) {
    const selected = event.target.files?.[0] ?? null;
    event.target.value = "";
    const token = requestGuard.current.next();
    const revisionId = props.revisionId;
    const isActive = () =>
      requestGuard.current.isCurrent(token) && revisionRef.current === revisionId;
    setPreview(null);
    setError(null);
    setFile(selected);
    if (!selected) {
      setBusy(false);
      return;
    }
    setBusy(true);
    try {
      const result = await applyGeometryPatch(props.modelId, revisionId, selected, true);
      if (!isActive()) return;
      setPreview(result);
    } catch (err) {
      if (!isActive()) return;
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (isActive()) setBusy(false);
    }
  }

  async function onConfirm() {
    if (!file || !preview) return;
    const token = requestGuard.current.next();
    const revisionId = props.revisionId;
    const isActive = () =>
      requestGuard.current.isCurrent(token) && revisionRef.current === revisionId;
    setBusy(true);
    setError(null);
    try {
      const result = await applyGeometryPatch(props.modelId, revisionId, file, false);
      if (!isActive()) return;
      setPreview(result);
      if (result.new_revision_id) {
        props.onApplied(result.new_revision_id);
      } else {
        setError(t("Patch did not create a new revision."));
      }
    } catch (err) {
      if (!isActive()) return;
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (isActive()) setBusy(false);
    }
  }

  function onCancel() {
    requestGuard.current.invalidate();
    setFile(null);
    setPreview(null);
    setError(null);
    setBusy(false);
    if (fileInputRef.current) fileInputRef.current.value = "";
  }

  const valid = preview?.validation_status === "valid";
  const problems: string[] = [
    ...(preview?.invariants.problems ?? []).map(formatProblem),
    ...(preview?.compile.error ? [preview.compile.error] : []),
    ...(preview?.dangling_references.length
      ? [t("{0} dangling reference(s)", preview.dangling_references.length)]
      : []),
  ];

  return (
    <aside className="ms-blender" data-testid="blender-workflow-panel">
      <h3>{t("Blender workflow")}</h3>
      <a
        className="orbit-button"
        data-variant="primary"
        data-testid="blender-export-button"
        href={blenderWorkspaceUrl(props.modelId, props.revisionId)}
        download
      >
        <ActionLabel name="Export to Blender" />
      </a>
      <input
        ref={fileInputRef}
        type="file"
        accept=".zip,.json"
        data-testid="blender-patch-file-input"
        style={{ display: "none" }}
        onChange={(event) => void onPickFile(event)}
      />
      <Button
        type="button"
        data-testid="blender-import-button"
        disabled={props.disabled || busy}
        onClick={() => fileInputRef.current?.click()}
      >
        <ActionLabel name="Import patch" />
      </Button>
      <a
        className="orbit-button"
        data-testid="blender-download-addon"
        href={blenderAddonUrl("extension")}
        download
      >
        <ActionLabel name="Download add-on" />
      </a>
      <a className="ms-blender-legacy" href={blenderAddonUrl("legacy")} download>
        {t("Download add-on (Blender 3.6-4.1)")}
      </a>
      <p className="ms-muted">{t("Select a patch ZIP exported from Blender. A dry-run preview is shown before anything is applied.")}</p>
      {busy ? <Feedback kind="loading">{t("Checking patch…")}</Feedback> : null}
      {error ? <Feedback kind="error">{error}</Feedback> : null}
      {preview ? (
        <div className="ms-blender-preview" data-testid="blender-patch-preview">
          <p>
            <Badge tone={valid ? "lime" : "yellow"}>
              {preview.dry_run ? t("Dry-run preview") : t("Applied")}
            </Badge>{" "}
            <Badge tone={valid ? "lime" : "yellow"}>{valid ? t("Valid") : t("Invalid")}</Badge>
          </p>
          {file ? <p className="ms-muted">{file.name}</p> : null}
          <p>
            {t("Added:")} {preview.diff.added.length} · {t("Changed:")} {preview.diff.changed.length} · {t("Removed:")} {preview.diff.removed.length}
          </p>
          <ul className="ms-blender-diff">
            {preview.diff.added.map((item, index) => (
              <li key={`a-${item.kind}-${item.id}-${index}`}>+ {item.kind} {item.id}</li>
            ))}
            {preview.diff.changed.map((item, index) => (
              <li key={`c-${item.kind}-${item.id}-${index}`}>~ {item.kind} {item.id}{item.source_path ? ` (${item.source_path})` : ""}</li>
            ))}
            {preview.diff.removed.map((item, index) => (
              <li key={`r-${item.kind}-${item.id}-${index}`}>- {item.kind} {item.id}</li>
            ))}
          </ul>
          {preview.diagnostics.length > 0 ? (
            <ul className="ms-blender-diagnostics">
              {preview.diagnostics.map((item, index) => (
                <li key={`d-${item.code}-${index}`} data-level={item.level}>{item.level}: {item.message}</li>
              ))}
            </ul>
          ) : null}
          {problems.length > 0 ? (
            <ul className="ms-blender-diagnostics">
              {problems.map((item, index) => <li key={`p-${index}`} data-level="ERROR">{item}</li>)}
            </ul>
          ) : null}
          {preview.dry_run && valid ? (
            <>
              <p className="ms-muted">{t("Confirm creates a new model revision.")}</p>
              <div className="ms-blender-actions">
                <Button type="button" variant="primary" data-testid="blender-confirm-apply" disabled={busy} onClick={() => void onConfirm()}>
                  {t("Confirm apply")}
                </Button>
                <Button type="button" disabled={busy} onClick={onCancel}>
                  {t("Cancel")}
                </Button>
              </div>
            </>
          ) : null}
          {preview.dry_run && !valid ? (
            <Button type="button" disabled={busy} onClick={onCancel}>
              {t("Cancel")}
            </Button>
          ) : null}
          {!preview.dry_run && preview.new_revision_id ? (
            <p data-testid="blender-patch-applied">
              {t("Applied as revision r{0}.", preview.new_revision_number ?? "?")}
            </p>
          ) : null}
        </div>
      ) : null}
    </aside>
  );
}
