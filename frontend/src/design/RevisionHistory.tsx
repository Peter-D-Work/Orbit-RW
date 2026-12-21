import { useRef, useState } from "react";
import { fetchTaskRevision, listProjectTasks } from "../sceneStudio/api";
import { useT } from "../i18n";
import { ActionLabel, Button, Feedback } from "./Controls";

type Props = {
  projectId: string;
  taskId: string;
  revisionId: string;
  href: (project: string, task: string, revision: string) => string;
};

export function RevisionHistory({ projectId, taskId, revisionId, href }: Props) {
  const t = useT();
  const dialog = useRef<HTMLDialogElement>(null);
  const [versions, setVersions] = useState<Map<string, number>>(new Map());
  const [failed, setFailed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [more, setMore] = useState<string[]>([]);

  // There is no history endpoint. Follow actual parents, including branches from older drafts.
  async function load(pending?: string[]) {
    setBusy(true);
    setFailed(false);
    const found = pending ? new Map(versions) : new Map<string, number>();
    try {
      if (!pending) {
        const latest = (await listProjectTasks(projectId)).find(item => item.task_id === taskId);
        pending = latest ? [revisionId, latest.latest_revision_id] : [revisionId];
      }
      const queue = [...pending];
      for (let n = 0; queue.length && n < 12 && dialog.current?.open; n++) {
        const id = queue.shift()!;
        if (found.has(id)) continue;
        const revision = await fetchTaskRevision(taskId, id);
        found.set(id, revision.revision_number);
        setVersions(new Map(found));
        if (revision.parent_revision_id) queue.push(revision.parent_revision_id);
      }
      setMore(queue);
    } catch {
      setFailed(true);
    } finally {
      setBusy(false);
    }
  }

  return <>
    <Button aria-haspopup="dialog" disabled={busy} onClick={() => {
      dialog.current?.showModal();
      setVersions(new Map());
      void load();
    }}><ActionLabel name="Revisions" /></Button>
    <dialog className="orbit-settings revision-history" ref={dialog} aria-label={t("Revisions")}>
      <header>
        <h2>{t("Revisions")}</h2>
        <Button aria-label={t("Close")} onClick={() => dialog.current?.close()}>×</Button>
      </header>
      <p>{t("Unsaved changes will be lost when switching revisions.")}</p>
      <div className="orbit-stack">
        {[...versions].sort((a,b) => b[1] - a[1]).map(([id, number]) =>
          <a key={id} href={href(projectId, taskId, id)} aria-current={revisionId === id ? "page" : undefined}>
            <strong>r{number}</strong><code>{id}</code>
          </a>)}
      </div>
      {busy && <Feedback kind="loading">{t("Loading…")}</Feedback>}
      {failed ? <Feedback kind="error">{t("Failed to list revisions")}</Feedback> :
        !busy && more.length > 0 && <Button onClick={() => void load(more)}>{t("Older revisions")}</Button>}
    </dialog>
  </>;
}
