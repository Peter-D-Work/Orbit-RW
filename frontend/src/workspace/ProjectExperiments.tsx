import { useEffect, useRef, useState } from "react";
import { ActionLabel, Badge, Button, Feedback } from "../design";
import { useT } from "../i18n";
import { fetchTaskRevision } from "../sceneStudio/api";
import type { TaskSummary } from "../sceneStudio/types";
import { taskCreateHref } from "../taskStudio/api";
import { listRuns, trainingStudioHref } from "../trainingStudio/api";
import type { ExperimentRun, ExperimentSpec } from "../trainingStudio/types";

type Revision = { taskId: string; name: string; number?: number };
type RunEntry = { experiment: ExperimentSpec; run: ExperimentRun };
const activeLabels = { running: "Running", starting: "Starting", paused: "Paused", stopping: "Stopping" } as const;

export function useActiveRuns(experiments: ExperimentSpec[] | undefined, enabled: boolean, preview = false) {
  const [latest, setLatest] = useState<RunEntry>();
  const [entries, setEntries] = useState<RunEntry[]>();
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    if ((!enabled && !preview) || !experiments) return;
    let cancelled = false;
    let timer: number;
    async function refresh(list: ExperimentSpec[]) {
      let trained: RunEntry | undefined;
      const found: RunEntry[] = [];
      let incomplete = false;
      // The runs endpoint is per experiment. Limit concurrent requests on large projects.
      for (let index = 0; index < list.length && !cancelled; index += 4) {
        await Promise.all(list.slice(index, index + 4).map(async experiment => {
          try {
            const runs = await listRuns(experiment.id);
            for (const run of runs) {
              if (run.kind === "train" && !["pending_approval", "rejected"].includes(run.status) && (!trained || run.created_at > trained.run.created_at)) trained = {experiment, run};
              if (Object.hasOwn(activeLabels, run.status)) found.push({ experiment, run });
            }
          } catch { incomplete = true; }
        }));
      }
      if (cancelled) return;
      setEntries(found.sort((a,b) => b.run.created_at.localeCompare(a.run.created_at)));
      setFailed(incomplete);
      setLatest(trained);
      if (enabled) timer = window.setTimeout(() => void refresh(list), 10000);
    }
    void refresh(experiments);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [enabled, experiments, preview]);
  return { entries, failed, latest };
}

export function ProjectExperiments({ projectId, tasks, experiments, error, runs, partial, active }: {
  projectId: string;
  tasks: TaskSummary[] | null;
  experiments?: ExperimentSpec[];
  error: boolean;
  runs?: RunEntry[];
  partial: boolean;
  active: boolean;
}) {
  const t = useT();
  const picker = useRef<HTMLDialogElement>(null);
  const [revisions, setRevisions] = useState<Map<string, Revision>>(new Map());
  const [resolving, setResolving] = useState(true);
  useEffect(() => {
    let cancelled = false;
    if (!experiments || !tasks) return;
    async function resolve(available: TaskSummary[], specs: ExperimentSpec[]) {
      const found = new Map<string, Revision>();
      const needed = new Set(specs.map(spec => spec.task_revision_id));
      const pending = available.map(task => {
        const { latest_revision_id: id, task_id: taskId, name } = task;
        found.set(id, { taskId, name, number: task.latest_revision_number });
        needed.delete(id);
        return { id, taskId, name };
      });
      setRevisions(new Map(found));
      // Older experiments must open the exact saved revision. The API exposes
      // parent IDs, not a project-wide revision index. Stop once all are found.
      while (!cancelled && pending.length && needed.size) {
        const batch = pending.splice(0, 4);
        await Promise.all(batch.map(async ({ taskId, id, name }) => {
          try {
            const item = await fetchTaskRevision(taskId, id);
            if (needed.delete(id)) found.set(id, { taskId, name: item.name, number: item.revision_number });
            const parent = item.parent_revision_id;
            if (parent && !found.has(parent)) {
              found.set(parent, { taskId, name });
              pending.push({ id: parent, taskId, name });
            }
          } catch { /* Keep known revision links if one history cannot be read. */ }
        }));
        if (!cancelled) setRevisions(new Map(found));
      }
      if (!cancelled) setResolving(false);
    }
    setResolving(true);
    void resolve(tasks, experiments);
    return () => { cancelled = true; };
  }, [tasks, experiments]);

  const items: {experiment: ExperimentSpec; run?: ExperimentRun}[] | undefined = active ? runs :
    experiments?.map(experiment => ({ experiment }));
  return <section className="project-browser" aria-label={t(active ? "Active runs" : "Experiments")}>
    <div className="hub-heading">
      <h2>{t(active ? "Active runs" : "Experiments")}</h2>
      {active && !!items?.length && <a href="#experiments">{t("All experiments")} ↗</a>}
      {!active && !!tasks?.length && <>
        <Button variant="primary" aria-haspopup="dialog" onClick={() => picker.current?.showModal()}>
          <ActionLabel name="New experiment" />
        </Button>
        <dialog className="orbit-settings task-picker" ref={picker} aria-label={t("Select a task")}>
          <header>
            <h2>{t("Select a task")}</h2>
            <Button aria-label={t("Close")} onClick={() => picker.current?.close()}>×</Button>
          </header>
          <p>{t("Copies the task revision scene into the run snapshot. No separate environment config.")}</p>
          <ul className="hub-entries">
            {tasks.map(task => <li key={task.task_id}>
              <a className="hub-row" href={trainingStudioHref(projectId, task.task_id, task.latest_revision_id) + "?new=1"}>
                <strong>{task.name}</strong><small>r{task.latest_revision_number}</small><span aria-hidden="true">↗</span>
              </a>
            </li>)}
          </ul>
        </dialog>
      </>}
      {!active && tasks?.length === 0 &&
        <a className="orbit-button" href={taskCreateHref(projectId)}><ActionLabel name="Create from template" /></a>}
    </div>
    <p className="hub-scope">{t(active
      ? "Active runs across all tasks in this project."
      : "Each experiment uses one task revision and can have multiple runs.")}</p>
    {error ? <Feedback kind="error">{t("Failed to list experiments")}</Feedback> :
      !items ? <Feedback kind="loading">{t("Loading…")}</Feedback> : <>
        {active && partial && <Feedback kind="error">{t("Some runs could not be loaded. Retrying…")}</Feedback>}
        {!items.length && !(active && partial) && <Feedback kind="empty">
          {active ? t("No active runs.") : t("Open Training on a task to create its first experiment.")}{" "}
          <a href={active ? "#experiments" : "#tasks"}>{t(active ? "Experiments" : "Tasks")} ↗</a>
        </Feedback>}
        <ul className="hub-entries" key={active ? "runs" : "experiments"}>
          {items.map(({ experiment, run }) => {
            const revision = revisions.get(experiment.task_revision_id);
            const params = new URLSearchParams({experiment: experiment.id});
            if (run) params.set("run", run.id);
            const href = revision && trainingStudioHref(projectId, revision.taskId, experiment.task_revision_id) + "?" + params;
            const content = <>
              <div>
                <strong>{experiment.name}</strong>
                <small title={experiment.task_revision_id}>
                  {revision ? revision.name + " · " + (revision.number ? "r" + revision.number : "…" + experiment.task_revision_id.slice(-8))
                    : resolving ? t("Loading…") : t("Revision unavailable") + " · " + experiment.task_revision_id}
                </small>
              </div>
              {run ? <div>
                <Badge tone={run.status === "running" ? "mint" : "yellow"}>{t(activeLabels[run.status as keyof typeof activeLabels])}</Badge>
                <small>{t(run.kind === "smoke" ? "Smoke" : "Training")} · …{run.id.slice(-10)}</small>
              </div> : <small>{t("{0} envs · {1} iters", experiment.num_envs, experiment.max_iterations)}</small>}
            </>;
            return <li key={run?.id ?? experiment.id}>
              {href ? <a className="hub-row" href={href}>{content}<span aria-hidden="true">↗</span></a>
                : <div className="hub-row">{content}</div>}
            </li>;
          })}
        </ul>
      </>}
  </section>;
}
