import { useT } from "../i18n";
import { useEffect, useState } from "react";
import { getProjectOverview, type ApiError, type ProjectOverview } from "./api";
import { ActionLabel, MetricRow, Feedback } from "../design";
import { ModelLibraryPanel } from "./ModelLibraryPanel";
import { bindingStudioHref } from "../bindingStudio/api";
import { listProjectTasks, sceneStudioHref } from "../sceneStudio/api";
import { taskDebuggerHref } from "../taskDebugger/api";
import { trainingStudioHref } from "../trainingStudio/api";
import { evaluationLabHref } from "../evaluationLab/api";
import { policyLibraryHref } from "../policyLibrary/api";
import { activityCenterHref } from "../activityCenter/route";
import type { TaskSummary } from "../sceneStudio/types";
import { taskCreateHref, taskStudioHref } from "../taskStudio/api";

type Props = {
  projectId: string;
  serviceLabel: string;
};

export function ProjectOverviewPage({ projectId, serviceLabel }: Props) {
  const t = useT();
  const [overview, setOverview] = useState<ProjectOverview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [taskError, setTaskError] = useState(false);
  const [tasks, setTasks] = useState<TaskSummary[] | null>(null);

  const [modelCount, setModelCount] = useState<number>();

  useEffect(() => {
    let cancelled = false;
    setOverview(null);
    setModelCount(undefined);
    setTasks(null);
    setTaskError(false);
    setError(null);
    void getProjectOverview(projectId)
      .then((data) => {
        if (!cancelled) {
          setOverview(data);
        }
      })
      .catch((err: ApiError) => {
        if (!cancelled) {
          setError(err.message || "Project not found");
        }
      });
    void listProjectTasks(projectId)
      .then((items) => {
        if (!cancelled) {
          setTasks(items);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setTaskError(true);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [projectId]);

  if (error) {
    return (
      <main className="ws-shell">
        <header className="ws-header">
          <div>
            <h1>{serviceLabel}</h1>
            <p>{t("Project overview")}</p>
          </div>
          <a href="/"><ActionLabel name="Back to projects" /></a>
        </header>
        <Feedback kind="error" request>
          {error}
        </Feedback>
        <p className="ws-muted">{t("Check the project link or return to the project list.")}</p>
      </main>
    );
  }

  if (!overview) {
    return (
      <main className="ws-shell">
        <header className="ws-header">
          <div>
            <h1>{serviceLabel}</h1>
            <p>{t("Project overview")}</p>
          </div>
          <a href="/"><ActionLabel name="Back to projects" /></a>
        </header>
        <Feedback kind="loading">{t("Loading overview…")}</Feedback>
      </main>
    );
  }

  const { project, counts, running_experiments: running } = overview;
  const models = modelCount ?? counts.models;

  return (
    <main className="ws-shell ws-overview">
      <header className="ws-header">
        <div>
          <h1>{project.name}</h1>
          <p>
            <code>{project.id}</code>
          </p>
        </div>
        <a href="/"><ActionLabel name="Back to projects" /></a>
      </header>

      <section className="ws-panel ws-summary" aria-label={t("Summary")}>
        {project.description && <p className="ws-muted">{project.description}</p>}
        <ul className="ws-counts orbit-stack">
          <MetricRow icon="models" label={t("Models")} value={models} tone="mint" />
          <MetricRow icon="tasks" label={t("Tasks")} value={counts.tasks} tone="blue" />
          <MetricRow icon="experiments" label={t("Experiments")} value={counts.experiments} tone="violet" />
          <MetricRow icon="training" label={t("Active runs")} value={running} tone={running ? "lime" : "neutral"} />
        </ul>
        {running > 0 && <p className="ws-muted">{t("Training continues when you switch projects.")}</p>}
      </section>

      <ModelLibraryPanel projectId={projectId} onCount={setModelCount} />

      <section className="ws-panel" aria-label={t("Policy library")}>
        <h2>{t("Policy library")}</h2>
        <p className="ws-muted">{t("Name checkpoints, open evaluations, and download existing artifacts.")}</p>
        <a className="orbit-button" href={policyLibraryHref(projectId)}>
          <ActionLabel name="Open policy library" />
        </a>
      </section>

      <section className="ws-panel" aria-label={t("Activity & approvals")}>
        <h2>{t("Activity & approvals")}</h2>
        <p className="ws-muted">
          {t("Inspect GUI, CLI, and MCP operations from the shared AuditLog and approve or reject high-cost runs.")}
        </p>
        <a className="orbit-button" href={activityCenterHref(projectId)}>
          <ActionLabel name="Open activity center" />
        </a>
      </section>

      <section className="ws-panel ws-tasks" aria-label={t("Tasks")}>
        <h2>{t("Tasks")}</h2>
        <a className="orbit-button" href={taskCreateHref(projectId)}><ActionLabel name="Create from template" /></a>
        {taskError && <Feedback kind="error">{t("Could not load tasks. Reload to retry.")}</Feedback>}
        {!taskError && tasks === null ? <Feedback kind="loading">{t("Loading tasks…")}</Feedback> : null}
        {tasks && tasks.length === 0 ? (
          <Feedback kind="empty">{t("No tasks yet. Start with a template.")}</Feedback>
        ) : null}
        {tasks && tasks.length > 0 ? (
          <ul className="orbit-stack">
            {tasks.map((task) => (
              <li className="ws-task" key={task.task_id}>
                <a href={taskStudioHref(projectId, task.task_id, task.latest_revision_id)}>
                  {task.name} · r{task.latest_revision_number}
                </a>
                <a href={sceneStudioHref(projectId, task.task_id, task.latest_revision_id)}><ActionLabel name="Scene" /></a>
                <a href={bindingStudioHref(projectId, task.task_id, task.latest_revision_id)}><ActionLabel name="Role Binding" /></a>
                <a href={taskDebuggerHref(projectId, task.task_id, task.latest_revision_id)}><ActionLabel name="Debugger" /></a>
                <a href={trainingStudioHref(projectId, task.task_id, task.latest_revision_id)}><ActionLabel name="Training" /></a>
                <a href={evaluationLabHref(projectId, task.task_id, task.latest_revision_id)}><ActionLabel name="Evaluation" /></a>
              </li>
            ))}
          </ul>
        ) : null}
      </section>

    </main>
  );
}
