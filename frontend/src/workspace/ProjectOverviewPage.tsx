import { useEffect, useState } from "react";
import { getProjectOverview, type ApiError, type ProjectOverview } from "./api";
import { MetricRow, Feedback } from "../design";
import { ModelLibraryPanel } from "./ModelLibraryPanel";
import { bindingStudioHref } from "../bindingStudio/api";
import { listProjectTasks, sceneStudioHref } from "../sceneStudio/api";
import { taskDebuggerHref } from "../taskDebugger/api";
import type { TaskSummary } from "../sceneStudio/types";
import { taskCreateHref, taskStudioHref } from "../taskStudio/api";

type Props = {
  projectId: string;
  serviceLabel: string;
};

export function ProjectOverviewPage({ projectId, serviceLabel }: Props) {
  const [overview, setOverview] = useState<ProjectOverview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tasks, setTasks] = useState<TaskSummary[] | null>(null);

  const [modelCount, setModelCount] = useState<number>();

  useEffect(() => {
    let cancelled = false;
    setOverview(null);
    setModelCount(undefined);
    setTasks(null);
    setError(null);
    void getProjectOverview(projectId)
      .then((data) => {
        if (!cancelled) {
          setOverview(data);
        }
      })
      .catch((err: ApiError) => {
        if (!cancelled) {
          setError(err.message || `Project not found: ${projectId}`);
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
          setTasks([]);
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
            <p>Project overview</p>
          </div>
          <a href="/">Back to projects</a>
        </header>
        <Feedback kind="error">
          {error}
        </Feedback>
        <p className="ws-muted">Check the project link or return to the project list.</p>
      </main>
    );
  }

  if (!overview) {
    return (
      <main className="ws-shell">
        <header className="ws-header">
          <div>
            <h1>{serviceLabel}</h1>
            <p>Project overview</p>
          </div>
          <a href="/">Back to projects</a>
        </header>
        <Feedback kind="loading">Loading overview…</Feedback>
      </main>
    );
  }

  const { project, counts, running_experiments: running } = overview;
  const models = modelCount ?? counts.models;

  return (
    <main className="ws-shell">
      <header className="ws-header">
        <div>
          <h1>{project.name}</h1>
          <p>
            {serviceLabel} · Overview · <code>{project.id}</code>
          </p>
        </div>
        <a href="/">Back to projects</a>
      </header>

      <section className="ws-panel">
        <h2>Summary</h2>
        <p className="ws-muted">{project.description || "No description"}</p>
        <ul className="ws-counts orbit-stack">
          <MetricRow icon="models" label="Models" value={models} tone="mint" />
          <MetricRow icon="tasks" label="Tasks" value={counts.tasks} tone="blue" />
          <MetricRow icon="experiments" label="Experiments" value={counts.experiments} tone="violet" />
        </ul>
        {models === 0 && counts.tasks === 0 && counts.experiments === 0 ? (
          <Feedback kind="empty">
            Import a model to get started.
          </Feedback>
        ) : null}
      </section>

      <ModelLibraryPanel projectId={projectId} onCount={setModelCount} />

      <section className="ws-panel" aria-label="Tasks">
        <h2>Tasks</h2>
        <p className="ws-muted">
          <a href={taskCreateHref(projectId)}>Create from template</a>
        </p>
        {tasks === null ? <Feedback kind="loading">Loading tasks…</Feedback> : null}
        {tasks && tasks.length === 0 ? (
          <Feedback kind="empty">No tasks yet. Create one from a template to open Task Studio.</Feedback>
        ) : null}
        {tasks && tasks.length > 0 ? (
          <ul className="orbit-stack">
            {tasks.map((task) => (
              <li key={task.task_id}>
                <a href={taskStudioHref(projectId, task.task_id, task.latest_revision_id)}>
                  {task.name} · task rev #{task.latest_revision_number}
                </a>
                {" · "}
                <a href={sceneStudioHref(projectId, task.task_id, task.latest_revision_id)}>scene</a>
                {" · "}
                <a href={bindingStudioHref(projectId, task.task_id, task.latest_revision_id)}>binding</a>
                {" · "}
                <a href={taskDebuggerHref(projectId, task.task_id, task.latest_revision_id)}>debug</a>
              </li>
            ))}
          </ul>
        ) : null}
      </section>

      <section className="ws-panel">
        <h2>Training</h2>
        <ul className="orbit-stack">
          <MetricRow icon="training" label="Active runs" value={running} tone={running ? "lime" : "neutral"} />
        </ul>
        <p className="ws-muted">{running ? "Training continues when you switch projects." : "No running training in this project."}</p>
      </section>
    </main>
  );
}
