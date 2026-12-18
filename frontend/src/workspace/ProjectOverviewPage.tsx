import { useT } from "../i18n";
import { useEffect, useState } from "react";
import { getProjectOverview, projectNameHint, type ApiError, type ProjectOverview } from "./api";
import { ProjectSections, projectSection } from "./ProjectSections";
import { ProjectExperiments, useActiveRuns } from "./ProjectExperiments";
import { listPolicies } from "../policyLibrary/api";
import { listExperiments } from "../trainingStudio/api";
import type { ExperimentSpec } from "../trainingStudio/types";
import { ActionLabel, Feedback, TaskNav } from "../design";
import { ModelLibraryPanel } from "./ModelLibraryPanel";
import { listProjectTasks } from "../sceneStudio/api";
import type { TaskSummary } from "../sceneStudio/types";
import { taskCreateHref, taskStudioHref } from "../taskStudio/api";

type Props = {
  projectId: string;
  serviceLabel: string;
};

export function ProjectOverviewPage({ projectId, serviceLabel }: Props) {
  const t = useT();
  const [hint] = useState(() => projectNameHint(projectId));
  const [overview, setOverview] = useState<ProjectOverview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [taskError, setTaskError] = useState(false);
  const [tasks, setTasks] = useState<TaskSummary[] | null>(null);

  const [section, setSection] = useState<ReturnType<typeof projectSection>>(projectSection);
  const [experiments, setExperiments] = useState<ExperimentSpec[]>();
  const [experimentError, setExperimentError] = useState(false);
  const [policies, setPolicies] = useState<number>();
  const active = section === "training";
  const { entries, failed } = useActiveRuns(experiments, active);
  useEffect(() => {
    const sync = () => {
      setSection(projectSection());
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", sync);
    return () => window.removeEventListener("hashchange", sync);
  }, []);

  const [modelCount, setModelCount] = useState<number>();

  useEffect(() => {
    let cancelled = false;
    setOverview(null);
    setModelCount(undefined);
    setTasks(null);
    setTaskError(false);
    setError(null);
    void listPolicies(projectId).then(rows => {
      if (!cancelled) setPolicies(rows.length);
    }).catch(() => { /* Leave the count unknown. The library can still be opened. */ });
    void listExperiments(projectId).then(rows => {
      if (!cancelled) setExperiments(rows);
    }).catch(() => { if (!cancelled) setExperimentError(true); });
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

  const home = section === "overview";
  const project = overview?.project;
  const heading = home && (
    <header className="ws-header project-title">
      <div>
        <h1 title={project?.id}>{project?.name || hint || <span className="name-placeholder" aria-hidden="true" />}</h1>
        {project?.description && <p>{project.description}</p>}
      </div>
    </header>
  );
  if (!overview) {
    return (
      <main className="ws-shell project-hub" aria-busy="true">
        {heading}
        <ProjectSections projectId={projectId} current={section} />
      </main>
    );
  }

  const { counts } = overview;
  const onboarding = home && counts.tasks === 0;
  const showTasks = section === "tasks" || home;
  const compact = home && !onboarding;
  const models = section === "models" || onboarding;

  return (
    <main className="ws-shell project-hub">
      {heading}

      <ProjectSections projectId={projectId} overview={overview} current={section}
        policies={policies} models={modelCount} active={failed ? undefined : entries?.length} />

      <div className="hub-content" data-view={section} data-split={compact || onboarding}>
        {showTasks && <section className="ws-tasks" aria-label={t("Tasks")}>
          <div className="hub-heading">
            <h2>{t("Tasks")}</h2>
            <a className="orbit-button" href={taskCreateHref(projectId)}><ActionLabel name="Create from template" /></a>
          </div>
          {!compact && !!tasks?.length && <p className="hub-scope">
            {t("Each task opens its latest revision. Setup, scene and binding changes create new revisions.")}
          </p>}
          {taskError && <Feedback kind="error">{t("Could not load tasks. Reload to retry.")}</Feedback>}
          {!taskError && !tasks && <Feedback kind="loading">{t("Loading tasks…")}</Feedback>}
          {tasks?.length === 0 && <Feedback kind="empty">{t("No tasks yet. Start with a template.")}</Feedback>}
          {tasks && compact && <ul className="hub-entries">
            {tasks.slice(0, 6).map(task => <li key={task.task_id}>
              <a className="hub-row" href={taskStudioHref(projectId, task.task_id, task.latest_revision_id)}>
                <strong>{task.name}</strong>
                <small>r{task.latest_revision_number}</small>
                <span aria-hidden="true">↗</span>
              </a>
            </li>)}
          </ul>}
          {compact && <a className="hub-all" href="#tasks">{t("View all tasks and scenes")} ↗</a>}
          {tasks && !compact && tasks.length > 0 && (
            <ul className="task-cards">
              {tasks.map((task) => (
                <li className="ws-task" key={task.task_id}>
                  <a href={taskStudioHref(projectId, task.task_id, task.latest_revision_id)}>
                    {task.name} · r{task.latest_revision_number}
                  </a>
                  <TaskNav projectId={projectId} taskId={task.task_id} revisionId={task.latest_revision_id} />
                </li>
              ))}
            </ul>
          )}
        </section>}

        {/* Keep the file picker and import draft alive across section changes. */}
        <div hidden={!models}>
          <ModelLibraryPanel projectId={projectId} onCount={setModelCount} />
        </div>
        {(compact || section === "experiments" || active) &&
          <ProjectExperiments projectId={projectId} tasks={tasks} experiments={experiments}
            error={experimentError || taskError} runs={entries} partial={failed} active={active} compact={compact} />}
      </div>
    </main>
  );
}
