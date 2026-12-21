import { trainingQuery, type TrainingContext } from "./useTrainingContext";
import { trainingStudioHref } from "../trainingStudio/api";
import { StudioHeader } from "./AppFrame";
import { ActionLabel } from "./Controls";
import { TaskNav, taskToolPath, type TaskTool } from "./TaskNav";
import { createContext, useContext, useEffect, useLayoutEffect, useState, type MouseEvent, type ReactNode } from "react";
import { useT } from "../i18n";
import { fetchTaskRevision } from "../sceneStudio/api";
import { Badge } from "./Orbit";

type Props = {
  current: TaskTool;
  projectId: string;
  taskId: string;
  revisionId: string;
  name?: string;
  revisionNumber?: number;
  training?: TrainingContext;
  detail?: string;
  children?: ReactNode;
};

const HeaderSlot = createContext<((props: Props) => void) | null>(null);

// Keep the navigation mounted while each tool supplies its own actions and revision.
export function TaskShell({ toolClass, children, onNavigate }: {
  toolClass: string;
  children: ReactNode;
  onNavigate: (path: string) => void;
}) {
  const [header, setHeader] = useState<Props>();
  // Saving a revision can replace the URL in place. A subsequent section hash
  // change must not reload the editor and discard a new draft.
  const path = header && taskToolPath(header.current, header.projectId, header.taskId, header.revisionId);
  useEffect(() => {
    function sync() {
      if (location.pathname !== path) onNavigate(location.pathname);
    }
    window.addEventListener("popstate", sync);
    return () => window.removeEventListener("popstate", sync);
  }, [path, onNavigate]);

  function navigate(event: MouseEvent<HTMLDivElement>) {
    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey ||
        event.shiftKey || event.altKey || !(event.target instanceof Element)) return;
    const link = event.target.closest<HTMLAnchorElement>(".task-nav a, a.task-experiment");
    if (!link || link.target || link.origin !== location.origin) return;
    event.preventDefault();
    history.pushState(null, "", link.href);
    onNavigate(link.pathname);
    window.scrollTo(0, 0);
  }
  return (
    <div className={"ws " + toolClass} data-testid={toolClass} onClick={navigate}>
      {header && <TaskHeader {...header} />}
      <HeaderSlot.Provider value={setHeader}>{children}</HeaderSlot.Provider>
    </div>
  );
}

export function TaskContext(props: Props) {
  const update = useContext(HeaderSlot);
  useLayoutEffect(() => { update?.(props); }, [update, props]);
  return update ? null : <TaskHeader {...props} />;
}

function TaskHeader({ current: tool, projectId, taskId, revisionId, name, revisionNumber, training, detail, children }: Props) {
  const t = useT();
  const [failed, setFailed] = useState(false);
  const [info, setInfo] = useState<{ id: string; name: string; number: number }>();
  useEffect(() => {
    if (name && revisionNumber != null) {
      setInfo({ id: revisionId, name, number: revisionNumber });
      return;
    }
    if (name !== undefined || info?.id === revisionId) return;
    setFailed(false);
    let cancelled = false;
    void fetchTaskRevision(taskId, revisionId).then(revision => {
      if (!cancelled) setInfo({ id: revisionId, name: revision.name, number: revision.revision_number });
    }).catch(() => { if (!cancelled) setFailed(true); });
    return () => { cancelled = true; };
  }, [taskId, revisionId, name, revisionNumber, info?.id]);

  const current = info?.id === revisionId ? info : undefined;
  const title = name || current?.name || (failed ? revisionId : undefined);
  const number = name ? revisionNumber : current?.number;
  const inTraining = tool === "Training" || tool === "Evaluation";
  const experiment = training && (
    <>
      <span className="experiment-symbol" role="img" aria-label={t(inTraining ? "Experiment" : "Linked experiment")}
        title={t(inTraining ? "Experiment" : "Linked experiment")}>
        <svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" strokeLinecap="round" aria-hidden="true">
          <path d="M8 3h8m-6 0v7L3 21h18l-7-11V3M7 15h10M12 7h2"/>
        </svg>
      </span>
      {inTraining
        ? <h2 title={training.name}>{training.name || <span className="name-placeholder" aria-hidden="true" />}</h2>
        : <strong title={training.name}>{training.name || "…"}</strong>}
      {training.runId && <code title={training.runId}>#{training.runId.slice(-6)}</code>}
    </>
  );
  return (
    <>
      <StudioHeader projectId={projectId} task>
        <div className="task-identity" title={revisionId}>
          <span aria-hidden="true">/</span>
          <span className="task-kind">{t("Task")}</span>
          <h1 title={title}>{title || <span className="name-placeholder" aria-hidden="true" />}</h1>
          {number != null && <Badge tone="neutral">r{number}</Badge>}
          {detail && <span className="task-detail">{detail}</span>}
        </div>
      </StudioHeader>
      <div className="task-context">
        <TaskNav projectId={projectId} taskId={taskId} revisionId={revisionId} training={training} current={tool} />
        {training && (inTraining
          ? <div className="task-experiment">{experiment}</div>
          : <a className="task-experiment" href={trainingStudioHref(projectId, taskId, revisionId) + trainingQuery(training)}>
              {experiment}<span aria-hidden="true">↗</span>
            </a>)}
        {children}
        {inTraining && <a href={`/projects/${projectId}#training`} className="orbit-button back-runs">
          <ActionLabel name="Run list" /><span aria-hidden="true">↗</span>
        </a>}
      </div>
    </>
  );
}
