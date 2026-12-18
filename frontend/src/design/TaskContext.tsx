import { trainingQuery, type TrainingContext } from "./useTrainingContext";
import { trainingStudioHref } from "../trainingStudio/api";
import { StudioHeader } from "./AppFrame";
import { ActionLabel } from "./Controls";
import { TaskNav, type TaskTool } from "./TaskNav";
import { useEffect, useState, type ReactNode } from "react";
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

export function TaskContext({ current: tool, projectId, taskId, revisionId, name, revisionNumber, training, detail, children }: Props) {
  const t = useT();
  const [failed, setFailed] = useState(false);
  const [info, setInfo] = useState<{ id: string; name: string; number: number }>();
  useEffect(() => {
    if (name !== undefined) return;
    setFailed(false);
    let cancelled = false;
    void fetchTaskRevision(taskId, revisionId).then(revision => {
      if (!cancelled) setInfo({ id: revisionId, name: revision.name, number: revision.revision_number });
    }).catch(() => { if (!cancelled) setFailed(true); });
    return () => { cancelled = true; };
  }, [taskId, revisionId, name]);

  const current = info?.id === revisionId ? info : undefined;
  const title = name || current?.name || (failed ? revisionId : undefined);
  const number = name ? revisionNumber : current?.number;
  const inTraining = tool === "Training" || tool === "Evaluation";
  const experiment = training && (
    <>
      <Badge tone="violet">{t(inTraining ? "Experiment" : "Linked experiment")}</Badge>
      {inTraining
        ? <h2 title={training.name}>{training.name || <span className="name-placeholder" aria-hidden="true" />}</h2>
        : <strong title={training.name}>{training.name || "…"}</strong>}
      {training.runId && <code title={training.runId}>…{training.runId.slice(-10)}</code>}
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
