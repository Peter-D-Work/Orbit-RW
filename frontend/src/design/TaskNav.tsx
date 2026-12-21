import { trainingQuery, type TrainingContext } from "./useTrainingContext";
import { ActionLabel } from "./Controls";
import { taskStudioHref } from "../taskStudio/api";
import { sceneStudioHref } from "../sceneStudio/api";
import { bindingStudioHref } from "../bindingStudio/api";
import { taskDebuggerHref } from "../taskDebugger/api";
import { trainingStudioHref } from "../trainingStudio/api";
import { evaluationLabHref } from "../evaluationLab/api";
import { useT } from "../i18n";

const destinations = [
  ["Setup", taskStudioHref],
  ["Scene", sceneStudioHref],
  ["Role Binding", bindingStudioHref],
  ["Debugger", taskDebuggerHref],
  ["Training", trainingStudioHref],
  ["Evaluation", evaluationLabHref],
] as const;

export type TaskTool = typeof destinations[number][0];

export function taskToolPath(tool: TaskTool, projectId: string, taskId: string, revisionId: string) {
  const [, href] = destinations.find(([name]) => name === tool)!;
  return href(projectId, taskId, revisionId);
}

export function TaskNav({ projectId, taskId, revisionId, training, current }: {
  projectId: string;
  taskId: string;
  revisionId: string;
  training?: TrainingContext;
  current?: TaskTool;
}) {
  const t = useT();
  const search = trainingQuery(training);
  return (
    <nav className={current ? "orbit-nav task-nav" : "task-steps"} aria-label={t("Task tools")}>
      {destinations.map(([name, href], index) => (
        name === current
          ? <span key={name} aria-current="page"><i aria-hidden="true" data-step={index + 1} /><ActionLabel name={name} /></span>
          : <a key={name} href={href(projectId, taskId, revisionId) + search}><i aria-hidden="true" data-step={index + 1} /><ActionLabel name={name} /></a>
      ))}
    </nav>
  );
}
