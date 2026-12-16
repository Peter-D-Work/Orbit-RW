import { ActionLabel } from "./Controls";
import { taskStudioHref } from "../taskStudio/api";
import { sceneStudioHref } from "../sceneStudio/api";
import { bindingStudioHref } from "../bindingStudio/api";
import { taskDebuggerHref } from "../taskDebugger/api";
import { trainingStudioHref } from "../trainingStudio/api";
import { evaluationLabHref } from "../evaluationLab/api";
import { useT } from "../i18n";

const destinations = [
  ["Task", taskStudioHref],
  ["Scene", sceneStudioHref],
  ["Role Binding", bindingStudioHref],
  ["Debugger", taskDebuggerHref],
  ["Training", trainingStudioHref],
  ["Evaluation", evaluationLabHref],
] as const;

export function TaskNav({ projectId, taskId, revisionId, current }: {
  projectId: string;
  taskId: string;
  revisionId: string;
  current: typeof destinations[number][0];
}) {
  const t = useT();
  return (
    <nav className="orbit-nav task-nav" aria-label={t("Task revision")}>
      {destinations.map(([name, href]) => (
        name === current
          ? <span key={name} aria-current="page"><ActionLabel name={name} /></span>
          : <a key={name} href={href(projectId, taskId, revisionId)}><ActionLabel name={name} /></a>
      ))}
    </nav>
  );
}
