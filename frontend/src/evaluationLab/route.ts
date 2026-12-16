const EVAL_ROUTE =
  /^\/projects\/([^/]+)\/tasks\/([^/]+)\/revisions\/([^/]+)\/evaluation\/?$/;

export type EvaluationLabRoute = {
  projectId: string;
  taskId: string;
  revisionId: string;
};

export function parseEvaluationLabRoute(pathname: string): EvaluationLabRoute | null {
  const match = EVAL_ROUTE.exec(pathname);
  if (!match) return null;
  return {
    projectId: decodeURIComponent(match[1] ?? ""),
    taskId: decodeURIComponent(match[2] ?? ""),
    revisionId: decodeURIComponent(match[3] ?? ""),
  };
}
