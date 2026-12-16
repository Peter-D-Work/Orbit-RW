const TRAINING_ROUTE =
  /^\/projects\/([^/]+)\/tasks\/([^/]+)\/revisions\/([^/]+)\/training\/?$/;

export type TrainingStudioRoute = {
  projectId: string;
  taskId: string;
  revisionId: string;
};

export function parseTrainingStudioRoute(pathname: string): TrainingStudioRoute | null {
  const match = TRAINING_ROUTE.exec(pathname);
  if (!match) return null;
  return {
    projectId: decodeURIComponent(match[1] ?? ""),
    taskId: decodeURIComponent(match[2] ?? ""),
    revisionId: decodeURIComponent(match[3] ?? ""),
  };
}
