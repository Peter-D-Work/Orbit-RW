const SCENE_ROUTE =
  /^\/projects\/([^/]+)\/tasks\/([^/]+)\/revisions\/([^/]+)\/scene\/?$/;

export type SceneStudioRoute = {
  projectId: string;
  taskId: string;
  revisionId: string;
};

export function parseSceneStudioRoute(pathname: string): SceneStudioRoute | null {
  const match = SCENE_ROUTE.exec(pathname);
  if (!match) {
    return null;
  }
  return {
    projectId: decodeURIComponent(match[1] ?? ""),
    taskId: decodeURIComponent(match[2] ?? ""),
    revisionId: decodeURIComponent(match[3] ?? ""),
  };
}
