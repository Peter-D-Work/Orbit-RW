const BINDING_ROUTE =
  /^\/projects\/([^/]+)\/tasks\/([^/]+)\/revisions\/([^/]+)\/binding\/?$/;

export type BindingStudioRoute = {
  projectId: string;
  taskId: string;
  revisionId: string;
};

export function parseBindingStudioRoute(pathname: string): BindingStudioRoute | null {
  const match = BINDING_ROUTE.exec(pathname);
  if (!match) {
    return null;
  }
  return {
    projectId: decodeURIComponent(match[1] ?? ""),
    taskId: decodeURIComponent(match[2] ?? ""),
    revisionId: decodeURIComponent(match[3] ?? ""),
  };
}
