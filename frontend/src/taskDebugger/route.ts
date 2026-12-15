const DEBUG_ROUTE =
  /^\/projects\/([^/]+)\/tasks\/([^/]+)\/revisions\/([^/]+)\/debug\/?$/;

export type TaskDebuggerRoute = {
  projectId: string;
  taskId: string;
  revisionId: string;
};

export function parseTaskDebuggerRoute(pathname: string): TaskDebuggerRoute | null {
  const match = DEBUG_ROUTE.exec(pathname);
  if (!match) {
    return null;
  }
  return {
    projectId: decodeURIComponent(match[1] ?? ""),
    taskId: decodeURIComponent(match[2] ?? ""),
    revisionId: decodeURIComponent(match[3] ?? ""),
  };
}
