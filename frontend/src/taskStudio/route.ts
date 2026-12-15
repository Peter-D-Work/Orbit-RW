const TASK_ROUTE =
  /^\/projects\/([^/]+)\/tasks\/([^/]+)\/revisions\/([^/]+)\/task\/?$/;
const CREATE_ROUTE = /^\/projects\/([^/]+)\/tasks\/new\/?$/;

export type TaskStudioRoute =
  | { kind: "editor"; projectId: string; taskId: string; revisionId: string }
  | { kind: "create"; projectId: string };

export function parseTaskStudioRoute(pathname: string): TaskStudioRoute | null {
  const editor = TASK_ROUTE.exec(pathname);
  if (editor) {
    return {
      kind: "editor",
      projectId: decodeURIComponent(editor[1] ?? ""),
      taskId: decodeURIComponent(editor[2] ?? ""),
      revisionId: decodeURIComponent(editor[3] ?? ""),
    };
  }
  const create = CREATE_ROUTE.exec(pathname);
  if (create) {
    return {
      kind: "create",
      projectId: decodeURIComponent(create[1] ?? ""),
    };
  }
  return null;
}
