export type WorkspaceRoute =
  | { kind: "list" }
  | { kind: "environment" }
  | { kind: "overview"; projectId: string }
  | { kind: "unknown-project"; projectId: string };

const PROJECT_OVERVIEW = /^\/projects\/([^/]+)\/?$/;

export function parseWorkspaceRoute(pathname: string): WorkspaceRoute | null {
  if (pathname === "/" || pathname === "") {
    return { kind: "list" };
  }
  if (pathname === "/environment" || pathname === "/environment/") {
    return { kind: "environment" };
  }
  const match = PROJECT_OVERVIEW.exec(pathname);
  if (!match) {
    return null;
  }
  const projectId = decodeURIComponent(match[1] ?? "");
  if (!/^prj_[0-9A-HJKMNP-TV-Z]{26}$/.test(projectId)) {
    return { kind: "unknown-project", projectId };
  }
  return { kind: "overview", projectId };
}
