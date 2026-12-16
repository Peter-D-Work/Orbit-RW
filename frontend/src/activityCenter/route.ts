export type ActivityCenterRoute =
  | { kind: "global" }
  | { kind: "project"; projectId: string };

const PROJECT_ACTIVITY = /^\/projects\/([^/]+)\/activity\/?$/;

export function parseActivityCenterRoute(pathname: string): ActivityCenterRoute | null {
  if (pathname === "/activity" || pathname === "/activity/") {
    return { kind: "global" };
  }
  const match = PROJECT_ACTIVITY.exec(pathname);
  if (!match) {
    return null;
  }
  const projectId = decodeURIComponent(match[1] ?? "");
  if (!/^prj_[0-9A-HJKMNP-TV-Z]{26}$/.test(projectId)) {
    return null;
  }
  return { kind: "project", projectId };
}

export function activityCenterHref(projectId?: string | null): string {
  return projectId ? `/projects/${projectId}/activity` : "/activity";
}
