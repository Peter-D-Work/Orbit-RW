export type PolicyLibraryRoute = {
  projectId: string;
};

const POLICY_LIBRARY = /^\/projects\/([^/]+)\/policies\/?$/;

export function parsePolicyLibraryRoute(pathname: string): PolicyLibraryRoute | null {
  const match = POLICY_LIBRARY.exec(pathname);
  if (!match) {
    return null;
  }
  const projectId = decodeURIComponent(match[1] ?? "");
  if (!/^prj_[0-9A-HJKMNP-TV-Z]{26}$/.test(projectId)) {
    return null;
  }
  return { projectId };
}
