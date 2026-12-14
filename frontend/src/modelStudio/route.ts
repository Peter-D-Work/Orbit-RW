export type ModelStudioRoute = {
  modelId: string;
  revisionId: string;
};

const ROUTE_RE = /^\/models\/([^/]+)\/revisions\/([^/]+)\/?$/;

export function parseModelStudioRoute(pathname: string): ModelStudioRoute | null {
  const match = ROUTE_RE.exec(pathname);
  if (!match) return null;
  return { modelId: decodeURIComponent(match[1]), revisionId: decodeURIComponent(match[2]) };
}
