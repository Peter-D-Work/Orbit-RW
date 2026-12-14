import { ModelStudioPage } from "./modelStudio/ModelStudioPage";
import { parseModelStudioRoute } from "./modelStudio/route";
import "./modelStudio/modelStudio.css";
import { ProjectListPage } from "./workspace/ProjectListPage";
import { ProjectNotFoundPage } from "./workspace/ProjectNotFoundPage";
import { ProjectOverviewPage } from "./workspace/ProjectOverviewPage";
import { parseWorkspaceRoute } from "./workspace/route";
import "./workspace/workspace.css";

export function getServiceLabel(): string {
  return "ORBIT Robot Training Workbench";
}

export default function App() {
  const pathname = window.location.pathname;
  const modelStudioRoute = parseModelStudioRoute(pathname);
  if (modelStudioRoute) {
    return <ModelStudioPage modelId={modelStudioRoute.modelId} revisionId={modelStudioRoute.revisionId} />;
  }

  const workspaceRoute = parseWorkspaceRoute(pathname);
  if (workspaceRoute?.kind === "list") {
    return <ProjectListPage serviceLabel={getServiceLabel()} />;
  }
  if (workspaceRoute?.kind === "overview") {
    return <ProjectOverviewPage projectId={workspaceRoute.projectId} serviceLabel={getServiceLabel()} />;
  }
  if (workspaceRoute?.kind === "unknown-project") {
    return <ProjectNotFoundPage projectId={workspaceRoute.projectId} serviceLabel={getServiceLabel()} />;
  }

  return (
    <main className="ws-shell">
      <h1>{getServiceLabel()}</h1>
      <p className="ws-error" role="alert">
        Unknown page: {pathname}
      </p>
      <p>
        <a href="/">Back to projects</a>
      </p>
    </main>
  );
}
