import { ModelStudioPage } from "./modelStudio/ModelStudioPage";
import { parseModelStudioRoute } from "./modelStudio/route";
import "./ui/orbit.css";
import "./modelStudio/modelStudio.css";
import { ProjectListPage } from "./workspace/ProjectListPage";
import { ProjectNotFoundPage } from "./workspace/ProjectNotFoundPage";
import { ProjectOverviewPage } from "./workspace/ProjectOverviewPage";
import { parseWorkspaceRoute } from "./workspace/route";
import { Workspace } from "./workspace/Workspace";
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
    return (
      <Workspace home={true}>
        <ProjectListPage serviceLabel={getServiceLabel()} />
      </Workspace>
    );
  }
  if (workspaceRoute?.kind === "overview") {
    return (
      <Workspace home={false}>
        <ProjectOverviewPage projectId={workspaceRoute.projectId} serviceLabel={getServiceLabel()} />
      </Workspace>
    );
  }
  if (workspaceRoute?.kind === "unknown-project") {
    return (
      <Workspace home={false}>
        <ProjectNotFoundPage projectId={workspaceRoute.projectId} serviceLabel={getServiceLabel()} />
      </Workspace>
    );
  }

  return (
    <Workspace home={false}>
      <main className="ws-shell">
        <header className="ws-header">
          <h1>Page not found</h1>
          <a href="/">Back to projects</a>
        </header>
        <p className="ws-error" role="alert">Unknown page: {pathname}</p>
      </main>
    </Workspace>
  );
}
