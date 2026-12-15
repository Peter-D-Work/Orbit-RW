import { BindingStudioPage } from "./bindingStudio/BindingStudioPage";
import { parseBindingStudioRoute } from "./bindingStudio/route";
import "./bindingStudio/bindingStudio.css";
import { ModelStudioPage } from "./modelStudio/ModelStudioPage";
import { parseModelStudioRoute } from "./modelStudio/route";
import "./design/orbit.css";
import "./modelStudio/modelStudio.css";
import { SceneStudioPage } from "./sceneStudio/SceneStudioPage";
import { parseSceneStudioRoute } from "./sceneStudio/route";
import "./sceneStudio/sceneStudio.css";
import { TaskCreatePage } from "./taskStudio/TaskCreatePage";
import { TaskStudioPage } from "./taskStudio/TaskStudioPage";
import { parseTaskStudioRoute } from "./taskStudio/route";
import "./taskStudio/taskStudio.css";
import { TaskDebuggerPage } from "./taskDebugger/TaskDebuggerPage";
import { parseTaskDebuggerRoute } from "./taskDebugger/route";
import "./taskDebugger/taskDebugger.css";
import { EnvironmentPage } from "./workspace/EnvironmentPage";
import { ProjectListPage } from "./workspace/ProjectListPage";
import { ProjectNotFoundPage } from "./workspace/ProjectNotFoundPage";
import { ProjectOverviewPage } from "./workspace/ProjectOverviewPage";
import { parseWorkspaceRoute } from "./workspace/route";
import { AppFrame, Feedback } from "./design";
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

  const taskStudioRoute = parseTaskStudioRoute(pathname);
  if (taskStudioRoute?.kind === "editor") {
    return (
      <TaskStudioPage
        projectId={taskStudioRoute.projectId}
        taskId={taskStudioRoute.taskId}
        revisionId={taskStudioRoute.revisionId}
      />
    );
  }
  if (taskStudioRoute?.kind === "create") {
    return <TaskCreatePage projectId={taskStudioRoute.projectId} />;
  }

  const sceneStudioRoute = parseSceneStudioRoute(pathname);
  if (sceneStudioRoute) {
    return (
      <SceneStudioPage
        projectId={sceneStudioRoute.projectId}
        taskId={sceneStudioRoute.taskId}
        revisionId={sceneStudioRoute.revisionId}
      />
    );
  }

  const bindingStudioRoute = parseBindingStudioRoute(pathname);
  if (bindingStudioRoute) {
    return (
      <BindingStudioPage
        projectId={bindingStudioRoute.projectId}
        taskId={bindingStudioRoute.taskId}
        revisionId={bindingStudioRoute.revisionId}
      />
    );
  }

  const taskDebuggerRoute = parseTaskDebuggerRoute(pathname);
  if (taskDebuggerRoute) {
    return (
      <TaskDebuggerPage
        projectId={taskDebuggerRoute.projectId}
        taskId={taskDebuggerRoute.taskId}
        revisionId={taskDebuggerRoute.revisionId}
      />
    );
  }

  const workspaceRoute = parseWorkspaceRoute(pathname);
  if (workspaceRoute?.kind === "list") {
    return (
      <AppFrame home={true}>
        <ProjectListPage serviceLabel={getServiceLabel()} />
      </AppFrame>
    );
  }
  if (workspaceRoute?.kind === "environment") {
    return (
      <AppFrame home={false} environment={true}>
        <EnvironmentPage serviceLabel={getServiceLabel()} />
      </AppFrame>
    );
  }
  if (workspaceRoute?.kind === "overview") {
    return (
      <AppFrame home={false} projectId={workspaceRoute.projectId}>
        <ProjectOverviewPage projectId={workspaceRoute.projectId} serviceLabel={getServiceLabel()} />
      </AppFrame>
    );
  }
  if (workspaceRoute?.kind === "unknown-project") {
    return (
      <AppFrame home={false}>
        <ProjectNotFoundPage projectId={workspaceRoute.projectId} serviceLabel={getServiceLabel()} />
      </AppFrame>
    );
  }

  return (
    <AppFrame home={false}>
      <main className="ws-shell">
        <header className="ws-header">
          <h1>Page not found</h1>
          <a href="/">Back to projects</a>
        </header>
        <Feedback kind="error">Unknown page: {pathname}</Feedback>
      </main>
    </AppFrame>
  );
}
