import { ModelStudioPage } from "./modelStudio/ModelStudioPage";
import { parseModelStudioRoute } from "./modelStudio/route";
import "./modelStudio/modelStudio.css";

export function getServiceLabel(): string {
  return "ORBIT Robot Training Workbench";
}

export default function App() {
  const route = parseModelStudioRoute(window.location.pathname);

  if (route) {
    return <ModelStudioPage modelId={route.modelId} revisionId={route.revisionId} />;
  }

  return (
    <main className="home-shell">
      <h1>{getServiceLabel()}</h1>
      <p>Open Model Studio with a revision URL:</p>
      <p>
        <code>{"/models/{modelId}/revisions/{revisionId}"}</code>
      </p>
    </main>
  );
}
