import { useEffect, useState } from "react";
import { getProjectOverview, type ApiError, type ProjectOverview } from "./api";
import { ModelLibraryPanel } from "./ModelLibraryPanel";

type Props = {
  projectId: string;
  serviceLabel: string;
};

export function ProjectOverviewPage({ projectId, serviceLabel }: Props) {
  const [overview, setOverview] = useState<ProjectOverview | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setOverview(null);
    setError(null);
    void getProjectOverview(projectId)
      .then((data) => {
        if (!cancelled) {
          setOverview(data);
        }
      })
      .catch((err: ApiError) => {
        if (!cancelled) {
          setError(err.message || `Project not found: ${projectId}`);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [projectId]);

  if (error) {
    return (
      <main className="ws-shell">
        <header className="ws-header">
          <div>
            <h1>{serviceLabel}</h1>
            <p>Project overview</p>
          </div>
          <a href="/">Back to projects</a>
        </header>
        <p className="ws-error" role="alert">
          {error}
        </p>
        <p className="ws-muted">Unknown or archived project ID. This is not Model Studio.</p>
      </main>
    );
  }

  if (!overview) {
    return (
      <main className="ws-shell">
        <header className="ws-header">
          <div>
            <h1>{serviceLabel}</h1>
            <p>Project overview</p>
          </div>
          <a href="/">Back to projects</a>
        </header>
        <p className="ws-muted">Loading overview…</p>
      </main>
    );
  }

  const { project, counts, running_experiments: running } = overview;

  return (
    <main className="ws-shell">
      <header className="ws-header">
        <div>
          <h1>{project.name}</h1>
          <p>
            {serviceLabel} · Overview · <code>{project.id}</code>
          </p>
        </div>
        <a href="/">Back to projects</a>
      </header>

      <section className="ws-panel">
        <h2>Summary</h2>
        <p className="ws-muted">{project.description || "No description"}</p>
        <ul className="ws-counts">
          <li>
            <strong>{counts.models}</strong> models
          </li>
          <li>
            <strong>{counts.tasks}</strong> tasks
          </li>
          <li>
            <strong>{counts.experiments}</strong> experiments
          </li>
        </ul>
        {counts.models === 0 && counts.tasks === 0 && counts.experiments === 0 ? (
          <p className="ws-empty">
            This project has no models, tasks, or experiments yet. Import a model below instead of typing
            internal IDs.
          </p>
        ) : null}
      </section>

      <ModelLibraryPanel projectId={projectId} />

      <section className="ws-panel">
        <h2>Training</h2>
        {running > 0 ? (
          <p>{running} experiment run(s) currently active. Switching projects does not stop them.</p>
        ) : (
          <p className="ws-muted">No running training in this project.</p>
        )}
      </section>
    </main>
  );
}
