import { useEffect, useState } from "react";
import { getProjectOverview, type ApiError, type ProjectOverview } from "./api";
import { MetricRow, Feedback } from "../design";
import { ModelLibraryPanel } from "./ModelLibraryPanel";

type Props = {
  projectId: string;
  serviceLabel: string;
};

export function ProjectOverviewPage({ projectId, serviceLabel }: Props) {
  const [overview, setOverview] = useState<ProjectOverview | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [modelCount, setModelCount] = useState<number>();

  useEffect(() => {
    let cancelled = false;
    setOverview(null);
    setModelCount(undefined);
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
        <Feedback kind="error">
          {error}
        </Feedback>
        <p className="ws-muted">Check the project link or return to the project list.</p>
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
        <Feedback kind="loading">Loading overview…</Feedback>
      </main>
    );
  }

  const { project, counts, running_experiments: running } = overview;
  const models = modelCount ?? counts.models;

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
        <ul className="ws-counts orbit-stack">
          <MetricRow icon="models" label="Models" value={models} tone="mint" />
          <MetricRow icon="tasks" label="Tasks" value={counts.tasks} tone="blue" />
          <MetricRow icon="experiments" label="Experiments" value={counts.experiments} tone="violet" />
        </ul>
        {models === 0 && counts.tasks === 0 && counts.experiments === 0 ? (
          <Feedback kind="empty">
            Import a model to get started.
          </Feedback>
        ) : null}
      </section>

      <ModelLibraryPanel projectId={projectId} onCount={setModelCount} />

      <section className="ws-panel">
        <h2>Training</h2>
        <ul className="orbit-stack">
          <MetricRow icon="training" label="Active runs" value={running} tone={running ? "lime" : "neutral"} />
        </ul>
        <p className="ws-muted">{running ? "Training continues when you switch projects." : "No running training in this project."}</p>
      </section>
    </main>
  );
}
