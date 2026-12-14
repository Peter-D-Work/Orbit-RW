type Props = {
  projectId: string;
  serviceLabel: string;
};

export function ProjectNotFoundPage({ projectId, serviceLabel }: Props) {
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
        Unknown project ID: {projectId}
      </p>
      <p className="ws-muted">This is not Model Studio. Open a project from the workspace list.</p>
    </main>
  );
}
