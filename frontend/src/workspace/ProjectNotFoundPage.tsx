import { Feedback } from "../design";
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
      <Feedback kind="error">
        Unknown project ID: {projectId}
      </Feedback>
      <p className="ws-muted">Check the project link or return to the project list.</p>
    </main>
  );
}
