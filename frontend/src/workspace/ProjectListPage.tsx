import { useEffect, useState, type FormEvent } from "react";
import { archiveProject, createProject, listProjects, renameProject, type ApiError, type Project } from "./api";

type Props = {
  serviceLabel: string;
};

export function ProjectListPage({ serviceLabel }: Props) {
  const [projects, setProjects] = useState<Project[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);

  async function refresh() {
    setError(null);
    try {
      setProjects(await listProjects());
    } catch (err) {
      const apiError = err as ApiError;
      setError(apiError.message || "Failed to load projects");
      setProjects([]);
    }
  }

  useEffect(() => {
    void refresh();
  }, []);

  async function onCreate(event: FormEvent) {
    event.preventDefault();
    const trimmed = name.trim();
    if (!trimmed || busy) {
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await createProject(trimmed);
      setName("");
      await refresh();
    } catch (err) {
      const apiError = err as ApiError;
      setError(apiError.message || "Failed to create project");
    } finally {
      setBusy(false);
    }
  }

  async function onRename(project: Project) {
    const next = window.prompt("Rename project", project.name);
    if (next == null) {
      return;
    }
    const trimmed = next.trim();
    if (!trimmed || trimmed === project.name) {
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await renameProject(project.id, trimmed);
      await refresh();
    } catch (err) {
      const apiError = err as ApiError;
      setError(apiError.message || "Failed to rename project");
    } finally {
      setBusy(false);
    }
  }

  async function onArchive(project: Project) {
    if (!window.confirm(`Archive project "${project.name}"?`)) {
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await archiveProject(project.id);
      await refresh();
    } catch (err) {
      const apiError = err as ApiError;
      setError(apiError.message || "Failed to archive project");
    } finally {
      setBusy(false);
    }
  }

  const empty = projects !== null && projects.length === 0 && error == null;

  return (
    <main className="ws-shell">
      <header className="ws-header">
        <div>
          <h1>{serviceLabel}</h1>
          <p>Projects in this workspace</p>
        </div>
      </header>

      {error ? <p className="ws-error" role="alert">{error}</p> : null}

      <section className="ws-panel">
        <h2>Create project</h2>
        <form className="ws-form" onSubmit={onCreate}>
          <input
            aria-label="Project name"
            value={name}
            onChange={(event) => setName(event.target.value)}
            placeholder="Project name"
            disabled={busy}
          />
          <button type="submit" disabled={busy || !name.trim()}>
            Create
          </button>
        </form>
      </section>

      <section className="ws-panel">
        <h2>Project list</h2>
        {projects === null ? <p className="ws-muted">Loading projects…</p> : null}
        {empty ? (
          <p className="ws-empty">
            No projects yet. Create one above to open an Overview. The workspace entry is this project
            list, not a hand-typed model revision URL.
          </p>
        ) : null}
        {projects && projects.length > 0 ? (
          <ul className="ws-list">
            {projects.map((project) => (
              <li key={project.id} className="ws-list-item">
                <div>
                  <a href={`/projects/${project.id}`}>{project.name}</a>
                  <p className="ws-muted">{project.description || "No description"}</p>
                </div>
                <div className="ws-actions">
                  <a href={`/projects/${project.id}`}>Open</a>
                  <button type="button" disabled={busy} onClick={() => void onRename(project)}>
                    Rename
                  </button>
                  <button type="button" disabled={busy} onClick={() => void onArchive(project)}>
                    Archive
                  </button>
                </div>
              </li>
            ))}
          </ul>
        ) : null}
      </section>
    </main>
  );
}
