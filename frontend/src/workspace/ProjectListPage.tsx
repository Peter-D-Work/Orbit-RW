import { Badge } from "../ui/Orbit";
import { OrbitDiagram } from "./Workspace";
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
    <main className="ws-shell ws-home">
      <header className="ws-header">
        <div>
          <h1>Workspace</h1>
          <p>{serviceLabel}</p>
        </div>
      </header>

      {error ? <p className="ws-error" role="alert">{error}</p> : null}

      <section className="ws-panel">
        <OrbitDiagram />
        <h2>Create project</h2>
        <form className="ws-form" onSubmit={onCreate}>
          <input
            aria-label="Project name"
            value={name}
            onChange={(event) => setName(event.target.value)}
            placeholder="Project name"
            id="project-name"
            disabled={busy}
          />
          <button type="submit" disabled={busy || !name.trim()}>
            Create
          </button>
        </form>
      </section>

      <section className="ws-panel">
        <h2>Projects <Badge tone="lime">{projects?.length ?? "–"}</Badge></h2>
        {projects === null ? <p className="ws-muted">Loading projects…</p> : null}
        {empty ? (
          <p className="ws-empty">
            No projects yet. <a href="#project-name">Create your first project</a> to import a model.
          </p>
        ) : null}
        {projects && projects.length > 0 ? (
          <ul className="ws-list">
            {projects.map((project, index) => (
              <li key={project.id} className="ws-list-item">
                <span className="ws-index">{String(index + 1).padStart(2, "0")}</span>
                <div>
                  <a href={`/projects/${project.id}`}>{project.name}</a>
                  <p className="ws-muted">{project.description || new Date(project.updated_at).toLocaleString()}</p>
                </div>
                <div className="ws-actions">
                  <a href={`/projects/${project.id}`}>Open ↗</a>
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
