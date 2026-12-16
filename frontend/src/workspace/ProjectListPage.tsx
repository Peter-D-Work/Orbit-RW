import { useT, useLanguage } from "../i18n";
import { ActionLabel, Badge, OrbitDiagram, Button, Feedback, Form } from "../design";

import { useEffect, useState, type FormEvent } from "react";
import { archiveProject, createProject, listProjects, renameProject, type ApiError, type Project } from "./api";

type Props = {
  serviceLabel: string;
};

export function ProjectListPage({ serviceLabel }: Props) {
  const t = useT();
  const { language } = useLanguage();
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
    const next = window.prompt(t("Rename project"), project.name);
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
    if (!window.confirm(t("Archive project \"{0}\"?", project.name))) {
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
          <h1>{t("Workspace")}</h1>
          <p>{serviceLabel}</p>
        </div>
      </header>

      {error ? <Feedback kind="error" request>{error}</Feedback> : null}

      <section className="ws-panel">
        <OrbitDiagram />
        <h2>{t("Create project")}</h2>
        <Form onSubmit={onCreate}>
          <input
            aria-label={t("Project name")}
            value={name}
            onChange={(event) => setName(event.target.value)}
            placeholder={t("Project name")}
            id="project-name"
            disabled={busy}
          />
          <Button variant="primary" type="submit" disabled={busy || !name.trim()}>
            {t("Create")}
          </Button>
        </Form>
      </section>

      <section className="ws-panel">
        <h2>{t("Projects")} <Badge tone="lime">{projects?.length ?? "–"}</Badge></h2>
        {projects === null ? <Feedback kind="loading">{t("Loading projects…")}</Feedback> : null}
        {empty ? (
          <Feedback kind="empty">
            {t("No projects yet.")} <a href="#project-name">{t("Create your first project")}</a> {t("to import a model.")}
          </Feedback>
        ) : null}
        {projects && projects.length > 0 ? (
          <ul className="ws-list">
            {projects.map((project, index) => (
              <li key={project.id} className="ws-list-item">
                <span className="ws-index">{String(index + 1).padStart(2, "0")}</span>
                <div>
                  <a href={`/projects/${project.id}`}>{project.name}</a>
                  <p className="ws-muted">{project.description || new Date(project.updated_at).toLocaleString(language)}</p>
                </div>
                <div className="ws-actions">
                  <a href={`/projects/${project.id}`}><ActionLabel name="Open ↗" /></a>
                  <Button type="button" disabled={busy} onClick={() => void onRename(project)}>
                    <ActionLabel name="Rename" />
                  </Button>
                  <Button type="button" disabled={busy} onClick={() => void onArchive(project)}>
                    <ActionLabel name="Archive" />
                  </Button>
                </div>
              </li>
            ))}
          </ul>
        ) : null}
      </section>
    </main>
  );
}
