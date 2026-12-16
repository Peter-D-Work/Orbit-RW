import { useT } from "../i18n";
import { useEffect, useState, type FormEvent } from "react";
import { StudioHeader, Button, Feedback, Form } from "../design";
import { listProjectModels } from "../workspace/api";
import {
  createTaskFromTemplate,
  fetchModelRevisionStructure,
  fetchTaskTemplates,
  taskStudioHref,
} from "./api";
import { catalogFromStructure, type ModelOption, type TaskTemplate } from "./types";

type Props = {
  projectId: string;
};

export function TaskCreatePage({ projectId }: Props) {
  const t = useT();
  const [templates, setTemplates] = useState<TaskTemplate[]>([]);
  const [models, setModels] = useState<ModelOption[]>([]);
  const [bodies, setBodies] = useState<string[]>([]);
  const [name, setName] = useState("walking");
  const [template, setTemplate] = useState("walking");
  const [modelRevisionId, setModelRevisionId] = useState("");
  const [baseBody, setBaseBody] = useState("");
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    Promise.all([fetchTaskTemplates(), listProjectModels(projectId)])
      .then(([templateItems, modelItems]) => {
        if (cancelled) return;
        setTemplates(templateItems);
        if (templateItems[0]) setTemplate(templateItems[0].id);
        const options: ModelOption[] = [];
        for (const model of modelItems) {
          const revision = model.revisions[0];
          if (!revision || model.archived_at) continue;
          options.push({
            modelId: model.id,
            modelName: model.name,
            revisionId: revision.id,
            revisionNumber: revision.revision_number,
          });
        }
        setModels(options);
        if (options[0]) setModelRevisionId(options[0].revisionId);
        setLoading(false);
      })
      .catch((err: Error) => {
        if (!cancelled) {
          setError(err.message);
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [projectId]);

  useEffect(() => {
    const selected = models.find((item) => item.revisionId === modelRevisionId);
    if (!selected) {
      setBodies([]);
      setBaseBody("");
      return;
    }
    let cancelled = false;
    void fetchModelRevisionStructure(selected.modelId, selected.revisionId)
      .then((structure) => {
        if (cancelled) return;
        const catalog = catalogFromStructure(structure);
        setBodies(catalog.bodies);
        setBaseBody((current) => current || catalog.bodies[0] || "");
      })
      .catch(() => {
        if (!cancelled) {
          setBodies([]);
          setBaseBody("");
        }
      });
    return () => {
      cancelled = true;
    };
  }, [modelRevisionId, models]);

  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    setSaving(true);
    setError(null);
    try {
      const created = await createTaskFromTemplate(projectId, {
        name,
        template,
        base_body: baseBody,
      });
      window.location.assign(taskStudioHref(projectId, created.task_id, created.revision_id));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Create failed");
      setSaving(false);
    }
  }

  const selected = templates.find(item => item.id === template);
  return (
    <div className="ws task-studio">
      <StudioHeader projectId={projectId} />
      <main className="ws-shell task-create">
        <header className="ws-header">
          <div>
            <h1>{t("New Task")}</h1>
            <p>{t("Create a TaskRevision from a built-in template.")}</p>
          </div>
        </header>

        {loading ? <Feedback kind="loading">{t("Loading templates…")}</Feedback> : null}
        {error ? <Feedback kind="error" request>{error}</Feedback> : null}

        {!loading ? (
          <section className="ws-panel" aria-label={t("Create task from template")}>
            {!models.length && <Feedback kind="empty"><a href={`/projects/${projectId}#models`}>{t("Import a model for name suggestions")}</a></Feedback>}
            <Form className="orbit-stack" onSubmit={onSubmit} data-testid="task-create-form">
              <label className="task-field">
                <span>{t("Name")}</span>
                <input
                  className="orbit-number"
                  name="name"
                  value={name}
                  onChange={(event) => setName(event.target.value)}
                  required
                />
              </label>
              <label className="task-field">
                <span>{t("Template")}</span>
                <select
                  name="template"
                  aria-describedby="template-details"
                  aria-label={t("Task template")}
                  value={template}
                  onChange={(event) => setTemplate(event.target.value)}
                >
                  {templates.map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.id}
                    </option>
                  ))}
                </select>
              </label>
              <p className="template-details" id="template-details">
                {selected?.description}
              </p>
              <label className="task-field">
                <span>{t("Reference model (for body names)")}</span>
                <select
                  name="model_revision_id"
                  aria-label={t("Reference model revision")}
                  value={modelRevisionId}
                  onChange={(event) => {
                    setModelRevisionId(event.target.value);
                    setBaseBody("");
                  }}
                >
                  <option value="">{t("Select model…")}</option>
                  {models.map((model) => (
                    <option key={model.revisionId} value={model.revisionId}>
                      {model.modelName} {t("· rev #")}{model.revisionNumber}
                    </option>
                  ))}
                </select>
              </label>
              <label className="task-field">
                <span>{t("Base body")}</span>
                <input
                  className="orbit-number"
                  name="base_body"
                  list="base-body-suggest"
                  value={baseBody}
                  onChange={(event) => setBaseBody(event.target.value)}
                  required
                />
                <datalist id="base-body-suggest">
                  {bodies.map((body) => (
                    <option key={body} value={body} />
                  ))}
                </datalist>
              </label>
              <Button type="submit" variant="primary" disabled={saving || !baseBody}>
                {saving ? t("Creating…") : t("Create TaskRevision")}
              </Button>
            </Form>
          </section>
        ) : null}
      </main>
    </div>
  );
}
