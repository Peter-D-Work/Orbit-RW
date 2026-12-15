import { useEffect, useMemo, useState, type FormEvent } from "react";
import { Brand, Button, Feedback, Form, NumericInput, ProjectNav } from "../design";
import { bindingStudioHref } from "../bindingStudio/api";
import { sceneStudioHref } from "../sceneStudio/api";
import { taskDebuggerHref } from "../taskDebugger/api";
import { listProjectModels } from "../workspace/api";
import {
  fetchModelRevisionStructure,
  fetchTaskComponents,
  fetchTaskRevision,
  saveTaskRevision,
  smokeTaskRevision,
  taskStudioHref,
  validateTaskRevision,
} from "./api";
import { SectionEditor } from "./SectionEditor";
import { ValidationPanel } from "./ValidationPanel";
import {
  TASK_SECTIONS,
  catalogFromStructure,
  componentsFromRevision,
  type BuiltinComponent,
  type ModelCatalog,
  type ModelOption,
  type SmokeReport,
  type TaskComponent,
  type TaskSection,
  type ValidationReport,
} from "./types";

type Props = {
  projectId: string;
  taskId: string;
  revisionId: string;
};

type SectionState = Record<TaskSection, TaskComponent[]>;

function emptySections(): SectionState {
  return {
    commands: [],
    observations: [],
    actions: [],
    rewards: [],
    terminations: [],
    events: [],
    randomization: [],
    curriculum: [],
  };
}

export function TaskStudioPage(props: Props) {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [checking, setChecking] = useState(false);
  const [taskName, setTaskName] = useState("");
  const [revisionNumber, setRevisionNumber] = useState(1);
  const [currentRevisionId, setCurrentRevisionId] = useState(props.revisionId);
  const [contentHash, setContentHash] = useState("");
  const [controlDt, setControlDt] = useState(0.02);
  const [decimation, setDecimation] = useState(4);
  const [sections, setSections] = useState<SectionState>(emptySections);
  const [catalog, setCatalog] = useState<BuiltinComponent[]>([]);
  const [models, setModels] = useState<ModelOption[]>([]);
  const [modelRevisionId, setModelRevisionId] = useState("");
  const [modelCatalog, setModelCatalog] = useState<ModelCatalog | null>(null);
  const [validation, setValidation] = useState<ValidationReport | null>(null);
  const [smoke, setSmoke] = useState<SmokeReport | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    setCurrentRevisionId(props.revisionId);
    Promise.all([
      fetchTaskRevision(props.taskId, props.revisionId),
      fetchTaskComponents(),
      listProjectModels(props.projectId),
    ])
      .then(([revision, components, modelItems]) => {
        if (cancelled) return;
        setTaskName(revision.name);
        setRevisionNumber(revision.revision_number);
        setCurrentRevisionId(revision.revision_id);
        setContentHash(revision.content_sha256);
        setControlDt(revision.control_dt);
        setDecimation(revision.decimation);
        const next = emptySections();
        for (const section of TASK_SECTIONS) {
          next[section] = componentsFromRevision(revision, section);
        }
        setSections(next);
        setCatalog(components);
        const options: ModelOption[] = [];
        for (const model of modelItems) {
          const latest = model.revisions[0];
          if (!latest || model.archived_at) continue;
          options.push({
            modelId: model.id,
            modelName: model.name,
            revisionId: latest.id,
            revisionNumber: latest.revision_number,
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
  }, [props.projectId, props.taskId, props.revisionId]);

  useEffect(() => {
    const selected = models.find((item) => item.revisionId === modelRevisionId);
    if (!selected) {
      setModelCatalog(null);
      return;
    }
    let cancelled = false;
    void fetchModelRevisionStructure(selected.modelId, selected.revisionId)
      .then((structure) => {
        if (!cancelled) setModelCatalog(catalogFromStructure(structure));
      })
      .catch(() => {
        if (!cancelled) setModelCatalog(null);
      });
    return () => {
      cancelled = true;
    };
  }, [modelRevisionId, models]);

  const rewardCount = useMemo(
    () => sections.rewards.filter((item) => item.enabled).length,
    [sections.rewards],
  );

  function setSection(section: TaskSection, items: TaskComponent[]) {
    setSections((current) => ({ ...current, [section]: items }));
  }

  async function persistDraft() {
    const saved = await saveTaskRevision(props.taskId, currentRevisionId, {
      control_dt: controlDt,
      decimation,
      sections,
    });
    setCurrentRevisionId(saved.revision_id);
    setRevisionNumber(saved.revision_number);
    setContentHash(saved.content_sha256);
    window.history.replaceState(
      null,
      "",
      taskStudioHref(props.projectId, saved.task_id, saved.revision_id),
    );
    return saved;
  }

  async function onSave(event: FormEvent) {
    event.preventDefault();
    setSaving(true);
    setError(null);
    try {
      const saved = await persistDraft();
      window.location.assign(taskStudioHref(props.projectId, saved.task_id, saved.revision_id));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Save failed");
      setSaving(false);
    }
  }

  async function onValidate() {
    setChecking(true);
    setError(null);
    setSmoke(null);
    try {
      const saved = await persistDraft();
      const report = await validateTaskRevision(saved.task_id, saved.revision_id, modelRevisionId);
      setValidation(report);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Validation failed");
    } finally {
      setChecking(false);
    }
  }

  async function onSmoke() {
    setChecking(true);
    setError(null);
    try {
      const saved = await persistDraft();
      const report = await smokeTaskRevision(saved.task_id, saved.revision_id, modelRevisionId);
      setSmoke(report);
      setValidation(report.validation);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Smoke failed");
    } finally {
      setChecking(false);
    }
  }

  return (
    <div className="ws task-studio" data-testid="task-studio">
      <header className="ws-bar">
        <Brand />
        <ProjectNav projectId={props.projectId} />
      </header>

      <main className="ws-shell task-studio-layout">
        <header className="ws-header">
          <div>
            <h1>Task Studio</h1>
            <p>
              {taskName || "Task"} · revision #{revisionNumber} · {rewardCount} active rewards ·{" "}
              <code>{currentRevisionId}</code>
            </p>
          </div>
          <div className="task-header-links">
            <a href={sceneStudioHref(props.projectId, props.taskId, currentRevisionId)}>Open Scene</a>
            <a href={bindingStudioHref(props.projectId, props.taskId, currentRevisionId)}>Open Binding</a>
            <a href={taskDebuggerHref(props.projectId, props.taskId, currentRevisionId)}>Open Debugger</a>
            <a href={`/projects/${props.projectId}`}>Back to project</a>
          </div>
        </header>

        {loading ? <Feedback kind="loading">Loading task…</Feedback> : null}
        {error ? <Feedback kind="error">{error}</Feedback> : null}

        {!loading && !error ? (
          <div className="task-studio-grid">
            <Form className="orbit-stack task-form" onSubmit={onSave} data-testid="task-form">
              <section className="ws-panel" aria-label="Timing">
                <h2>Timing</h2>
                <label className="task-field">
                  <span>Control dt</span>
                  <NumericInput
                    label="Control dt"
                    name="control_dt"
                    value={controlDt}
                    onChange={(event) => setControlDt(Number(event.target.value))}
                  />
                </label>
                <label className="task-field">
                  <span>Decimation</span>
                  <NumericInput
                    label="Decimation"
                    name="decimation"
                    value={decimation}
                    onChange={(event) => setDecimation(Number(event.target.value))}
                  />
                </label>
                <p className="ws-muted">
                  Content hash: <code>{contentHash.slice(0, 12)}…</code>
                </p>
              </section>

              {TASK_SECTIONS.map((section) => (
                <SectionEditor
                  key={section}
                  section={section}
                  items={sections[section]}
                  catalog={catalog}
                  modelCatalog={modelCatalog}
                  onChange={(items) => setSection(section, items)}
                />
              ))}

              <Button type="submit" variant="primary" disabled={saving}>
                {saving ? "Saving…" : "Save TaskRevision"}
              </Button>
            </Form>

            <ValidationPanel
              models={models}
              modelRevisionId={modelRevisionId}
              onModelChange={setModelRevisionId}
              validation={validation}
              smoke={smoke}
              busy={checking}
              onValidate={() => void onValidate()}
              onSmoke={() => void onSmoke()}
            />
          </div>
        ) : null}
      </main>
    </div>
  );
}
