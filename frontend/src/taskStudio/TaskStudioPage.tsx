import { useTrainingContext } from "../design/useTrainingContext";
import { TaskContext } from "../design/TaskContext";
import { RevisionHistory } from "../design/RevisionHistory";
import { useT } from "../i18n";
import { useEffect, useMemo, useState, type FormEvent } from "react";
import { Button, Feedback, Form, NumericInput } from "../design";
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

const indexPaths = {
  timing: "M12 6v6l4 2M9 2h6M12 3v2M12 4a9 9 0 1 0 .01 0",
  commands: "m4 5 7 7-7 7m8 0h9",
  observations: "M2 12Q12 -3 22 12Q12 27 2 12ZM12 9a3 3 0 1 0 .01 0",
  actions: "m14 2-10 12h7l-1 8 10-12h-7z",
  rewards: "M5 3h14v7l-7 4-7-4zM12 14v7m-5 0h10",
  terminations: "M8 2h8l6 6v8l-6 6H8l-6-6V8zM8 12h8",
  events: "M2 12h5l3-8 4 16 3-8h5",
  randomization: "M2 6h4c5 0 7 12 12 12h4m-4-4 4 4-4 4M2 18h4c5 0 7-12 12-12h4m-4-4 4 4-4 4",
  curriculum: "M2 20h6v-6h6V8h6V2",
  all: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
};

function currentSection() {
  const id = location.hash.slice(1);
  return Object.hasOwn(indexPaths, id) ? id : "all";
}

function TaskIndex({ sections, active }: { sections: SectionState; active: string }) {
  const t = useT();
  return (
    <nav className="task-index" aria-label={t("Task sections")}>
      {(["all", "timing", ...TASK_SECTIONS] as const).map(id => (
        <a key={id} href={`#${id}`} aria-current={active === id ? "location" : undefined}>
          <svg aria-hidden="true" width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
            <path d={indexPaths[id]} />
          </svg>
          {t(id === "timing" ? "Timing" : id === "all" ? "All" : id)}
          {id !== "timing" && id !== "all" && <span>{sections[id].length}</span>}
        </a>
      ))}
    </nav>
  );
}

export function TaskStudioPage(props: Props) {
  const [active, setActive] = useState(currentSection);
  useEffect(() => {
    const sync = () => {
      setActive(currentSection());
      document.getElementById("task-edit")?.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", sync);
    return () => window.removeEventListener("hashchange", sync);
  }, []);
  const t = useT();
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [checking, setChecking] = useState(false);
  const [taskName, setTaskName] = useState("");
  const [revisionNumber, setRevisionNumber] = useState(1);
  const [currentRevisionId, setCurrentRevisionId] = useState(props.revisionId);
  const training = useTrainingContext(props.projectId, currentRevisionId);
  const [contentHash, setContentHash] = useState("");
  const [controlDt, setControlDt] = useState(0.02);
  const [decimation, setDecimation] = useState(4);
  const [sections, setSections] = useState<SectionState>(emptySections);
  const [observationContracts, setObservationContracts] = useState<Array<Record<string, unknown>>>([]);
  const [observationMappings, setObservationMappings] = useState<Array<Record<string, unknown>>>([]);
  const [actionContracts, setActionContracts] = useState<Array<Record<string, unknown>>>([]);
  const [resolvedContracts, setResolvedContracts] = useState<Array<Record<string, unknown>>>([]);
  const [contractDraft, setContractDraft] = useState("");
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
        const storedContracts = revision.observation_contracts ?? [];
        const storedMappings = revision.observation_mappings ?? [];
        const storedActions = revision.action_contracts ?? [];
        const resolved = revision.resolved_observation_contracts ?? storedContracts;
        setObservationContracts(storedContracts);
        setObservationMappings(storedMappings);
        setActionContracts(storedActions);
        setResolvedContracts(resolved);
        setContractDraft(JSON.stringify({
          observation_contracts: storedContracts,
          observation_mappings: storedMappings,
          action_contracts: storedActions,
        }, null, 2));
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

  function clearReport() {
    setValidation(null);
    setSmoke(null);
  }

  function setSection(section: TaskSection, items: TaskComponent[]) {
    clearReport();
    setSections((current) => ({ ...current, [section]: items }));
  }

  async function persistDraft() {
    let parsedContracts = observationContracts;
    let parsedMappings = observationMappings;
    let parsedActions = actionContracts;
    if (contractDraft.trim()) {
      const parsed = JSON.parse(contractDraft) as {
        observation_contracts?: Array<Record<string, unknown>>;
        observation_mappings?: Array<Record<string, unknown>>;
        action_contracts?: Array<Record<string, unknown>>;
      };
      parsedContracts = parsed.observation_contracts ?? [];
      parsedMappings = parsed.observation_mappings ?? [];
      parsedActions = parsed.action_contracts ?? [];
    }
    const saved = await saveTaskRevision(props.taskId, currentRevisionId, {
      control_dt: controlDt,
      decimation,
      sections,
      observation_contracts: parsedContracts,
      observation_mappings: parsedMappings,
      action_contracts: parsedActions,
    });
    setCurrentRevisionId(saved.revision_id);
    setRevisionNumber(saved.revision_number);
    setContentHash(saved.content_sha256);
    window.history.replaceState(
      null,
      "",
      taskStudioHref(props.projectId, saved.task_id, saved.revision_id) + location.hash,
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
    clearReport();
    setChecking(true);
    setError(null);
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
    clearReport();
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
    <>
      <TaskContext {...props} current="Setup" training={training} revisionId={currentRevisionId} name={taskName} revisionNumber={revisionNumber} detail={t("{0} active rewards", rewardCount)}>
        {contentHash && <RevisionHistory {...props} revisionId={currentRevisionId} href={taskStudioHref} />}
      </TaskContext>
      <main className="ws-shell task-studio-layout">

        {loading ? <Feedback kind="loading">{t("Loading task…")}</Feedback> : null}
        {error ? <Feedback kind="error" request>{error}</Feedback> : null}

        {!loading && contentHash ? (
          <div className="task-studio-grid">
            <TaskIndex active={active} sections={sections} />
            <Form id="task-edit" className="orbit-stack task-form" onSubmit={onSave} data-testid="task-form">
              <fieldset disabled={checking || saving}>
                {(active === "all" || active === "timing") && <section id="timing" className="ws-panel" aria-label={t("Timing")}>
                  <h2>{t("Timing")}</h2>
                  <label className="task-field">
                    <span>{t("Control dt")}</span>
                    <NumericInput
                      label={t("Control dt")}
                      name="control_dt"
                      value={controlDt}
                      onChange={(event) => { clearReport(); setControlDt(Number(event.target.value)); }}
                    />
                  </label>
                  <label className="task-field">
                    <span>{t("Decimation")}</span>
                    <NumericInput
                      label={t("Decimation")}
                      name="decimation"
                      value={decimation}
                      onChange={(event) => { clearReport(); setDecimation(Number(event.target.value)); }}
                    />
                  </label>
                  <p className="ws-muted">
                    {t("Content hash:")} <code>{contentHash.slice(0, 12)}…</code>
                  </p>
                </section>}

                {TASK_SECTIONS.filter(section => active === "all" || active === section).map((section) => (
                  <SectionEditor
                    key={section}
                    section={section}
                    items={sections[section]}
                    catalog={catalog}
                    modelCatalog={modelCatalog}
                    onChange={(items) => setSection(section, items)}
                  />
                ))}

                {(active === "all" || active === "observations") && (
                  <section id="observation-contracts" className="ws-panel" aria-label={t("Observation contracts")}>
                    <h2>{t("Observation contracts")}</h2>
                    <p className="ws-muted">
                      {t("Student, critic, teacher, privileged, and evaluation observations use independent contracts.")}
                    </p>
                    <ul className="orbit-stack">
                      {resolvedContracts.map((contract) => (
                        <li key={String(contract.contract_id ?? contract.role)}>
                          <strong>{String(contract.role)}</strong>
                          {" · "}
                          {String(contract.policy_id ?? contract.contract_id)}
                          {" · "}
                          {Array.isArray(contract.fields) ? contract.fields.length : 0} {t("fields")}
                        </li>
                      ))}
                    </ul>
                    <label className="task-field">
                      <span>{t("Contract JSON")}</span>
                      <textarea
                        name="observation_contracts"
                        aria-label={t("Contract JSON")}
                        rows={12}
                        value={contractDraft}
                        onChange={(event) => { clearReport(); setContractDraft(event.target.value); }}
                      />
                    </label>
                  </section>
                )}
              </fieldset>
            </Form>

            <aside className="task-review" id="validation">
              <Button form="task-edit" className="task-save" type="submit" variant="primary" disabled={saving || checking}>
                {saving ? t("Saving…") : t("Save TaskRevision")}
              </Button>
              <ValidationPanel
                models={models}
                modelRevisionId={modelRevisionId}
                onModelChange={id => { clearReport(); setModelRevisionId(id); }}
                validation={validation}
                smoke={smoke}
                busy={checking}
                saving={saving}
                onValidate={() => void onValidate()}
                onSmoke={() => void onSmoke()}
              />
            </aside>
          </div>
        ) : null}
      </main>
    </>
  );
}
