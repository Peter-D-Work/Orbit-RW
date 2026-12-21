import { useTrainingContext } from "../design/useTrainingContext";
import { TaskContext } from "../design/TaskContext";
import { RevisionHistory } from "../design/RevisionHistory";
import { useT } from "../i18n";
import { useEffect, useMemo, useState, type FormEvent } from "react";
import { Button, Feedback, Form, NumericInput } from "../design";
import { fetchTaskRevision, saveTaskScene, sceneStudioHref } from "./api";
import { ScenePreview } from "./ScenePreview";
import {
  addObstacleDraft,
  draftFromScene,
  hasUnsupportedStaticFriction,
  isIdentityQuaternion,
  previewSceneFromDraft,
  removeObstacleDraft,
  sceneFromDraft,
  validateSceneDraft,
  type ObstacleDraft,
  type SceneDraft,
  type SceneDraftValidationError,
} from "./sceneDraft";
import { defaultScene, MAX_BOX_OBSTACLES, type SceneVec3, type TaskScene } from "./types";

type Props = {
  projectId: string;
  taskId: string;
  revisionId: string;
};

function formatRange(range: [number, number] | null, emptyLabel: string): string {
  return range ? `[${range[0]}, ${range[1]}]` : emptyLabel;
}

function formatVec3(vec: SceneVec3): string {
  return `(${vec.x}, ${vec.y}, ${vec.z})`;
}

function formatTarget(target: TaskScene["target"], emptyLabel: string): string {
  if (!target) return emptyLabel;
  if (target.mode === "position" && target.position) {
    return `position ${formatVec3(target.position)}`;
  }
  if (target.mode === "direction" && target.direction) {
    return `direction ${formatVec3(target.direction)}`;
  }
  return target.mode;
}

export function SceneStudioPage(props: Props) {
  const t = useT();
  const training = useTrainingContext(props.projectId, props.revisionId);
  const [loading, setLoading] = useState(true);
  const [requestError, setRequestError] = useState<string | null>(null);
  const [validationError, setValidationError] = useState<SceneDraftValidationError | null>(null);
  const [saving, setSaving] = useState(false);
  const [taskName, setTaskName] = useState("");
  const [revisionNumber, setRevisionNumber] = useState(1);
  const [contentHash, setContentHash] = useState("");
  const [baseScene, setBaseScene] = useState<TaskScene>(() => defaultScene());
  const [selected, setSelected] = useState(-1);

  const [hovered, setHovered] = useState(-1);

  function reveal(index: number) {
    setSelected(index);
    requestAnimationFrame(() => {
      const field = document.getElementById(`box-${index}`);
      field?.scrollIntoView({ block: "nearest" });
      field?.focus({ preventScroll: true });
    });
  }

  const [draft, setDraft] = useState<SceneDraft>(() => draftFromScene(defaultScene()));

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setRequestError(null);
    setValidationError(null);
    void fetchTaskRevision(props.taskId, props.revisionId)
      .then((revision) => {
        if (cancelled) return;
        setTaskName(revision.name);
        setRevisionNumber(revision.revision_number);
        setContentHash(revision.content_sha256);
        setBaseScene(revision.scene);
        setDraft(draftFromScene(revision.scene));
        setLoading(false);
      })
      .catch((err: Error) => {
        if (!cancelled) {
          setRequestError(err.message);
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [props.taskId, props.revisionId]);

  const previewScene = useMemo(() => previewSceneFromDraft(baseScene, draft), [baseScene, draft]);
  const frictionUnsupported = hasUnsupportedStaticFriction(draft.friction);

  function updateField<K extends Exclude<keyof SceneDraft, "obstacles">>(
    key: K,
    value: SceneDraft[K],
  ) {
    setValidationError(null);
    setDraft((current) => ({ ...current, [key]: value }));
  }

  function updateObstacle(index: number, updater: (current: ObstacleDraft) => ObstacleDraft) {
    setValidationError(null);
    setDraft((current) => ({
      ...current,
      obstacles: current.obstacles.map((item, itemIndex) =>
        itemIndex === index ? updater(item) : item,
      ),
    }));
  }

  function formatValidationError(err: SceneDraftValidationError): string {
    if (err.fieldLabelKey) {
      return t(err.key, t(err.fieldLabelKey), ...(err.args ?? []));
    }
    return t(err.key, ...(err.args ?? []));
  }

  async function onSave(event: FormEvent) {
    event.preventDefault();
    const invalid = validateSceneDraft(draft);
    if (invalid) {
      setValidationError(invalid);
      setRequestError(null);
      return;
    }

    setSaving(true);
    setRequestError(null);
    setValidationError(null);
    try {
      const nextScene = sceneFromDraft(baseScene, draft);
      const saved = await saveTaskScene(props.taskId, props.revisionId, nextScene);
      window.location.assign(sceneStudioHref(props.projectId, saved.task_id, saved.revision_id));
    } catch (err) {
      setRequestError(err instanceof Error ? err.message : "Save failed");
      setSaving(false);
    }
  }

  return (
    <>
      <TaskContext {...props} current="Scene" training={training} name={taskName} revisionNumber={revisionNumber}>
        {contentHash && <RevisionHistory {...props} href={sceneStudioHref} />}
      </TaskContext>
      <main className="ws-shell scene-studio-layout">

        {loading ? <Feedback kind="loading">{t("Loading scene…")}</Feedback> : null}
        {validationError ? (
          <Feedback kind="error">{formatValidationError(validationError)}</Feedback>
        ) : null}
        {requestError ? <Feedback kind="error" request>{requestError}</Feedback> : null}

        {!loading && contentHash ? (
          <div className="scene-studio-grid">
            <section className="ws-panel scene-form-panel" aria-label={t("Scene form")}>
              <h2>{t("Scene parameters")}</h2>
              <p className="ws-muted">
                {t("Edit mass and damping in Model Studio.")}
              </p>
              <Form
                id="scene-edit"
                className="orbit-stack"
                onSubmit={onSave}
                noValidate
                data-testid="scene-form"
              >
                <h3 className="scene-group">{t("Ground")}</h3>
                <label className="scene-field scene-full">
                  <span>{t("Ground friction")}</span>
                  <NumericInput
                    label={t("Ground friction")}
                    name="ground.friction"
                    value={draft.friction}
                    onChange={(event) => updateField("friction", event.target.value)}
                  />
                </label>
                <p className="scene-note" data-testid="ground-friction-notice">
                  {t("MJLab requires ground.friction = 1.0. Vary friction in domain randomization.")}
                </p>
                {frictionUnsupported ? (
                  <p
                    className="scene-warning"
                    role="status"
                    data-testid="ground-friction-warning"
                  >
                    {t(
                      "Warning: ground.friction = {0} will be rejected by mjlab_warp (mjlab 1.3.0). Keep 1.0 here and use randomization.friction_range for varied friction.",
                      draft.friction.trim(),
                    )}
                  </p>
                ) : null}

                <label className="scene-field">
                  <span>{t("Ground half-extent X")}</span>
                  <NumericInput
                    label={t("Ground half-extent X")}
                    name="ground.size_x"
                    value={draft.groundSizeX}
                    onChange={(event) => updateField("groundSizeX", event.target.value)}
                  />
                </label>
                <label className="scene-field">
                  <span>{t("Ground half-extent Y")}</span>
                  <NumericInput
                    label={t("Ground half-extent Y")}
                    name="ground.size_y"
                    value={draft.groundSizeY}
                    onChange={(event) => updateField("groundSizeY", event.target.value)}
                  />
                </label>
                <h3 className="scene-group">{t("Physics")}</h3>
                <label className="scene-field">
                  <span>{t("Initial height (z)")}</span>
                  <NumericInput
                    label={t("Robot initial height")}
                    name="robot_init.position.z"
                    value={draft.robotHeight}
                    onChange={(event) => updateField("robotHeight", event.target.value)}
                  />
                </label>
                <label className="scene-field">
                  <span>{t("Gravity z")}</span>
                  <NumericInput
                    label={t("Gravity z")}
                    name="physics.gravity.z"
                    value={draft.gravityZ}
                    onChange={(event) => updateField("gravityZ", event.target.value)}
                  />
                </label>
                <label className="scene-field scene-full">
                  <span>{t("Physics timestep")}</span>
                  <NumericInput
                    label={t("Physics timestep")}
                    name="physics.timestep"
                    value={draft.timestep}
                    onChange={(event) => updateField("timestep", event.target.value)}
                  />
                </label>

                <div className="scene-obstacles-header scene-group">
                  <span>
                    {t("Obstacles ({0}/{1})", draft.obstacles.length, MAX_BOX_OBSTACLES)}
                  </span>
                  <Button
                    data-testid="add-obstacle"
                    disabled={draft.obstacles.length >= MAX_BOX_OBSTACLES}
                    onClick={() => {
                      setValidationError(null);
                      setDraft((current) => addObstacleDraft(current));
                      reveal(draft.obstacles.length);
                    }}
                  >
                    <span aria-hidden="true">＋</span>{t("Add obstacle")}
                  </Button>
                </div>

                {draft.obstacles.length === 0 ? (
                  <p className="scene-note">{t("No obstacles configured.")}</p>
                ) : null}

                {draft.obstacles.length > 0 && (
                  <div className="scene-picker scene-full">
                    {draft.obstacles.map((box, i) => (
                      <Button key={i} data-hover={hovered === i} onPointerEnter={() => setHovered(i)} onPointerLeave={() => setHovered(-1)} aria-pressed={selected === i} onClick={() => reveal(i)}
                        title={box.name} aria-label={t("Obstacle {0}", i + 1) + " · " + box.name}>{i + 1}</Button>
                    ))}
                  </div>
                )}
                {draft.obstacles.map((obstacle, index) => (
                  <fieldset
                    key={`obstacle-${index}`}
                    id={`box-${index}`} tabIndex={-1} data-selected={selected === index} data-hover={hovered === index}
                    onPointerEnter={() => setHovered(index)} onPointerLeave={() => setHovered(-1)}
                    onFocusCapture={() => setSelected(index)}
                    className="scene-obstacle scene-box orbit-stack"
                    data-testid={`scene-obstacle-${index}`}
                  >
                    <legend>{t("Obstacle {0}", index + 1)}</legend>
                    <label className="scene-field">
                      <span>{t("Name")}</span>
                      <input
                        className="orbit-number"
                        name={`obstacle.${index}.name`}
                        value={obstacle.name}
                        onChange={(event) =>
                          updateObstacle(index, (current) => ({
                            ...current,
                            name: event.target.value,
                          }))
                        }
                      />
                    </label>
                    <span className="scene-axis-label">{t("Position")}</span>
                    {(["x", "y", "z"] as const).map((axis) => (
                      <label key={`pos-${index}-${axis}`} className="scene-field">
                        <span>{axis}</span>
                        <NumericInput
                          label={t("Obstacle position {0}", axis)}
                          name={`obstacle.${index}.position.${axis}`}
                          value={obstacle.position[axis]}
                          onChange={(event) =>
                            updateObstacle(index, (current) => ({
                              ...current,
                              position: {
                                ...current.position,
                                [axis]: event.target.value,
                              },
                            }))
                          }
                        />
                      </label>
                    ))}
                    <span className="scene-axis-label">{t("Half-extent")}</span>
                    {(["x", "y", "z"] as const).map((axis) => (
                      <label key={`ext-${index}-${axis}`} className="scene-field">
                        <span>{axis}</span>
                        <NumericInput
                          label={t("Obstacle half-extent {0}", axis)}
                          name={`obstacle.${index}.half_extents.${axis}`}
                          value={obstacle.half_extents[axis]}
                          onChange={(event) =>
                            updateObstacle(index, (current) => ({
                              ...current,
                              half_extents: {
                                ...current.half_extents,
                                [axis]: event.target.value,
                              },
                            }))
                          }
                        />
                      </label>
                    ))}
                    {!isIdentityQuaternion(obstacle.orientation) ? (
                      <p className="scene-meta" data-testid={`obstacle-orientation-${index}`}>
                        {t(
                          "Orientation (preserved): w={0}, x={1}, y={2}, z={3}",
                          obstacle.orientation.w,
                          obstacle.orientation.x,
                          obstacle.orientation.y,
                          obstacle.orientation.z,
                        )}
                      </p>
                    ) : null}
                    <Button
                      data-testid={`remove-obstacle-${index}`}
                      onClick={() => {
                        setValidationError(null);
                        setDraft((current) => removeObstacleDraft(current, index));
                        setSelected(-1);
                        setHovered(-1);
                      }}
                    >
                      {t("Remove obstacle")}
                    </Button>
                  </fieldset>
                ))}

                <fieldset className="scene-obstacle orbit-stack">
                  <legend>{t("Domain randomization (ranges only)")}</legend>
                  <label className="scene-field">
                    <span>{t("Friction low")}</span>
                    <NumericInput
                      label={t("Friction range low")}
                      name="randomization.friction_range.low"
                      value={draft.frictionLow}
                      onChange={(event) => updateField("frictionLow", event.target.value)}
                    />
                  </label>
                  <label className="scene-field">
                    <span>{t("Friction high")}</span>
                    <NumericInput
                      label={t("Friction range high")}
                      name="randomization.friction_range.high"
                      value={draft.frictionHigh}
                      onChange={(event) => updateField("frictionHigh", event.target.value)}
                    />
                  </label>
                </fieldset>

                <details className="scene-preserved" data-testid="scene-preserved-fields">
                  <summary>{t("Preserved task fields")}</summary>
                  <dl className="scene-preserved-list">
                    <div>
                      <dt>{t("Initial position X / Y")}</dt>
                      <dd>{baseScene.robot_init.position.x}, {baseScene.robot_init.position.y}</dd>
                    </div>
                    <div>
                      <dt>{t("Initial orientation")}</dt>
                      <dd>{(["w", "x", "y", "z"] as const).map(axis => baseScene.robot_init.orientation[axis]).join(", ")}</dd>
                    </div>
                    <div>
                      <dt>{t("Gravity X / Y")}</dt>
                      <dd>{baseScene.physics.gravity.x}, {baseScene.physics.gravity.y}</dd>
                    </div>
                    {Object.entries(baseScene.robot_init.joint_positions).map(([joint, position]) => (
                      <div key={joint}><dt>{joint}</dt><dd>{position}</dd></div>
                    ))}
                    <div>
                      <dt>{t("Gravity z range")}</dt>
                      <dd>{formatRange(baseScene.randomization.gravity_z_range, t("None"))}</dd>
                    </div>
                    <div>
                      <dt>{t("Robot xy range")}</dt>
                      <dd>{formatRange(baseScene.randomization.robot_xy_range, t("None"))}</dd>
                    </div>
                    <div>
                      <dt>{t("Target")}</dt>
                      <dd>{formatTarget(baseScene.target, t("None"))}</dd>
                    </div>
                    <div>
                      <dt>{t("Reset fall height")}</dt>
                      <dd>{baseScene.reset.fall_height}</dd>
                    </div>
                    <div>
                      <dt>{t("Max episode steps")}</dt>
                      <dd>{baseScene.reset.max_episode_steps ?? t("Default")}</dd>
                    </div>
                  </dl>
                </details>

                <p className="ws-muted">
                  {t("Content hash:")} <code>{contentHash.slice(0, 12)}…</code>
                </p>
              </Form>
            </section>

            <section className="ws-panel scene-preview-panel" aria-label={t("Scene preview")}>
              <h2>{t("Preview")}</h2>
              <ScenePreview scene={previewScene} selected={selected} onSelect={reveal} hovered={hovered} onHover={setHovered} />
              <div className="scene-legend">
                <span>{t("Initial pose")}</span>
                {draft.obstacles.length > 0 && <span>{draft.obstacles[selected]?.name || t("Obstacle")}</span>}
              </div>
              <div className="scene-save">
                <Button form="scene-edit" type="submit" variant="primary" disabled={saving}>
                  {saving ? t("Saving…") : t("Save scene revision")}
                </Button>
              </div>
            </section>
          </div>
        ) : null}
      </main>
    </>
  );
}
