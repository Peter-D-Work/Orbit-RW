import { useEffect, useState, type FormEvent } from "react";
import { Brand, Button, Feedback, Form, NumericInput, ProjectNav } from "../design";
import { fetchTaskRevision, saveTaskScene, sceneStudioHref } from "./api";
import { ScenePreview } from "./ScenePreview";
import { defaultScene, type TaskScene } from "./types";

type Props = {
  projectId: string;
  taskId: string;
  revisionId: string;
};

type ObstacleDraft = {
  name: string;
  position: { x: number; y: number; z: number };
  half_extents: { x: number; y: number; z: number };
};

function sceneFromDraft(
  base: TaskScene,
  friction: number,
  height: number,
  gravityZ: number,
  timestep: number,
  groundSize: number,
  obstacle: ObstacleDraft | null,
  frictionLow: string,
  frictionHigh: string,
): TaskScene {
  const randomization = { ...base.randomization };
  if (frictionLow !== "" && frictionHigh !== "") {
    randomization.friction_range = [Number(frictionLow), Number(frictionHigh)];
  } else {
    randomization.friction_range = null;
  }
  return {
    ...base,
    ground: {
      size_x: groundSize,
      size_y: groundSize,
      friction,
    },
    robot_init: {
      ...base.robot_init,
      position: { ...base.robot_init.position, z: height },
    },
    physics: {
      ...base.physics,
      gravity: { ...base.physics.gravity, z: gravityZ },
      timestep,
    },
    obstacles: obstacle
      ? [
          {
            name: obstacle.name,
            position: obstacle.position,
            half_extents: obstacle.half_extents,
            orientation: { w: 1, x: 0, y: 0, z: 0 },
          },
        ]
      : [],
    randomization,
  };
}

export function SceneStudioPage(props: Props) {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [taskName, setTaskName] = useState("");
  const [revisionNumber, setRevisionNumber] = useState(1);
  const [contentHash, setContentHash] = useState("");
  const [baseScene, setBaseScene] = useState<TaskScene>(defaultScene());

  const [friction, setFriction] = useState(0.8);
  const [height, setHeight] = useState(0);
  const [gravityZ, setGravityZ] = useState(-9.81);
  const [timestep, setTimestep] = useState(0.005);
  const [groundSize, setGroundSize] = useState(10);
  const [includeObstacle, setIncludeObstacle] = useState(false);
  const [obstacle, setObstacle] = useState<ObstacleDraft>({
    name: "crate",
    position: { x: 1, y: 0, z: 0.25 },
    half_extents: { x: 0.25, y: 0.25, z: 0.25 },
  });
  const [frictionLow, setFrictionLow] = useState("");
  const [frictionHigh, setFrictionHigh] = useState("");

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    void fetchTaskRevision(props.taskId, props.revisionId)
      .then((revision) => {
        if (cancelled) return;
        setTaskName(revision.name);
        setRevisionNumber(revision.revision_number);
        setContentHash(revision.content_sha256);
        setBaseScene(revision.scene);
        setFriction(revision.scene.ground.friction);
        setHeight(revision.scene.robot_init.position.z);
        setGravityZ(revision.scene.physics.gravity.z);
        setTimestep(revision.scene.physics.timestep);
        setGroundSize(revision.scene.ground.size_x);
        const first = revision.scene.obstacles[0];
        if (first) {
          setIncludeObstacle(true);
          setObstacle({
            name: first.name,
            position: { ...first.position },
            half_extents: { ...first.half_extents },
          });
        } else {
          setIncludeObstacle(false);
        }
        const range = revision.scene.randomization.friction_range;
        setFrictionLow(range ? String(range[0]) : "");
        setFrictionHigh(range ? String(range[1]) : "");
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
  }, [props.taskId, props.revisionId]);

  const draftScene = sceneFromDraft(
    baseScene,
    friction,
    height,
    gravityZ,
    timestep,
    groundSize,
    includeObstacle ? obstacle : null,
    frictionLow,
    frictionHigh,
  );

  async function onSave(event: FormEvent) {
    event.preventDefault();
    setSaving(true);
    setError(null);
    try {
      const saved = await saveTaskScene(props.taskId, props.revisionId, draftScene);
      window.location.assign(sceneStudioHref(props.projectId, saved.task_id, saved.revision_id));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Save failed");
      setSaving(false);
    }
  }

  return (
    <div className="ws scene-studio">
      <header className="ws-bar">
        <Brand />
        <ProjectNav projectId={props.projectId} />
      </header>

      <main className="ws-shell scene-studio-layout">
        <header className="ws-header">
          <div>
            <h1>Scene</h1>
            <p>
              {taskName || "Task"} · revision #{revisionNumber} · <code>{props.revisionId}</code>
            </p>
          </div>
          <a href={`/projects/${props.projectId}`}>Back to project</a>
        </header>

        {loading ? <Feedback kind="loading">Loading scene…</Feedback> : null}
        {error ? <Feedback kind="error">{error}</Feedback> : null}

        {!loading && !error ? (
          <div className="scene-studio-grid">
            <section className="ws-panel scene-form-panel" aria-label="Scene form">
              <h2>Environment</h2>
              <p className="ws-muted">
                Ground, robot start pose, box obstacles, gravity. Robot mass and joint damping stay on
                Model Studio.
              </p>
              <Form className="orbit-stack" onSubmit={onSave} data-testid="scene-form">
                <label className="scene-field">
                  <span>Ground friction</span>
                  <NumericInput
                    label="Ground friction"
                    name="ground.friction"
                    value={friction}
                    onChange={(event) => setFriction(Number(event.target.value))}
                  />
                </label>
                <label className="scene-field">
                  <span>Ground half-extent</span>
                  <NumericInput
                    label="Ground half-extent"
                    name="ground.size_x"
                    value={groundSize}
                    onChange={(event) => setGroundSize(Number(event.target.value))}
                  />
                </label>
                <label className="scene-field">
                  <span>Robot initial height (z)</span>
                  <NumericInput
                    label="Robot initial height"
                    name="robot_init.position.z"
                    value={height}
                    onChange={(event) => setHeight(Number(event.target.value))}
                  />
                </label>
                <label className="scene-field">
                  <span>Gravity z</span>
                  <NumericInput
                    label="Gravity z"
                    name="physics.gravity.z"
                    value={gravityZ}
                    onChange={(event) => setGravityZ(Number(event.target.value))}
                  />
                </label>
                <label className="scene-field">
                  <span>Physics timestep</span>
                  <NumericInput
                    label="Physics timestep"
                    name="physics.timestep"
                    value={timestep}
                    onChange={(event) => setTimestep(Number(event.target.value))}
                  />
                </label>

                <label className="scene-field scene-check">
                  <input
                    type="checkbox"
                    checked={includeObstacle}
                    onChange={(event) => setIncludeObstacle(event.target.checked)}
                  />
                  <span>Include one box obstacle</span>
                </label>

                {includeObstacle ? (
                  <fieldset className="scene-obstacle orbit-stack">
                    <legend>Obstacle</legend>
                    <label className="scene-field">
                      <span>Name</span>
                      <input
                        className="orbit-number"
                        name="obstacle.name"
                        value={obstacle.name}
                        onChange={(event) =>
                          setObstacle((current) => ({ ...current, name: event.target.value }))
                        }
                      />
                    </label>
                    {(["x", "y", "z"] as const).map((axis) => (
                      <label key={`pos-${axis}`} className="scene-field">
                        <span>Position {axis}</span>
                        <NumericInput
                          label={`Obstacle position ${axis}`}
                          name={`obstacle.position.${axis}`}
                          value={obstacle.position[axis]}
                          onChange={(event) =>
                            setObstacle((current) => ({
                              ...current,
                              position: {
                                ...current.position,
                                [axis]: Number(event.target.value),
                              },
                            }))
                          }
                        />
                      </label>
                    ))}
                    {(["x", "y", "z"] as const).map((axis) => (
                      <label key={`ext-${axis}`} className="scene-field">
                        <span>Half-extent {axis}</span>
                        <NumericInput
                          label={`Obstacle half-extent ${axis}`}
                          name={`obstacle.half_extents.${axis}`}
                          value={obstacle.half_extents[axis]}
                          onChange={(event) =>
                            setObstacle((current) => ({
                              ...current,
                              half_extents: {
                                ...current.half_extents,
                                [axis]: Number(event.target.value),
                              },
                            }))
                          }
                        />
                      </label>
                    ))}
                  </fieldset>
                ) : null}

                <fieldset className="scene-obstacle orbit-stack">
                  <legend>Domain randomization (ranges only)</legend>
                  <label className="scene-field">
                    <span>Friction low</span>
                    <NumericInput
                      label="Friction range low"
                      name="randomization.friction_range.low"
                      value={frictionLow}
                      onChange={(event) => setFrictionLow(event.target.value)}
                    />
                  </label>
                  <label className="scene-field">
                    <span>Friction high</span>
                    <NumericInput
                      label="Friction range high"
                      name="randomization.friction_range.high"
                      value={frictionHigh}
                      onChange={(event) => setFrictionHigh(event.target.value)}
                    />
                  </label>
                </fieldset>

                <p className="ws-muted">
                  Content hash: <code>{contentHash.slice(0, 12)}…</code>
                </p>
                <Button type="submit" variant="primary" disabled={saving}>
                  {saving ? "Saving…" : "Save scene revision"}
                </Button>
              </Form>
            </section>

            <section className="ws-panel scene-preview-panel" aria-label="Scene preview">
              <h2>Preview</h2>
              <ScenePreview scene={draftScene} />
            </section>
          </div>
        ) : null}
      </main>
    </div>
  );
}
