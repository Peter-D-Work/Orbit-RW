import { useEffect, useState } from "react";
import { Badge, Button, Feedback, NumericInput } from "../design";
import {
  MAX_EXTERNAL_FORCE,
  MAX_EXTERNAL_TORQUE,
  actuatorCommandAllowed,
  clampSpeed,
  externalWrenchAllowed,
  studioModeLabel,
  type StudioMode,
} from "./simMode";
import type { SimulationState } from "./types";

type SimulationPanelProps = {
  mode: StudioMode;
  session: SimulationState | null;
  bodies: Array<{ name: string }>;
  busy: boolean;
  error: string | null;
  onMode: (mode: StudioMode) => void;
  onPlay: () => void;
  onPause: () => void;
  onReset: () => void;
  onStep: () => void;
  onSpeed: (speed: number) => void;
  onActuator: (name: string, ctrl: number) => void;
  onForce: (body: string, force: [number, number, number], torque: [number, number, number]) => void;
};

export function SimulationPanel(props: SimulationPanelProps) {
  const playing = props.session?.status === "playing";
  const stopped = props.session?.status === "stopped";
  const [commandError, setCommandError] = useState<string | null>(null);
  const [bodyName, setBodyName] = useState("");
  const [force, setForce] = useState<[number, number, number]>([0, 0, 0]);
  const [torque, setTorque] = useState<[number, number, number]>([0, 0, 0]);

  useEffect(() => {
    if (bodyName || props.bodies.length === 0) return;
    const named = props.bodies.find((body) => body.name && body.name !== "world");
    setBodyName(named?.name ?? props.bodies[0].name);
  }, [bodyName, props.bodies]);

  function commitActuator(name: string, ctrl: number, ctrlrange: [number, number]) {
    if (!actuatorCommandAllowed(ctrl, ctrlrange)) {
      setCommandError(`${name} is outside [${ctrlrange[0]}, ${ctrlrange[1]}]`);
      return;
    }
    setCommandError(null);
    props.onActuator(name, ctrl);
  }

  function applyForce() {
    if (!bodyName) return;
    if (!externalWrenchAllowed(force, torque)) {
      setCommandError(
        `Force must stay within ${MAX_EXTERNAL_FORCE} and torque within ${MAX_EXTERNAL_TORQUE}`,
      );
      return;
    }
    setCommandError(null);
    props.onForce(bodyName, force, torque);
  }

  const message = commandError ?? props.error;

  return (
    <aside className="ms-sim" data-testid="simulation-panel" data-mode={props.mode}>
      <div className="ms-sim-row">
        <h2>Physics</h2>
        <Badge tone={props.mode === "simulation" ? "lime" : "neutral"}>{studioModeLabel(props.mode)}</Badge>
        {stopped ? <Badge tone="yellow">Stopped</Badge> : null}
      </div>
      <div className="ms-sim-actions">
        <Button
          type="button"
          aria-pressed={props.mode === "static"}
          onClick={() => props.onMode("static")}
        >
          Static preview
        </Button>
        <Button
          type="button"
          variant="primary"
          aria-pressed={props.mode === "simulation"}
          onClick={() => props.onMode("simulation")}
        >
          Physics simulation
        </Button>
      </div>

      {props.mode === "static" ? (
        <p className="ms-muted">Static preview. Simulation does not change the scene file.</p>
      ) : null}

      {props.mode === "simulation" && !props.session && !message ? (
        <Feedback kind="loading">Starting simulation…</Feedback>
      ) : null}

      {message ? <Feedback kind="error">{message}</Feedback> : null}

      {props.mode === "simulation" && props.session ? (
        <>
          <div className="ms-sim-actions">
            <Button type="button" variant="primary" disabled={props.busy || playing || stopped} onClick={props.onPlay}>
              Play
            </Button>
            <Button type="button" disabled={props.busy || !playing} onClick={props.onPause}>
              Pause
            </Button>
            <Button type="button" disabled={props.busy || playing} onClick={props.onReset}>
              Reset
            </Button>
            <Button type="button" disabled={props.busy || playing || stopped} onClick={props.onStep}>
              Step
            </Button>
          </div>
          <label className="ms-sim-field">
            Speed
            <NumericInput
              label="Speed multiplier"
              min={0.25}
              max={16}
              step={0.25}
              value={props.session.speed}
              disabled={props.busy || stopped}
              onChange={(event) => props.onSpeed(clampSpeed(Number(event.target.value)))}
            />
          </label>
          <p className="ms-muted">t = {formatNum(props.session.time)}</p>

          <h3>Actuators</h3>
          {props.session.actuators.length === 0 ? (
            <Feedback kind="empty">This revision has no actuators.</Feedback>
          ) : (
            props.session.actuators.map((actuator) => (
              <label key={actuator.name} className="ms-sim-field">
                {actuator.name}
                <input
                  className="ms-sim-slider"
                  type="range"
                  min={actuator.ctrlrange[0]}
                  max={actuator.ctrlrange[1]}
                  step={0.01}
                  value={actuator.ctrl}
                  aria-label={`${actuator.name} slider`}
                  disabled={props.busy || stopped}
                  onChange={(event) =>
                    commitActuator(actuator.name, Number(event.target.value), actuator.ctrlrange)
                  }
                />
                <NumericInput
                  label={`${actuator.name} command`}
                  min={actuator.ctrlrange[0]}
                  max={actuator.ctrlrange[1]}
                  step={0.01}
                  value={actuator.ctrl}
                  disabled={props.busy || stopped}
                  onChange={(event) =>
                    commitActuator(actuator.name, Number(event.target.value), actuator.ctrlrange)
                  }
                />
              </label>
            ))
          )}

          <h3>External force</h3>
          <label className="ms-sim-field">
            Body
            <select
              value={bodyName}
              disabled={props.busy || stopped}
              onChange={(event) => setBodyName(event.target.value)}
            >
              {props.bodies
                .filter((body) => body.name)
                .map((body) => (
                  <option key={body.name} value={body.name}>
                    {body.name}
                  </option>
                ))}
            </select>
          </label>
          <WrenchFields
            label="Force"
            values={force}
            disabled={props.busy || stopped}
            onChange={setForce}
          />
          <WrenchFields
            label="Torque"
            values={torque}
            disabled={props.busy || stopped}
            onChange={setTorque}
          />
          <Button type="button" disabled={props.busy || stopped || !bodyName} onClick={applyForce}>
            Apply force
          </Button>

          <h3>Joints</h3>
          <dl>
            {props.session.joints.map((joint) => (
              <div key={joint.name}>
                <dt>{joint.name}</dt>
                <dd>
                  {formatNum(joint.position)} / {formatNum(joint.velocity)}
                </dd>
              </div>
            ))}
          </dl>

          <h3>Sensors</h3>
          {props.session.sensors.length === 0 ? (
            <Feedback kind="empty">No sensors.</Feedback>
          ) : (
            <dl>
              {props.session.sensors.map((sensor) => (
                <div key={sensor.name}>
                  <dt>{sensor.name}</dt>
                  <dd>{sensor.value.map((item) => formatNum(item)).join(", ")}</dd>
                </div>
              ))}
            </dl>
          )}

          <h3>Contacts</h3>
          {props.session.contacts.length === 0 ? (
            <Feedback kind="empty">No contacts.</Feedback>
          ) : (
            <ul>
              {props.session.contacts.map((contact, index) => (
                <li key={`${contact.geom1}-${contact.geom2}-${index}`}>
                  {contact.geom1} · {contact.geom2} @ {contact.pos.map((item) => formatNum(item)).join(", ")}
                </li>
              ))}
            </ul>
          )}

          <h3>Center of mass</h3>
          <p>{props.session.com.map((item) => formatNum(item)).join(", ")}</p>

          {props.session.diagnostics.length > 0 ? (
            <Feedback kind="error">
              {props.session.diagnostics.map((item) => item.message).join(" ")}
            </Feedback>
          ) : null}
        </>
      ) : null}
    </aside>
  );
}

function WrenchFields(props: {
  label: string;
  values: [number, number, number];
  disabled: boolean;
  onChange: (values: [number, number, number]) => void;
}) {
  const axes = ["x", "y", "z"] as const;
  return (
    <div className="ms-sim-wrench">
      {axes.map((axis, index) => (
        <NumericInput
          key={axis}
          label={`${props.label} ${axis}`}
          step="any"
          disabled={props.disabled}
          value={props.values[index]}
          onChange={(event) => {
            const next = [...props.values] as [number, number, number];
            next[index] = Number(event.target.value);
            props.onChange(next);
          }}
        />
      ))}
    </div>
  );
}

function formatNum(value: number): string {
  if (!Number.isFinite(value)) return "non-finite";
  return value.toFixed(4);
}
