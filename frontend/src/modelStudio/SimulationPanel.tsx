import { useT } from "../i18n";
import { useEffect, useState } from "react";
import { Badge, Button, Feedback, NumericInput } from "../design";
import {
  MAX_EXTERNAL_FORCE,
  MAX_EXTERNAL_TORQUE,
  actuatorCommandAllowed,
  clampSpeed,
  externalWrenchAllowed,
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
  const t = useT();
  const playing = props.session?.status === "playing";
  const stopped = props.session?.status === "stopped";
  const [commandError, setCommandError] = useState<null | "force" | { name: string; range: [number, number] }>(null);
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
      setCommandError({ name, range: ctrlrange });
      return;
    }
    setCommandError(null);
    props.onActuator(name, ctrl);
  }

  function applyForce() {
    if (!bodyName) return;
    if (!externalWrenchAllowed(force, torque)) {
      setCommandError("force");
      return;
    }
    setCommandError(null);
    props.onForce(bodyName, force, torque);
  }

  const message = commandError === "force"
    ? t("Force must stay within {0} and torque within {1}", MAX_EXTERNAL_FORCE, MAX_EXTERNAL_TORQUE)
    : commandError
      ? t("{0} is outside [{1}, {2}]", commandError.name, ...commandError.range)
      : props.error;

  return (
    <aside className="ms-sim" data-testid="simulation-panel" data-mode={props.mode}>
      <Button
        variant={props.mode === "static" ? "primary" : "default"}
        disabled={props.busy}
        onClick={() => {
          setCommandError(null);
          props.onMode(props.mode === "static" ? "simulation" : "static");
        }}
      >
        {props.mode === "static" ? t("Physics simulation") : t("Static preview")}
      </Button>
      {stopped ? <Badge tone="yellow">{t("Stopped")}</Badge> : null}
      {props.mode === "simulation" && !props.session && !message ? (
        <Feedback kind="loading">{t("Starting simulation…")}</Feedback>
      ) : null}

      {message ? <Feedback kind="error" request={!commandError}>{message}</Feedback> : null}

      {props.mode === "simulation" && props.session ? (
        <>
          <div className="ms-sim-actions">
            <Button type="button" variant="primary" disabled={props.busy || playing || stopped} onClick={props.onPlay}>
              {t("Play")}
            </Button>
            <Button type="button" disabled={props.busy || !playing} onClick={props.onPause}>
              {t("Pause")}
            </Button>
            <Button type="button" disabled={props.busy || playing} onClick={props.onReset}>
              {t("Reset")}
            </Button>
            <Button type="button" disabled={props.busy || playing || stopped} onClick={props.onStep}>
              {t("Step")}
            </Button>
          </div>
          <label className="ms-sim-field">
            {t("Speed")}
            <NumericInput
              label={t("Speed multiplier")}
              min={0.25}
              max={16}
              step={0.25}
              value={props.session.speed}
              disabled={props.busy || stopped}
              onChange={(event) => props.onSpeed(clampSpeed(Number(event.target.value)))}
            />
          </label>
          <p className="ms-muted">t = {formatNum(props.session.time)}</p>

          <h3>{t("Actuators")}</h3>
          {props.session.actuators.length === 0 ? (
            <Feedback kind="empty">{t("This revision has no actuators.")}</Feedback>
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
                  aria-label={t("{0} slider", actuator.name)}
                  disabled={props.busy || stopped}
                  onChange={(event) =>
                    commitActuator(actuator.name, Number(event.target.value), actuator.ctrlrange)
                  }
                />
                <NumericInput
                  label={t("{0} command", actuator.name)}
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

          <h3>{t("External force")}</h3>
          <label className="ms-sim-field">
            {t("Body")}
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
            label={t("Force")}
            values={force}
            disabled={props.busy || stopped}
            onChange={setForce}
          />
          <WrenchFields
            label={t("Torque")}
            values={torque}
            disabled={props.busy || stopped}
            onChange={setTorque}
          />
          <Button type="button" disabled={props.busy || stopped || !bodyName} onClick={applyForce}>
            {t("Apply force")}
          </Button>

          <h3>{t("Joints")}</h3>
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

          <h3>{t("Sensors")}</h3>
          {props.session.sensors.length === 0 ? (
            <Feedback kind="empty">{t("No sensors.")}</Feedback>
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

          <h3>{t("Contacts")}</h3>
          {props.session.contacts.length === 0 ? (
            <Feedback kind="empty">{t("No contacts.")}</Feedback>
          ) : (
            <ul>
              {props.session.contacts.map((contact, index) => (
                <li key={`${contact.geom1}-${contact.geom2}-${index}`}>
                  {contact.geom1} · {contact.geom2} @ {contact.pos.map((item) => formatNum(item)).join(", ")}
                </li>
              ))}
            </ul>
          )}

          <h3>{t("Center of mass")}</h3>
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
