import { useT } from "../i18n";
import { NumericInput } from "../design";
import { parseSelectionId } from "./selection";
import type { ModelStructure, SelectionId } from "./types";
import type { OverrideDraft } from "./undoStack";

type InspectorProps = {
  structure: ModelStructure | null;
  selectedId: SelectionId | null;
  disabled?: boolean;
  onOverride?: (draft: OverrideDraft) => void;
};

export function Inspector(props: InspectorProps) {
  const t = useT();
  const parsed = parseSelectionId(props.selectedId);
  const details = parsed && props.structure ? resolveDetails(props.structure, parsed.kind, parsed.name) : null;

  return (
    <aside className="ms-inspector" data-testid="model-inspector">
      <h2>{t("Inspector")}</h2>
      {!details ? (
        <p className="ms-muted">{t("Select a tree or viewport node.")}</p>
      ) : (
        <dl>
          <div>
            <dt>{t("Name")}</dt>
            <dd data-testid="inspector-name">{details.name}</dd>
          </div>
          {details.type !== undefined && (
            <div>
              <dt>{t("Type")}</dt>
              <dd>{details.type}</dd>
            </div>
          )}
          {details.mass !== undefined && (
            <EditableNumber
              label={t("Mass")}
              testId="inspector-mass"
              value={details.mass}
              disabled={props.disabled || details.mass === null}
              onCommit={(value) =>
                props.onOverride?.({
                  target_type: "body",
                  target_name: details.name,
                  attribute: "mass",
                  value,
                })
              }
            />
          )}
          {details.damping !== undefined && (
            <EditableNumber
              label={t("Damping")}
              testId="inspector-damping"
              value={details.damping}
              disabled={props.disabled}
              onCommit={(value) =>
                props.onOverride?.({
                  target_type: "joint",
                  target_name: details.name,
                  attribute: "damping",
                  value,
                })
              }
            />
          )}
          {details.gear !== undefined && (
            <EditableNumber
              label={t("Gear")}
              testId="inspector-gear"
              value={details.gear}
              disabled={props.disabled}
              onCommit={(value) =>
                props.onOverride?.({
                  target_type: "actuator",
                  target_name: details.name,
                  attribute: "gear",
                  value,
                })
              }
            />
          )}
          {details.range !== undefined && (
            <div>
              <dt>{t("Range")}</dt>
              <dd>{details.range.join(", ")}</dd>
            </div>
          )}
          {details.ctrlrange !== undefined && (
            <div>
              <dt>{t("Ctrl range")}</dt>
              <dd>{details.ctrlrange.join(", ")}</dd>
            </div>
          )}
          {details.visual !== undefined && (
            <div>
              <dt>{t("Visual")}</dt>
              <dd>{details.visual ? "true" : "false"}</dd>
            </div>
          )}
        </dl>
      )}
    </aside>
  );
}

type Details = {
  name: string;
  type?: string;
  mass?: number | null;
  damping?: number;
  gear?: number;
  range?: [number, number];
  ctrlrange?: [number, number];
  visual?: boolean;
};

function resolveDetails(
  structure: ModelStructure,
  kind: string,
  name: string,
): Details | null {
  switch (kind) {
    case "bodies": {
      const body = structure.bodies.find((item) => (item.name || "(unnamed)") === name);
      return body ? { name, mass: body.mass } : { name };
    }
    case "joints": {
      const joint = structure.joints.find((item) => (item.name || "(unnamed)") === name);
      return joint
        ? { name, type: joint.type, range: joint.range, damping: joint.damping }
        : { name };
    }
    case "geoms": {
      const geom = structure.geoms.find((item) => (item.name || "(unnamed)") === name);
      return geom ? { name, type: geom.type, visual: geom.visual } : { name };
    }
    case "actuators": {
      const actuator = structure.actuators.find((item) => (item.name || "(unnamed)") === name);
      return actuator
        ? { name, ctrlrange: actuator.ctrlrange, gear: actuator.gear }
        : { name };
    }
    default:
      return { name };
  }
}

function EditableNumber(props: {
  label: string;
  testId: string;
  value: number | null;
  disabled?: boolean;
  onCommit: (value: number) => void;
}) {
  return (
    <div>
      <dt>{props.label}</dt>
      <dd>
        {props.value === null ? (
          <span data-testid={props.testId}>—</span>
        ) : (
          <NumericInput
            label={props.label}
            data-testid={props.testId}
            defaultValue={props.value}
            key={`${props.testId}-${props.value}`}
            disabled={props.disabled}
            onBlur={(event) => {
              const next = Number(event.target.value);
              if (!Number.isFinite(next) || next === props.value) {
                return;
              }
              props.onCommit(next);
            }}
            onKeyDown={(event) => {
              if (event.key === "Enter") {
                (event.target as HTMLInputElement).blur();
              }
            }}
          />
        )}
      </dd>
    </div>
  );
}
