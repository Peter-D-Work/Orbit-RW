import { useEffect, useState } from "react";
import { useT } from "../i18n";
import { NumericInput } from "../design";
import { parseSelectionId } from "./selection";
import type { UnsavedInspectorEdit } from "./revisionSync";
import type { ModelStructure, SelectionId } from "./types";
import type { OverrideDraft } from "./undoStack";

type InspectorProps = {
  structure: ModelStructure | null;
  selectedId: SelectionId | null;
  disabled?: boolean;
  conflictActive?: boolean;
  draftResetToken?: number;
  onDirtyChange?: (edits: UnsavedInspectorEdit[]) => void;
  onOverride?: (draft: OverrideDraft) => void;
};

export function Inspector(props: InspectorProps) {
  const t = useT();
  const parsed = parseSelectionId(props.selectedId);
  const details = parsed && props.structure ? resolveDetails(props.structure, parsed.kind, parsed.name) : null;
  const [dirtyMap, setDirtyMap] = useState<Record<string, UnsavedInspectorEdit>>({});

  useEffect(() => {
    setDirtyMap({});
  }, [props.selectedId, props.draftResetToken]);

  useEffect(() => {
    props.onDirtyChange?.(Object.values(dirtyMap));
  }, [dirtyMap, props.onDirtyChange]);

  function setFieldDirty(fieldKey: string, edit: UnsavedInspectorEdit | null) {
    setDirtyMap((prev) => {
      if (edit === null) {
        if (!(fieldKey in prev)) return prev;
        const next = { ...prev };
        delete next[fieldKey];
        return next;
      }
      const existing = prev[fieldKey];
      if (
        existing &&
        existing.draftValue === edit.draftValue &&
        existing.currentValue === edit.currentValue
      ) {
        return prev;
      }
      return { ...prev, [fieldKey]: edit };
    });
  }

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
              targetType="body"
              targetName={details.name}
              attribute="mass"
              value={details.mass}
              disabled={props.disabled || details.mass === null}
              conflictActive={props.conflictActive}
              draftResetToken={props.draftResetToken}
              onDirty={(edit) => setFieldDirty(`body:${details.name}:mass`, edit)}
              onCommit={(value) => {
                setFieldDirty(`body:${details.name}:mass`, null);
                props.onOverride?.({
                  target_type: "body",
                  target_name: details.name,
                  attribute: "mass",
                  value,
                });
              }}
            />
          )}
          {details.damping !== undefined && (
            <EditableNumber
              label={t("Damping")}
              testId="inspector-damping"
              targetType="joint"
              targetName={details.name}
              attribute="damping"
              value={details.damping}
              disabled={props.disabled}
              conflictActive={props.conflictActive}
              draftResetToken={props.draftResetToken}
              onDirty={(edit) => setFieldDirty(`joint:${details.name}:damping`, edit)}
              onCommit={(value) => {
                setFieldDirty(`joint:${details.name}:damping`, null);
                props.onOverride?.({
                  target_type: "joint",
                  target_name: details.name,
                  attribute: "damping",
                  value,
                });
              }}
            />
          )}
          {details.gear !== undefined && (
            <EditableNumber
              label={t("Gear")}
              testId="inspector-gear"
              targetType="actuator"
              targetName={details.name}
              attribute="gear"
              value={details.gear}
              disabled={props.disabled}
              conflictActive={props.conflictActive}
              draftResetToken={props.draftResetToken}
              onDirty={(edit) => setFieldDirty(`actuator:${details.name}:gear`, edit)}
              onCommit={(value) => {
                setFieldDirty(`actuator:${details.name}:gear`, null);
                props.onOverride?.({
                  target_type: "actuator",
                  target_name: details.name,
                  attribute: "gear",
                  value,
                });
              }}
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
  targetType: OverrideDraft["target_type"];
  targetName: string;
  attribute: string;
  value: number | null;
  disabled?: boolean;
  conflictActive?: boolean;
  draftResetToken?: number;
  onDirty: (edit: UnsavedInspectorEdit | null) => void;
  onCommit: (value: number) => void;
}) {
  const [inputValue, setInputValue] = useState(() => (props.value === null ? "" : String(props.value)));

  useEffect(() => {
    if (props.conflictActive) {
      return;
    }
    setInputValue(props.value === null ? "" : String(props.value));
    props.onDirty(null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [props.value, props.targetName, props.attribute, props.draftResetToken]);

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
            value={inputValue}
            disabled={props.disabled}
            onChange={(event) => {
              const raw = event.target.value;
              setInputValue(raw);
              const parsed = Number(raw);
              const isChanged =
                raw.trim() !== String(props.value) &&
                (raw.trim() === "" || !Number.isFinite(parsed) || parsed !== props.value);
              props.onDirty(
                isChanged
                  ? {
                      target_type: props.targetType,
                      target_name: props.targetName,
                      attribute: props.attribute,
                      currentValue: props.value!,
                      draftValue: raw,
                    }
                  : null,
              );
            }}
            onBlur={(event) => {
              if (props.conflictActive) {
                return;
              }
              const next = Number(event.target.value);
              if (!Number.isFinite(next) || next === props.value) {
                return;
              }
              props.onCommit(next);
            }}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !props.conflictActive) {
                (event.target as HTMLInputElement).blur();
              }
            }}
          />
        )}
      </dd>
    </div>
  );
}
