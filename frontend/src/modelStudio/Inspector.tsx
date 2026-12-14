import { parseSelectionId } from "./selection";
import type { ModelStructure, SelectionId } from "./types";

type InspectorProps = {
  structure: ModelStructure | null;
  selectedId: SelectionId | null;
};

export function Inspector(props: InspectorProps) {
  const parsed = parseSelectionId(props.selectedId);
  const details = parsed && props.structure ? resolveDetails(props.structure, parsed.kind, parsed.name) : null;

  return (
    <aside className="ms-inspector" data-testid="model-inspector">
      <h2>Inspector</h2>
      {!details ? (
        <p className="ms-muted">Select a tree or viewport node.</p>
      ) : (
        <dl>
          <div>
            <dt>Name</dt>
            <dd data-testid="inspector-name">{details.name}</dd>
          </div>
          {details.type !== undefined && (
            <div>
              <dt>Type</dt>
              <dd>{details.type}</dd>
            </div>
          )}
          {details.mass !== undefined && (
            <div>
              <dt>Mass</dt>
              <dd>{details.mass === null ? "—" : String(details.mass)}</dd>
            </div>
          )}
          {details.range !== undefined && (
            <div>
              <dt>Range</dt>
              <dd>{details.range.join(", ")}</dd>
            </div>
          )}
          {details.ctrlrange !== undefined && (
            <div>
              <dt>Ctrl range</dt>
              <dd>{details.ctrlrange.join(", ")}</dd>
            </div>
          )}
          {details.visual !== undefined && (
            <div>
              <dt>Visual</dt>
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
      return joint ? { name, type: joint.type, range: joint.range } : { name };
    }
    case "geoms": {
      const geom = structure.geoms.find((item) => (item.name || "(unnamed)") === name);
      return geom ? { name, type: geom.type, visual: geom.visual } : { name };
    }
    case "actuators": {
      const actuator = structure.actuators.find((item) => (item.name || "(unnamed)") === name);
      return actuator ? { name, ctrlrange: actuator.ctrlrange } : { name };
    }
    default:
      return { name };
  }
}
