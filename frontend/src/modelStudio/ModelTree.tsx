import { Button } from "../design";
import type { SelectionId, TreeKind, TreeNode } from "./types";

const KIND_LABELS: Record<TreeKind, string> = {
  bodies: "Bodies",
  joints: "Joints",
  geoms: "Geoms",
  sites: "Sites",
  actuators: "Actuators",
  sensors: "Sensors",
  tendons: "Tendons",
};

type ModelTreeProps = {
  nodes: TreeNode[];
  selectedId: SelectionId | null;
  hiddenNames: ReadonlySet<string>;
  onSelect: (id: SelectionId) => void;
  onToggleHidden: (name: string) => void;
};

export function ModelTree(props: ModelTreeProps) {
  const grouped = groupNodes(props.nodes);
  return (
    <div className="ms-tree" data-testid="model-tree">
      {grouped.map(([kind, items]) => (
        <section key={kind} className="ms-tree-section">
          <h3>{KIND_LABELS[kind]}</h3>
          <ul>
            {items.map((node) => {
              const selected = props.selectedId === node.id;
              const hidden = props.hiddenNames.has(node.name);
              return (
                <li key={node.id} className={selected ? "selected" : undefined}>
                  <Button type="button" className="ms-tree-item" onClick={() => props.onSelect(node.id)}>
                    {node.label}
                  </Button>
                  {(node.kind === "geoms" || node.kind === "bodies") && (
                    <Button
                      type="button"
                      className="ms-tree-hide"
                      aria-label={hidden ? `Show ${node.name}` : `Hide ${node.name}`}
                      onClick={() => props.onToggleHidden(node.name)}
                    >
                      {hidden ? "Show" : "Hide"}
                    </Button>
                  )}
                </li>
              );
            })}
          </ul>
        </section>
      ))}
    </div>
  );
}

function groupNodes(nodes: TreeNode[]): Array<[TreeKind, TreeNode[]]> {
  const order: TreeKind[] = [
    "bodies",
    "joints",
    "geoms",
    "sites",
    "actuators",
    "sensors",
    "tendons",
  ];
  return order
    .map((kind) => [kind, nodes.filter((n) => n.kind === kind)] as [TreeKind, TreeNode[]])
    .filter(([, items]) => items.length > 0);
}
