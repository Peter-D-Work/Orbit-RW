import { useT, type Message } from "../i18n";
import { Button } from "../design";
import type { SelectionId, TreeKind, TreeNode } from "./types";

const KIND_LABELS: Record<TreeKind, Message> = {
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
  const t = useT();
  const grouped = groupNodes(props.nodes);
  return (
    <div className="ms-tree" data-testid="model-tree">
      <h2>{t("Structure")}</h2>
      {grouped.map(([kind, items]) => (
        <details open key={kind} className="ms-tree-section">
          <summary>{t(KIND_LABELS[kind])}<span>{items.length}</span></summary>
          <ul>
            {items.map((node) => {
              const selected = props.selectedId === node.id;
              const hidden = props.hiddenNames.has(node.name);
              return (
                <li key={node.id} className={selected ? "selected" : undefined}>
                  <Button type="button" className="ms-tree-item" aria-pressed={selected} onClick={() => props.onSelect(node.id)}>
                    {node.label}
                  </Button>
                  {(node.kind === "geoms" || node.kind === "bodies") && (
                    <Button
                      type="button"
                      className="ms-tree-hide"
                      title={hidden ? t("Show") : t("Hide")}
                      data-hidden={hidden}
                      aria-label={hidden ? t("Show {0}", node.name) : t("Hide {0}", node.name)}
                      onClick={() => props.onToggleHidden(node.name)}
                    >
                      <svg viewBox="0 0 24 24" width="17" height="17" stroke="currentColor" strokeWidth="1.8" fill="none" aria-hidden="true">
                        <path d="M2 12Q12 -3 22 12Q12 27 2 12Z" />
                        {hidden ? <path d="M3 3l18 18" /> : <circle cx="12" cy="12" r="3" />}
                      </svg>
                    </Button>
                  )}
                </li>
              );
            })}
          </ul>
        </details>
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
