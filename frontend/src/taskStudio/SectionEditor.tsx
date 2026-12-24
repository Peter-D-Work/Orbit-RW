import { useT } from "../i18n";
import { Button, NumericInput } from "../design";
import { JsonParamInput } from "./JsonParamInput";
import { formatParamValue } from "./paramFormat";
import type { BuiltinComponent, ModelCatalog, TaskComponent, TaskSection } from "./types";

type Props = {
  section: TaskSection;
  items: TaskComponent[];
  catalog: BuiltinComponent[];
  modelCatalog: ModelCatalog | null;
  onChange: (items: TaskComponent[]) => void;
};

const REF_KIND_TO_CATALOG: Record<string, keyof ModelCatalog> = {
  body: "bodies",
  joint: "joints",
  sensor: "sensors",
  actuator: "actuators",
  geom: "geoms",
  site: "sites",
};

function suggestionsFor(
  refKind: string | undefined,
  modelCatalog: ModelCatalog | null,
  allowStar: boolean,
): string[] {
  if (!modelCatalog || !refKind) {
    return allowStar ? ["*"] : [];
  }
  const key = REF_KIND_TO_CATALOG[refKind];
  const names = key ? modelCatalog[key] : [];
  return allowStar ? ["*", ...names] : names;
}

export function SectionEditor({ section, items, catalog, modelCatalog, onChange }: Props) {
  const t = useT();
  const addable = catalog.filter((item) => item.section === section);

  function updateAt(index: number, next: TaskComponent) {
    onChange(items.map((item, i) => (i === index ? next : item)));
  }

  function move(index: number, delta: number) {
    const target = index + delta;
    if (target < 0 || target >= items.length) return;
    const copy = [...items];
    const [row] = copy.splice(index, 1);
    copy.splice(target, 0, row!);
    onChange(copy);
  }

  function addComponent(componentType: string) {
    const meta = addable.find((item) => item.component_type === componentType);
    if (!meta) return;
    const params: Record<string, unknown> = {};
    for (const [key, spec] of Object.entries(meta.params_schema)) {
      if (spec.default !== undefined && spec.default !== null) {
        params[key] = spec.default;
      }
    }
    onChange([
      ...items,
      {
        name: `${meta.component_type}_${items.length + 1}`,
        component_type: meta.component_type,
        params,
        weight: section === "rewards" ? 1 : null,
        enabled: true,
      },
    ]);
  }

  return (
    <section id={section} className="ws-panel task-section" aria-label={t("{0} section", t(section))} data-section={section}>
      <header className="task-section-head">
        <h2>{t(section)}</h2>
        <label className="task-add">
          <span className="ws-muted">{t("Add")}</span>
          <select
            aria-label={t("Add {0} component", t(section))}
            defaultValue=""
            onChange={(event) => {
              if (event.target.value) {
                addComponent(event.target.value);
                event.target.value = "";
              }
            }}
          >
            <option value="" disabled>
              {t("component…")}
            </option>
            {addable.map((item) => (
              <option key={item.component_type} value={item.component_type}>
                {item.component_type}
              </option>
            ))}
          </select>
        </label>
      </header>

      {items.length === 0 ? <p className="ws-muted">{t("No components in this section.")}</p> : null}

      <ul className="orbit-stack task-component-list">
        {items.map((item, index) => {
          const meta = addable.find((entry) => entry.component_type === item.component_type);
          return (
            <li key={index} className="task-component" data-enabled={item.enabled}>
              <div className="task-component-bar">
                <label className="task-check">
                  <input
                    type="checkbox"
                    name="component.enabled"
                    checked={item.enabled}
                    aria-label={t("Enable {0}", item.name)}
                    onChange={(event) => updateAt(index, { ...item, enabled: event.target.checked })}
                  />
                  <span>{t("On")}</span>
                </label>
                <input
                  className="orbit-number"
                  name="component.name"
                  aria-label={t("{0} component name", t(section))}
                  value={item.name}
                  onChange={(event) => updateAt(index, { ...item, name: event.target.value })}
                />
                <code>{item.component_type}</code>
                <div className="task-order">
                  <Button type="button" aria-label={t("Move {0} up", item.name)} disabled={index === 0} onClick={() => move(index, -1)}>
                    ↑
                  </Button>
                  <Button type="button" aria-label={t("Move {0} down", item.name)} disabled={index === items.length - 1} onClick={() => move(index, 1)}>
                    ↓
                  </Button>
                  <Button
                    type="button"
                    aria-label={t("Remove {0}", item.name)}
                    onClick={() => onChange(items.filter((_, i) => i !== index))}
                  >
                    {t("Remove")}
                  </Button>
                </div>
              </div>

              {section === "rewards" ? (
                <label className="task-field">
                  <span>{t("Weight")}</span>
                  <NumericInput
                    label={t("{0} weight", item.name)}
                    name="rewards.weight"
                    value={item.weight ?? 0}
                    onChange={(event) =>
                      updateAt(index, { ...item, weight: Number(event.target.value) })
                    }
                  />
                </label>
              ) : null}

              {meta
                ? Object.entries(meta.params_schema).map(([key, spec]) => {
                    const refKind = meta.ref_params[key];
                    const listId = `${section}-${index}-${key}-suggest`;
                    const value = item.params[key];
                    const isList = spec.type === "string_list" || spec.type === "float_list";
                    const display = formatParamValue(value, spec.type);
                    return (
                      <label key={key} className="task-field">
                        <span>
                          {key}
                          {spec.unit ? ` (${spec.unit})` : ""}
                        </span>
                        {spec.type === "json" ? (
                          <JsonParamInput
                            name={`params.${key}`}
                            ariaLabel={`${item.name} ${key}`}
                            value={value}
                            list={refKind ? listId : undefined}
                            onCommit={(next) =>
                              updateAt(index, { ...item, params: { ...item.params, [key]: next } })
                            }
                          />
                        ) : (
                          <input
                            className="orbit-number"
                            name={`params.${key}`}
                            list={refKind ? listId : undefined}
                            aria-label={`${item.name} ${key}`}
                            value={display}
                            onChange={(event) => {
                              const raw = event.target.value;
                              let next: unknown = raw;
                              if (spec.type === "float") next = raw === "" ? "" : Number(raw);
                              if (spec.type === "int") next = raw === "" ? "" : Number.parseInt(raw, 10);
                              if (spec.type === "bool") next = raw === "true";
                              if (isList) {
                                next = raw
                                  .split(",")
                                  .map((part) => part.trim())
                                  .filter(Boolean)
                                  .map((part) => (spec.type === "float_list" ? Number(part) : part));
                              }
                              updateAt(index, {
                                ...item,
                                params: { ...item.params, [key]: next },
                              });
                            }}
                          />
                        )}
                        {refKind ? (
                          <datalist id={listId}>
                            {suggestionsFor(refKind, modelCatalog, spec.allow_star).map((name) => (
                              <option key={name} value={name} />
                            ))}
                          </datalist>
                        ) : null}
                      </label>
                    );
                  })
                : null}
            </li>
          );
        })}
      </ul>
    </section>
  );
}
