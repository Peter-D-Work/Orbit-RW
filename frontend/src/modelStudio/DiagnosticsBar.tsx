import { useT } from "../i18n";
import type { Diagnostic } from "./types";

type DiagnosticsBarProps = {
  diagnostics: Diagnostic[];
};

export function DiagnosticsBar(props: DiagnosticsBarProps) {
  const t = useT();
  return (
    <section className="ms-diagnostics" data-testid="model-diagnostics">
      <h2>{t("Diagnostics")}</h2>
      {props.diagnostics.length === 0 ? (
        <p className="ms-muted">{t("No diagnostics.")}</p>
      ) : (
        <ul>
          {props.diagnostics.map((item, index) => (
            <li key={`${item.code}-${item.target}-${index}`} data-level={item.level}>
              <strong>{item.level}</strong> [{item.code}] {item.message}
              {item.target ? ` @ ${item.target}` : ""}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
