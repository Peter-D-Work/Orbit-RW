import { useT } from "../i18n";
import { Badge, Button, CheckRow, Feedback } from "../design";
import type { ModelOption, SmokeReport, ValidationReport } from "./types";

type Props = {
  models: ModelOption[];
  modelRevisionId: string;
  onModelChange: (revisionId: string) => void;
  validation: ValidationReport | null;
  smoke: SmokeReport | null;
  busy: boolean;
  saving: boolean;
  onValidate: () => void;
  onSmoke: () => void;
};

export function ValidationPanel({
  models,
  modelRevisionId,
  onModelChange,
  validation,
  smoke,
  busy,
  saving,
  onValidate,
  onSmoke,
}: Props) {
  const t = useT();
  return (
    <section className="ws-panel task-validation" aria-label={t("Validation and smoke")} data-testid="task-validation">
      <h2>{t("Validate & Smoke")}</h2>
      <p className="ws-muted">
        {t("Each check saves a new task revision first.")}
      </p>

      <label className="task-field">
        <span>{t("Model revision")}</span>
        <select
          name="model_revision_id"
          aria-label={t("Model revision")}
          disabled={saving || busy}
          value={modelRevisionId}
          onChange={(event) => onModelChange(event.target.value)}
        >
          <option value="">{t("Select model revision…")}</option>
          {models.map((model) => (
            <option key={model.revisionId} value={model.revisionId}>
              {model.modelName} {t("· rev #")}{model.revisionNumber}
            </option>
          ))}
        </select>
      </label>

      {!models.length && <Feedback kind="empty">{t("Import a model to run checks.")}</Feedback>}
      <div className="task-actions">
        <Button type="button" disabled={saving || busy || !modelRevisionId} onClick={onValidate}>
          {t("Run validation")}
        </Button>
        <Button type="button" disabled={saving || busy || !modelRevisionId} onClick={onSmoke}>
          {t("Run CPU smoke")}
        </Button>
      </div>

      {busy ? <Feedback kind="loading">{t("Running checks…")}</Feedback> : null}

      {validation ? (
        <dl className="orbit-stack task-report">
          <CheckRow
            label={t("Contract")}
            ok={validation.status === "valid"}
            result={validation.status === "valid" ? t("Valid") : t("Invalid")}
          />
          <div className="orbit-check">
            <dt>{t("Observation dim")}</dt>
            <dd>
              <Badge tone="blue">{validation.observation_dim ?? "—"}</Badge>
            </dd>
          </div>
          <div className="orbit-check">
            <dt>{t("Action dim")}</dt>
            <dd>
              <Badge tone="mint">{validation.action_dim ?? "—"}</Badge>
            </dd>
          </div>
          {(validation.observation_contracts ?? []).length > 0 ? (
            <div className="orbit-check">
              <dt>{t("Policy observation dims")}</dt>
              <dd>
                {(validation.observation_contracts ?? []).map((contract) => (
                  <Badge key={String(contract.contract_id)} tone="blue">
                    {String(contract.role)} {String(contract.dimension ?? "—")}
                  </Badge>
                ))}
              </dd>
            </div>
          ) : null}
        </dl>
      ) : null}

      {validation && validation.diagnostics.length > 0 ? (
        <ul className="orbit-stack task-diagnostics" aria-label={t("Diagnostics")}>
          {validation.diagnostics.map((item, index) => (
            <li key={`${item.code}-${index}`}>
              <Badge tone={item.level === "ERROR" ? "yellow" : "neutral"}>
                {item.level} {item.code}
              </Badge>{" "}
              {item.message}
              <div className="ws-muted">{item.target}</div>
            </li>
          ))}
        </ul>
      ) : null}

      {smoke ? (
        <dl className="orbit-stack task-report">
          <CheckRow
            label={t("CPU smoke")}
            ok={smoke.status === "passed"}
            result={smoke.status === "passed" ? t("Passed · {0} steps", smoke.steps_run) : t("Failed")}
          />
          {smoke.sim_time != null ? (
            <div className="orbit-check">
              <dt>{t("Sim time")}</dt>
              <dd>
                <Badge tone="lime">{smoke.sim_time.toFixed(4)} s</Badge>
              </dd>
            </div>
          ) : null}
          {smoke.error ? <Feedback kind="error">{smoke.error}</Feedback> : null}
        </dl>
      ) : null}
    </section>
  );
}
