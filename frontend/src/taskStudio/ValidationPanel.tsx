import { Badge, Button, CheckRow, Feedback } from "../design";
import type { ModelOption, SmokeReport, ValidationReport } from "./types";

type Props = {
  models: ModelOption[];
  modelRevisionId: string;
  onModelChange: (revisionId: string) => void;
  validation: ValidationReport | null;
  smoke: SmokeReport | null;
  busy: boolean;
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
  onValidate,
  onSmoke,
}: Props) {
  return (
    <section className="ws-panel task-validation" aria-label="Validation and smoke" data-testid="task-validation">
      <h2>Validate &amp; Smoke</h2>
      <p className="ws-muted">
        Bind a ModelRevision for joint/sensor autocomplete, static dimension checks, and a short CPU
        smoke probe. Scene ground and gravity stay on Scene Studio.
      </p>

      <label className="task-field">
        <span>Model revision</span>
        <select
          name="model_revision_id"
          aria-label="Model revision"
          value={modelRevisionId}
          onChange={(event) => onModelChange(event.target.value)}
        >
          <option value="">Select model revision…</option>
          {models.map((model) => (
            <option key={model.revisionId} value={model.revisionId}>
              {model.modelName} · rev #{model.revisionNumber}
            </option>
          ))}
        </select>
      </label>

      <div className="task-actions">
        <Button type="button" variant="primary" disabled={busy || !modelRevisionId} onClick={onValidate}>
          Run validation
        </Button>
        <Button type="button" disabled={busy || !modelRevisionId} onClick={onSmoke}>
          Run CPU smoke
        </Button>
      </div>

      {busy ? <Feedback kind="loading">Running checks…</Feedback> : null}

      {validation ? (
        <dl className="orbit-stack task-report">
          <CheckRow
            label="Contract"
            ok={validation.status === "valid"}
            result={validation.status === "valid" ? "Valid" : "Invalid"}
          />
          <div className="orbit-check">
            <dt>Observation dim</dt>
            <dd>
              <Badge tone="blue">{validation.observation_dim ?? "—"}</Badge>
            </dd>
          </div>
          <div className="orbit-check">
            <dt>Action dim</dt>
            <dd>
              <Badge tone="mint">{validation.action_dim ?? "—"}</Badge>
            </dd>
          </div>
        </dl>
      ) : null}

      {validation && validation.diagnostics.length > 0 ? (
        <ul className="orbit-stack task-diagnostics" aria-label="Diagnostics">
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
            label="CPU smoke"
            ok={smoke.status === "passed"}
            result={smoke.status === "passed" ? `Passed · ${smoke.steps_run} steps` : "Failed"}
          />
          {smoke.sim_time != null ? (
            <div className="orbit-check">
              <dt>Sim time</dt>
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
