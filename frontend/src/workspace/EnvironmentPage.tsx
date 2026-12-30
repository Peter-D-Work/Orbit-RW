import { useT } from "../i18n";
import { useCallback, useEffect, useState } from "react";
import { ActionLabel, Badge, Button, CheckRow, Feedback } from "../design";
import type { ApiError } from "./api";
import { CloudPanel } from "./CloudPanel";
import { getEnvironmentReport, type EnvironmentReport } from "./environmentApi";

type Props = {
  serviceLabel: string;
};

function kibToGib(value: number | null): string {
  if (value == null) {
    return "—";
  }
  return `${(value / (1024 * 1024)).toFixed(1)} GiB`;
}

function bytesToGib(value: number | null): string {
  if (value == null) {
    return "—";
  }
  return `${(value / (1024 ** 3)).toFixed(1)} GiB`;
}

function packageResult(t: ReturnType<typeof useT>, item: { available: boolean; version: string | null; error: string | null }): string {
  if (item.available) {
    return item.version ? t("Available · {0}", item.version) : t("Available");
  }
  return item.error || t("Unavailable");
}

export function EnvironmentPage({ serviceLabel }: Props) {
  const t = useT();
  const [report, setReport] = useState<EnvironmentReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [tab, setTab] = useState<"local" | "cloud">("local");

  const refresh = useCallback(async () => {
    setBusy(true);
    setError(null);
    try {
      setReport(await getEnvironmentReport());
    } catch (err) {
      const apiError = err as ApiError;
      setError(apiError.message || "Failed to load environment diagnostics");
    } finally {
      setBusy(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  return (
    <main className="ws-shell ws-environment">
      <header className="ws-header">
        <div>
          <h1>{t("Environment")}</h1>
          <p>
            {serviceLabel} {t("· Machine diagnostics")} </p>
        </div>
        <div className="ws-actions">
          {tab === "local" ? (
            <Button type="button" variant="primary" disabled={busy} onClick={() => void refresh()}>
              <ActionLabel name={busy ? "Checking…" : "Re-check"} />
            </Button>
          ) : null}
          <a href="/"><ActionLabel name="Back to projects" /></a>
        </div>
      </header>

      <nav className="ws-tabs" role="tablist" aria-label={t("Environment target")}>
        <button
          type="button"
          role="tab"
          className="ws-tab"
          aria-selected={tab === "local"}
          onClick={() => setTab("local")}
        >
          {t("Local host")}
        </button>
        <button
          type="button"
          role="tab"
          className="ws-tab"
          aria-selected={tab === "cloud"}
          onClick={() => setTab("cloud")}
        >
          {t("Cloud instance")}
        </button>
      </nav>

      {tab === "cloud" ? <CloudPanel /> : null}

      {tab === "local" ? (
        <>
      {error ? <Feedback kind="error" request>{error}</Feedback> : null}
      {!error && !report ? <Feedback kind="loading">{t("Running environment checks…")}</Feedback> : null}

      {report ? (
        <>
          <section className="ws-panel" aria-label={t("Capability summary")}>
            <h2>{t("Capability")}</h2>
            <p className="ws-muted">
              {t("CPU workspace and GPU training are reported separately. A failed GPU check does not block projects, models, or CPU simulation.")}
            </p>
            <ul className="orbit-stack">
              <li>
                <Badge tone={report.cpu_workspace_available ? "lime" : "yellow"}>
                  {t("CPU workspace")} {report.cpu_workspace_available ? t("available") : t("unavailable")}
                </Badge>
              </li>
              <li>
                <Badge tone={report.gpu_training_available ? "lime" : "yellow"}>
                  {t("GPU training")} {report.gpu_training_available ? t("available") : t("unavailable")}
                </Badge>
              </li>
              <li>
                <Badge tone={report.active_compute_tasks > 0 ? "blue" : "neutral"}>
                  {t("Active compute tasks ·")} {report.active_compute_tasks}
                </Badge>
              </li>
            </ul>
            <p className="ws-muted">
              {t("Checked at")} <code>{report.checked_at}</code>
              {report.overall_ok ? "" : t(" · overall_ok=false (does not disable the workbench)")}
            </p>
          </section>

          <section className="ws-panel" aria-label={t("Platform and host")}>
            <h2>{t("Platform & host")}</h2>
            <dl className="orbit-stack">
              <CheckRow
                label={t("Host OS")}
                ok={report.platform.is_linux}
                result={
                  report.platform.is_wsl
                    ? `WSL / ${report.platform.system} ${report.platform.release}`
                    : `${report.platform.system} ${report.platform.release}`
                }
              />
              <CheckRow
                label={t("Backend Python")}
                ok={report.backend_python.version.startsWith("3.12")}
                result={report.backend_python.version}
              />
              <CheckRow
                label={t("CPU cores")}
                ok={Boolean(report.host.cpu_count)}
                result={report.host.cpu_count != null ? String(report.host.cpu_count) : t("Unknown")}
              />
              <CheckRow
                label={t("Memory")}
                ok={!report.host.memory.error && report.host.memory.available_kib != null}
                result={
                  report.host.memory.error
                    || t("Available {0} / {1}", kibToGib(report.host.memory.available_kib), kibToGib(report.host.memory.total_kib))
                }
              />
              <CheckRow
                label={t("Disk")}
                ok={!report.host.disk.error && report.host.disk.free_bytes != null}
                result={
                  report.host.disk.error
                    || t("Free {0} at {1}", bytesToGib(report.host.disk.free_bytes), report.host.disk.path)
                }
              />
            </dl>
          </section>

          <section className="ws-panel" aria-label={t("Simulation stacks")}>
            <h2>{t("Simulation stacks")}</h2>
            <dl className="orbit-stack">
              <CheckRow
                label="MuJoCo CPU"
                ok={report.mujoco_cpu.ok}
                result={
                  report.mujoco_cpu.ok
                    ? `${report.mujoco_cpu.version ?? "ok"} · ${report.mujoco_cpu.source}`
                    : report.mujoco_cpu.error || t("Unavailable")
                }
              />
              <CheckRow
                label="torch"
                ok={report.packages.torch.available}
                result={packageResult(t, report.packages.torch)}
              />
              <CheckRow
                label="warp"
                ok={report.packages.warp.available}
                result={packageResult(t, report.packages.warp)}
              />
              <CheckRow
                label="mjlab"
                ok={report.packages.mjlab.available}
                result={packageResult(t, report.packages.mjlab)}
              />
              <CheckRow
                label="CUDA"
                ok={report.cuda.available}
                result={
                  report.cuda.available
                    ? t("{0} device(s)", report.cuda.device_count)
                    : report.cuda.error || t("Unavailable")
                }
              />
            </dl>
            {report.cuda.devices.length > 0 ? (
              <ul className="orbit-stack">
                {report.cuda.devices.map((device) => (
                  <li key={device.index}>
                    <code>
                      GPU {device.index}: {device.name} · {device.total_vram_mib} MiB
                    </code>
                  </li>
                ))}
              </ul>
            ) : null}
          </section>

          <section className="ws-panel" aria-label={t("Graphics")}>
            <h2>{t("Graphics")}</h2>
            <dl className="orbit-stack">
              <CheckRow
                label={t("Recommended mode")}
                ok={report.graphics.recommended_mode !== "unavailable"}
                result={report.graphics.error || report.graphics.recommended_mode}
              />
              <CheckRow
                label={t("Active mode")}
                ok={report.graphics.active_mode !== "unavailable"}
                result={report.graphics.active_mode}
              />
            </dl>
            {report.engine_check.error ? (
              <Feedback kind="error">
                {t("Engine check:")} {report.engine_check.timed_out ? t("timed out — ") : ""}
                {report.engine_check.error}
              </Feedback>
            ) : null}
          </section>
        </>
      ) : null}
        </>
      ) : null}
    </main>
  );
}
