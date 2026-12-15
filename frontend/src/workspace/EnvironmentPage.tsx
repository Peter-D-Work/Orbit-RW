import { useCallback, useEffect, useState } from "react";
import { Badge, Button, CheckRow, Feedback } from "../design";
import type { ApiError } from "./api";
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

function packageResult(item: { available: boolean; version: string | null; error: string | null }): string {
  if (item.available) {
    return item.version ? `Available · ${item.version}` : "Available";
  }
  return item.error || "Unavailable";
}

export function EnvironmentPage({ serviceLabel }: Props) {
  const [report, setReport] = useState<EnvironmentReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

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
    <main className="ws-shell">
      <header className="ws-header">
        <div>
          <h1>Environment</h1>
          <p>
            {serviceLabel} · Machine diagnostics
          </p>
        </div>
        <div className="ws-actions">
          <Button type="button" variant="primary" disabled={busy} onClick={() => void refresh()}>
            {busy ? "Checking…" : "Re-check"}
          </Button>
          <a href="/">Back to projects</a>
        </div>
      </header>

      {error ? <Feedback kind="error">{error}</Feedback> : null}
      {!error && !report ? <Feedback kind="loading">Running environment checks…</Feedback> : null}

      {report ? (
        <>
          <section className="ws-panel" aria-label="Capability summary">
            <h2>Capability</h2>
            <p className="ws-muted">
              CPU workspace and GPU training are reported separately. A failed GPU check does not block projects,
              models, or CPU simulation.
            </p>
            <ul className="orbit-stack">
              <li>
                <Badge tone={report.cpu_workspace_available ? "lime" : "yellow"}>
                  CPU workspace {report.cpu_workspace_available ? "available" : "unavailable"}
                </Badge>
              </li>
              <li>
                <Badge tone={report.gpu_training_available ? "lime" : "yellow"}>
                  GPU training {report.gpu_training_available ? "available" : "unavailable"}
                </Badge>
              </li>
              <li>
                <Badge tone={report.active_compute_tasks > 0 ? "blue" : "neutral"}>
                  Active compute tasks · {report.active_compute_tasks}
                </Badge>
              </li>
            </ul>
            <p className="ws-muted">
              Checked at <code>{report.checked_at}</code>
              {report.overall_ok ? "" : " · overall_ok=false (does not disable the workbench)"}
            </p>
          </section>

          <section className="ws-panel" aria-label="Platform and host">
            <h2>Platform & host</h2>
            <dl className="orbit-stack">
              <CheckRow
                label="Host OS"
                ok={report.platform.is_linux}
                result={
                  report.platform.is_wsl
                    ? `WSL / ${report.platform.system} ${report.platform.release}`
                    : `${report.platform.system} ${report.platform.release}`
                }
              />
              <CheckRow
                label="Backend Python"
                ok={report.backend_python.version.startsWith("3.12")}
                result={report.backend_python.version}
              />
              <CheckRow
                label="CPU cores"
                ok={Boolean(report.host.cpu_count)}
                result={report.host.cpu_count != null ? String(report.host.cpu_count) : "Unknown"}
              />
              <CheckRow
                label="Memory"
                ok={!report.host.memory.error && report.host.memory.available_kib != null}
                result={
                  report.host.memory.error
                    || `Available ${kibToGib(report.host.memory.available_kib)} / ${kibToGib(report.host.memory.total_kib)}`
                }
              />
              <CheckRow
                label="Disk"
                ok={!report.host.disk.error && report.host.disk.free_bytes != null}
                result={
                  report.host.disk.error
                    || `Free ${bytesToGib(report.host.disk.free_bytes)} at ${report.host.disk.path}`
                }
              />
            </dl>
          </section>

          <section className="ws-panel" aria-label="Simulation stacks">
            <h2>Simulation stacks</h2>
            <dl className="orbit-stack">
              <CheckRow
                label="MuJoCo CPU"
                ok={report.mujoco_cpu.ok}
                result={
                  report.mujoco_cpu.ok
                    ? `${report.mujoco_cpu.version ?? "ok"} · ${report.mujoco_cpu.source}`
                    : report.mujoco_cpu.error || "Unavailable"
                }
              />
              <CheckRow
                label="torch"
                ok={report.packages.torch.available}
                result={packageResult(report.packages.torch)}
              />
              <CheckRow
                label="warp"
                ok={report.packages.warp.available}
                result={packageResult(report.packages.warp)}
              />
              <CheckRow
                label="mjlab"
                ok={report.packages.mjlab.available}
                result={packageResult(report.packages.mjlab)}
              />
              <CheckRow
                label="CUDA"
                ok={report.cuda.available}
                result={
                  report.cuda.available
                    ? `${report.cuda.device_count} device(s)`
                    : report.cuda.error || "Unavailable"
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

          <section className="ws-panel" aria-label="Graphics">
            <h2>Graphics</h2>
            <dl className="orbit-stack">
              <CheckRow
                label="Recommended mode"
                ok={report.graphics.recommended_mode !== "unavailable"}
                result={report.graphics.error || report.graphics.recommended_mode}
              />
              <CheckRow
                label="Active mode"
                ok={report.graphics.active_mode !== "unavailable"}
                result={report.graphics.active_mode}
              />
            </dl>
            {report.engine_check.error ? (
              <Feedback kind="error">
                Engine check: {report.engine_check.timed_out ? "timed out — " : ""}
                {report.engine_check.error}
              </Feedback>
            ) : null}
          </section>
        </>
      ) : null}
    </main>
  );
}
