import { useT } from "../i18n";
import type { RunMetrics } from "./types";

type Props = {
  data?: RunMetrics["resources"];
  stale: boolean;
  active: boolean;
};

function gib(value: number | null | undefined, units: number) {
  return value == null ? "—" : (value / units).toFixed(1);
}

export function SystemResources({ data, stale, active }: Props) {
  const t = useT();
  const { cpu, gpu, memory } = data ?? {};
  const devices = gpu?.devices ?? [];
  const total = memory?.total_kib;
  const available = memory?.available_kib;
  const used = total && available != null ? Math.max(0, total - available) : null;
  const errors = [gpu?.error, cpu?.error, memory?.error].filter(Boolean);

  return (
    <aside className="ws-panel resources" aria-label={t("System resources")}>
      <h2>{t("System resources")}</h2>
      <p className="ws-muted">{t("Host totals · all processes")}</p>
      {(stale || !active) && <p className="resource-note">{t("Last reported sample")}</p>}
      <section className="resource-card" data-tone="mint">
        <h3>GPU</h3>
        {!devices.length && <strong>—</strong>}
        {devices.map((device, i) => (
          <div key={device.index ?? i}>
            <div className="resource-value">
              <strong>{device.utilization_pct == null ? "—" : device.utilization_pct + "%"}</strong>
              {device.temperature_c != null && <span>{device.temperature_c} °C</span>}
            </div>
            {device.utilization_pct != null && <progress aria-label={device.name || "GPU"} max={100} value={device.utilization_pct} />}
            <p>{device.name || "GPU " + (device.index ?? i)}</p>
            <p>{t("VRAM")} · {gib(device.memory_used_mib, 1024)} / {gib(device.memory_total_mib, 1024)} GiB</p>
          </div>
        ))}
      </section>
      <section className="resource-card" data-tone="blue">
        <h3>CPU</h3>
        <div className="resource-value">
          <strong>{cpu?.load1?.toFixed(2) ?? "—"}</strong>
          <span>{t("{0} logical cores", cpu?.cores ?? "—")}</span>
        </div>
        <p>{t("1 min load average")}</p>
        <p>{t("5 / 15 min")} · {cpu?.load5?.toFixed(2) ?? "—"} / {cpu?.load15?.toFixed(2) ?? "—"}</p>
      </section>
      <section className="resource-card" data-tone="violet">
        <h3>{t("Memory")}</h3>
        <div className="resource-value">
          <strong>{gib(used, 1024 ** 2)}</strong>
          <span>/ {gib(total, 1024 ** 2)} GiB</span>
        </div>
        {used != null && total != null && total > 0 && <progress aria-label={t("Memory")} max={total} value={used} />}
        <p>{t("Available")} · {gib(available, 1024 ** 2)} GiB</p>
      </section>
      {errors.length > 0 && <details><summary>{t("Diagnostics")}</summary>{errors.join(" · ")}</details>}
    </aside>
  );
}
