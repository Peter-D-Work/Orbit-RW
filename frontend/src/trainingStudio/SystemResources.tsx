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

const hardware = {
  gpu: "M2 5h20v13H2ZM6 18v2h10v-2M13 11.5a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0M17 9h1m-1 5h1",
  cpu: "M5 5h14v14H5ZM9 9h6v6H9ZM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3M19 9h3m-3 6h3",
  memory: "M2 6h20v12H2ZM2 15h20M6 9v3m4-3v3m4-3v3m4-3v3M7 18v2m10-2v2",
};

function ResourceIcon({name}: {name: keyof typeof hardware}) {
  return <svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="var(--tone)" strokeWidth="1.7" strokeLinejoin="round" strokeLinecap="round">
    <path d={hardware[name]} />
  </svg>;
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
      <h2 title={t("Host totals · all processes")}>{t("System resources")}</h2>
      {(stale || !active) && <p className="resource-note">{t("Last reported sample")}</p>}
      <section className="resource-card" data-tone="mint">
        <h3><ResourceIcon name="gpu"/>GPU</h3>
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
        <h3><ResourceIcon name="cpu"/>CPU</h3>
        <div className="resource-value">
          <strong>{cpu?.load1?.toFixed(2) ?? "—"}</strong>
          <span>{t("{0} logical cores", cpu?.cores ?? "—")}</span>
        </div>
        <p>{t("1 min load average")}</p>
        <p>{t("5 / 15 min")} · {cpu?.load5?.toFixed(2) ?? "—"} / {cpu?.load15?.toFixed(2) ?? "—"}</p>
      </section>
      <section className="resource-card" data-tone="violet">
        <h3><ResourceIcon name="memory"/>{t("Memory")}</h3>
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
