import { useId, useMemo, useState } from "react";
import { useT } from "../i18n";
import type { MetricPoint } from "./types";

const measures = [
  ["reward", "Reward", "blue"],
  ["episode_length", "Episode length", "mint"],
  ["fps", "FPS", "yellow"],
] as const;
type Measure = (typeof measures)[number][0];
type Series = { run_id: string; metrics: MetricPoint[] };
const format = new Intl.NumberFormat("en", { maximumSignificantDigits: 5 }).format;
const axisFormat = new Intl.NumberFormat("en", { notation: "compact", maximumSignificantDigits: 4 }).format;

export function pointsFor(rows: MetricPoint[], key: Measure) {
  return rows.flatMap(row => {
    const x = row.iteration;
    const y = row[key];
    return x != null && y != null && Number.isFinite(x) && Number.isFinite(y) ? [{ x, y }] : [];
  }).sort((a, b) => a.x - b.x);
}

export function MetricChart({ primary, comparison, max, running, experimentName }: {
  experimentName: string;
  running: boolean;
  primary: Series;
  comparison?: Series;
  max: number;
}) {
  const t = useT();
  const gradient = useId();
  const [key, setKey] = useState<Measure>("reward");
  const [cursor, setCursor] = useState<number | null>(null);
  const [, label, color] = measures.find(item => item[0] === key)!;
  const series = useMemo(() => [primary, ...(comparison ? [comparison] : [])].map((item, i) => ({
    id: item.run_id, color: i ? "violet" : color, points: pointsFor(item.metrics, key),
  })), [primary, comparison, key, color]);
  // Cursor moves only change the readout and markers, not the full paths.
  const { first, last, xs, high, low, pad, ticks, x, y, lines } = useMemo(() => {
    const all = series.flatMap(item => item.points);
    const xs = [...new Set(all.map(point => point.x))].sort((a,b) => a-b);
    const first = xs[0] ?? 0;
    const last = xs.at(-1) ?? first;
    const low = all.reduce((v, p) => Math.min(v, p.y), all[0]?.y ?? 0);
    const high = all.reduce((v, p) => Math.max(v, p.y), low);
    const pad = (high - low || Math.abs(low) || 1) * 0.08;
    const x = (value: number) => last === first ? 50 : (value - first) / (last - first) * 100;
    const y = (value: number) => (high + pad - value) / (high - low + pad * 2) * 100;
    const ticks = Math.min(4, Math.floor(last - first));
    const lines = series.map(item => ({
      ...item,
      byIteration: new Map(item.points.map(point => [point.x, point.y])),
      path: item.points.map(p => x(p.x) + "," + y(p.y)).join(" "),
    }));
    return { first, last, xs, high, low, pad, ticks, x, y, lines };
  }, [series]);
  const focus = cursor == null || !xs.length ? null : xs.reduce((a,b) => Math.abs(b-cursor) < Math.abs(a-cursor) ? b : a, first);
  const values = lines.map(({ id, color, byIteration, points }) => ({
    id, color, pointX: focus ?? points.at(-1)?.x,
    value: focus == null ? points.at(-1)?.y : byIteration.get(focus),
  }));
  const cursorX = x(focus ?? last);
  const tooltipId = useId();
  const iteration = [...primary.metrics].reverse().find(row => Number.isFinite(row.iteration))?.iteration;

  return <>
    <div className="training-tiles">
      <div>
        {t("Iteration")}
        <strong>{iteration ?? "—"} <small>/ {max}</small></strong>
        <progress max={max} value={iteration ?? 0} aria-label={t("Iteration")} />
      </div>
      {measures.map(([id, title, tone]) => {
        const latest = [...primary.metrics].reverse().find(row => Number.isFinite(row[id]))?.[id];
        return <button key={id} data-tone={tone} type="button" aria-pressed={key === id}
          onClick={() => { setKey(id); setCursor(null); }}>
          {t(title)}<strong>{latest == null ? "—" : format(latest)}</strong>
        </button>;
      })}
    </div>
    <div className="metric-chart">
      <div className="training-line"><h3>{t(label)}</h3><span>{t("Iteration")} →</span></div>
      {!xs.length ? <p className="ws-muted">{t(running ? "Waiting for samples…" : "No samples recorded.")}</p> :
        <div className="plot" tabIndex={0} role="slider" aria-label={t(label)}
          aria-valuemin={first} aria-valuemax={last} aria-valuenow={focus ?? last}
          aria-describedby={focus == null ? undefined : tooltipId}
          aria-valuetext={t("Iteration {0}", focus ?? last) + " · " + values.map(item => item.value == null ? t("No sample") : format(item.value)).join(" / ")}
          onPointerMove={event => {
            const rect = event.currentTarget.getBoundingClientRect();
            setCursor(first + (event.clientX - rect.left) / rect.width * (last-first));
          }}
          onPointerLeave={() => setCursor(null)} onBlur={() => setCursor(null)}
          onKeyDown={event => {
            if (event.key === "Escape") { setCursor(null); return; }
            if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
            event.preventDefault();
            const i = xs.indexOf(focus ?? last);
            setCursor(event.key === "Home" ? first : event.key === "End" ? last :
              xs[Math.max(0, Math.min(xs.length-1, i + (event.key === "ArrowLeft" ? -1 : 1)))]);
          }}>
          {[0,1,2,3,4].map(i => <span key={i} className="y-tick" style={{top: i*25 + "%"}}>
            {axisFormat(high + pad - i * (high - low + pad*2)/4)}
          </span>)}
          {Array.from({length: ticks+1}, (_, i) => {
            const tick = Math.round(first + i * (last-first) / (ticks || 1));
            return <span key={tick} className="x-tick" data-minor={i !== ticks && i % 2 === 1} style={{left:x(tick)+"%"}}>{tick}</span>;
          })}
          <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
            <defs><linearGradient id={gradient} x1="0" x2="0" y1="0" y2="1">
              <stop stopColor={`var(--${color})`} stopOpacity=".25" />
              <stop offset="1" stopColor={`var(--${color})`} stopOpacity="0" />
            </linearGradient></defs>
            {lines.map(({ id, color, points, path }, i) => {
              if (points.length < 2) return null;
              return <g key={id}>
                {i === 0 && <polygon points={`${x(points[0].x)},100 ${path} ${x(points.at(-1)!.x)},100`} fill={`url(#${gradient})`} />}
                <polyline points={path} stroke={`var(--${color})`} strokeWidth="2.25" vectorEffect="non-scaling-stroke"
                  fill="none" strokeLinejoin="round" strokeLinecap="round" />
              </g>;
            })}
          </svg>
          {focus != null && <span className="plot-cursor" style={{left:x(focus)+"%"}} />}
          {values.map(({ id, color, pointX, value }) => pointX != null && value != null &&
            <i key={id} data-tone={color} style={{ left: x(pointX) + "%", top: y(value) + "%" }} />)}
          {focus != null && (
            <div role="tooltip" id={tooltipId} className="plot-tooltip"
              data-low={values.some(item => item.value != null && y(item.value) < 50)}
              style={cursorX <= 50 ? { left: `calc(${cursorX}% + 12px)` } : { right: `calc(${100-cursorX}% + 12px)` }}>
              <div>{experimentName}</div>
              <b>{t("Iteration {0}", focus)} · {t(label)}</b>
              {values.map(({ id, color, value }) =>
                <span key={id} data-tone={color}>…{id.slice(-10)}<strong>{value == null ? "—" : format(value)}</strong></span>)}
            </div>
          )}
        </div>}
      <div className="plot-key">
        {values.map(({ id, color, value }) =>
          <span key={id} title={id} data-tone={color}>…{id.slice(-10)} · {value == null ? "—" : format(value)}</span>)}
      </div>
    </div>
  </>;
}
