import { useT } from "../i18n";
import type { ReactNode } from "react";

export function Brand() {
  const t = useT();
  return (
    <a href="/" className="orbit-brand" aria-label={t("Orbit Studio home")}>
      <span><i />Orbit</span> Studio
    </a>
  );
}

type Tone = "lime" | "mint" | "blue" | "violet" | "yellow" | "neutral";

export function Badge({ tone, children }: { tone: Tone; children: ReactNode }) {
  return <span className="orbit-badge" data-tone={tone}>{children}</span>;
}

const icons = {
  models: "M12 2 2 7v10l10 5 10-5V7L12 2Zm0 20V12L2 7m10 5 10-5",
  tasks: "M9 5h12M9 12h12M9 19h12M2 4l2 2 3-4M2 11l2 2 3-4M2 18l2 2 3-4",
  experiments: "M8 3h8m-6 0v7L3 21h18l-7-11V3M7 15h10",
  policies: "M3 6 12 2l9 4-9 4-9-4Zm0 5 9 4 9-4M3 16l9 5 9-5",
  training: "M1 12h6l3-9 4 18 3-9h6",
};

// Two stroke weights separate the main silhouette from the instrument details.
const marks = {
  models: ["M32 4 57 18V46L32 60 7 46V18ZM7 18 32 32 57 18M32 32V60", "M19 12 44 26V39M15 36v6l7 4M39 48l10-6"],
  tasks: ["M24 13H57M24 32H50M24 51H43M5 12l5 5 8-10M5 31l5 5 8-10M5 50l5 5 8-10","M24 20h19M24 39h12M24 58h8"],
  experiments: ["M21 6h22M25 6v18L7 53q-3 5 4 5h42q7 0 4-5L39 24V6M17 38h30","M32 15h7M32 22h7M30 47h1m9 3h1M20 51h1"],
  training: ["M4 33h13l9-23 11 44 9-29 5 8h9","M6 19V7h12M46 7h12v12M6 45v12h12M46 57h12V45"],
  policies: ["M32 4 59 18 32 32 5 18ZM6 32l26 14 26-14M6 45l26 14 26-14","M23 18l9-5 9 5-9 5ZM6 32l6-3m40 0 6 3M6 45l6-3m40 0 6 3"],
};

export function MetricRow({ icon, label, value, tone, href, current }: {
  icon: keyof typeof icons;
  label: string;
  value?: number;
  href: string;
  current: boolean;
  tone: Tone;
}) {
  return (
    <li><a className="orbit-metric" data-tone={tone} href={href} aria-label={label} aria-current={current ? "page" : undefined}>
      <span aria-hidden="true">
        <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
          <path d={icons[icon]} />
        </svg>
      </span>
      <svg className="deck-mark" aria-hidden="true" viewBox="0 0 64 64" fill="none" stroke="currentColor" strokeLinejoin="round" strokeLinecap="round">
        <path strokeWidth="4" d={marks[icon][0]} />
        <path strokeWidth="2.5" stroke="var(--tone)" d={marks[icon][1]} />
      </svg>
      <b className="deck-caption">{label}<svg aria-hidden="true" viewBox="0 0 20 20" width="18" height="18" stroke="currentColor" fill="none" strokeWidth="2"><path d="M4 16 16 4M5 4h11v11"/></svg></b>
      <strong>{value ?? "—"}</strong>
    </a></li>
  );
}

export function CheckRow({ label, ok, result }: { label: string; ok: boolean; result: string }) {
  return (
    <div className="orbit-check">
      <dt>{label}</dt>
      <dd><Badge tone={ok ? "lime" : "yellow"}>{ok ? "✓" : "–"} {result}</Badge></dd>
    </div>
  );
}
