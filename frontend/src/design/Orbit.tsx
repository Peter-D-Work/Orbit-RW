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
        <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" strokeWidth="1.8">
          <path d={icons[icon]} />
        </svg>
      </span>
      {label}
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
