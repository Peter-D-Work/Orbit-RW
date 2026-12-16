import { ActionLabel } from "./Controls";
import { useT } from "../i18n";
import { Settings } from "./Settings";
import { Brand } from "./Orbit";
import type { ComponentProps, ReactNode } from "react";

export function ProjectNav({
  home,
  projectId,
  environment,
  activity,
}: {
  home?: boolean;
  projectId?: string;
  environment?: boolean;
  activity?: boolean;
}) {
  const t = useT();
  return (
    <nav className="orbit-nav" aria-label={t("Workspace")}>
      <a href="/" aria-current={home ? "page" : undefined}><ActionLabel name="Projects" /></a>
      <a href="/environment" aria-current={environment ? "page" : undefined}><ActionLabel name="Environment" /></a>
      <a href={projectId ? `/projects/${projectId}/activity` : "/activity"} aria-current={activity ? "page" : undefined}><ActionLabel name="Activity" /></a>
      {projectId ? <a href={`/projects/${projectId}`}><ActionLabel name="Back to project" /></a> : null}
      {!projectId && home === false && !environment && !activity ? <span aria-current="page"><ActionLabel name="Overview" /></span> : null}
      <Settings />
    </nav>
  );
}

type Navigation = ComponentProps<typeof ProjectNav>;

export function StudioHeader(props: Navigation) {
  return (
    <header className="ws-bar">
      <Brand />
      <ProjectNav {...props} />
    </header>
  );
}

export function AppFrame({ children, ...navigation }: Navigation & { children: ReactNode }) {
  const t = useT();
  return (
    <div className="ws">
      <StudioHeader {...navigation} />
      {children}
      <footer className="ws-bar">
        <span>{t("Orbit Studio / Robot training")}</span>
        <a href="#root">{t("↑ Top")}</a>
      </footer>
    </div>
  );
}

export function OrbitDiagram() {
  return (
    <svg className="ws-diagram" viewBox="0 0 400 230" fill="none" aria-hidden="true">
      <path stroke="#414148" strokeDasharray="3 5" d="M0 115H400M200 0V230" />
      <path stroke="#aaaab0" d="M0 12H24M12 0V24M376 218H400M388 206V230" />
      <g transform="translate(200 115) rotate(-21)">
        <ellipse rx="187" ry="63" stroke="currentColor" strokeDasharray="2 4" />
        {Array.from({ length: 48 }, (_, index) => {
          const angle = index * Math.PI / 24;
          return (
            <ellipse key={index} cx={116 * Math.cos(angle)} cy={44 * Math.sin(angle)}
              rx={13 + 27 * Math.abs(Math.cos(angle))} ry="40"
              stroke={index < 24 ? "#b9c1bf" : "#5b6565"} />
          );
        })}
        <circle cx="187" r="6" fill="currentColor" />
        <path stroke="currentColor" strokeWidth="2" d="M-9 0H9M0 -9V9" />
      </g>
    </svg>
  );
}
