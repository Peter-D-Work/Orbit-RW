import { ActionLabel } from "./Controls";
import { useT } from "../i18n";
import { Settings } from "./Settings";
import { Brand } from "./Orbit";
import { useEffect, useState, type ComponentProps, type ReactNode } from "react";
import { getProjectOverview, projectNameHint } from "../workspace/api";
import { CloudWorkbenchBadge } from "../workspace/CloudWorkbenchBadge";

export function ProjectNav({
  home,
  projectId,
  environment,
  activity,
  task,
}: {
  home?: boolean;
  projectId?: string;
  environment?: boolean;
  activity?: boolean;
  task?: boolean;
}) {
  const t = useT();
  return (
    <nav className="orbit-nav" aria-label={t("Workspace")}>
      {task && projectId ?
        <a href={`/projects/${projectId}#tasks`} className="back-tasks">
          <svg aria-hidden="true" width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.6">
            <path d="M7 3 2 8l5 5M2 8h12" />
          </svg>
          <ActionLabel name="Task list" />
        </a> :
        <a href="/" aria-current={home ? "page" : undefined}><ActionLabel name="Projects" /></a>}
      <Settings projectId={projectId} environment={environment} activity={activity} />
    </nav>
  );
}

type Navigation = ComponentProps<typeof ProjectNav>;

export function ProjectLink({ projectId }: { projectId: string }) {
  const t = useT();
  const [name, setName] = useState<string | null>(() => projectNameHint(projectId));
  useEffect(() => {
    let cancelled = false;
    void getProjectOverview(projectId).then(({ project }) => {
      if (!cancelled) setName(project.name);
    }).catch(() => { if (!cancelled) setName(null); });
    return () => { cancelled = true; };
  }, [projectId]);
  return (
    <a className="project-link" href={`/projects/${projectId}`} aria-label={t("Back to project")}
      title={name ? `${t("Back to project")} · ${name}` : t("Back to project")}>
      {name === null ? t("Back to project") : name || <span className="name-placeholder" aria-hidden="true" />}
    </a>
  );
}

export function StudioHeader({ children, ...props }: Navigation & { children?: ReactNode }) {
  const { projectId } = props;
  return (
    <header className="ws-bar studio-bar">
      <Brand />
      <CloudWorkbenchBadge />
      {projectId && <ProjectLink key={projectId} projectId={projectId} />}
      {children}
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
        <a href="#root" onClick={event => { event.preventDefault(); window.scrollTo(0, 0); }}>{t("↑ Top")}</a>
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
