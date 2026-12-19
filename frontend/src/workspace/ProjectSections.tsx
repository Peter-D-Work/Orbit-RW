import { parsePolicyLibraryRoute } from "../policyLibrary/route";
import { MetricRow } from "../design";
import { useT } from "../i18n";
import { policyLibraryHref } from "../policyLibrary/api";
import type { ProjectOverview } from "./api";

export function projectSection() {
  if (parsePolicyLibraryRoute(location.pathname)) return "policies";
  switch (location.hash) {
    case "#models": return "models";
    case "#scenes": // Scene settings belong to a task revision.
    case "#tasks": return "tasks";
    case "#experiments": return "experiments";
    case "#training": return "training";
    default: return "overview";
  }
}

export function ProjectSections({ projectId, current, overview, policies, models, active, onNavigate }: {
  projectId: string;
  current: ReturnType<typeof projectSection>;
  overview?: ProjectOverview;
  policies?: number;
  models?: number;
  active?: number;
  onNavigate?: () => void;
}) {
  const t = useT();
  const base = "/projects/" + projectId;
  return (
    <nav aria-label={t("Project overview")} className="project-sections" onClick={event => {
      if (!onNavigate || event.defaultPrevented || event.button !== 0 ||
          event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      const link = (event.target as Element).closest("a");
      if (!link) return;
      if (link.href === location.href) { event.preventDefault(); return; }
      if (link.pathname === location.pathname) return;
      // The policy library has a shareable path. Keep the project shell mounted.
      event.preventDefault();
      history.pushState(null, "", link.href);
      onNavigate();
    }}>
      <ul className="ws-counts">
        <MetricRow icon="models" label={t("Models")} value={models ?? overview?.counts?.models} tone="mint"
          href={base + "#models"} current={current === "models"} />
        <MetricRow icon="tasks" label={t("Tasks")} value={overview?.counts?.tasks} tone="blue"
          href={base + "#tasks"} current={current === "tasks"} />
        <MetricRow icon="experiments" label={t("Experiments")} value={overview?.counts?.experiments} tone="violet"
          href={base + "#experiments"} current={current === "experiments"} />
        <MetricRow icon="training" label={t("Active runs")} value={active ?? overview?.running_experiments} tone="lime"
          href={base + "#training"} current={current === "training"} />
        <MetricRow icon="policies" label={t("Policy library")} value={policies} tone="yellow"
          href={policyLibraryHref(projectId)} current={current === "policies"} />
      </ul>
    </nav>
  );
}
