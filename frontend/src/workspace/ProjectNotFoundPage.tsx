import { useT } from "../i18n";
import { ActionLabel, Feedback } from "../design";
type Props = {
  projectId: string;
  serviceLabel: string;
};

export function ProjectNotFoundPage({ projectId, serviceLabel }: Props) {
  const t = useT();
  return (
    <main className="ws-shell">
      <header className="ws-header">
        <div>
          <h1>{serviceLabel}</h1>
          <p>{t("Project overview")}</p>
        </div>
        <a href="/"><ActionLabel name="Back to projects" /></a>
      </header>
      <Feedback kind="error">
        {t("Unknown project ID:")} {projectId}
      </Feedback>
      <p className="ws-muted">{t("Check the project link or return to the project list.")}</p>
    </main>
  );
}
