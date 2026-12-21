import { useEffect, useState } from "react";
import { listExperiments, listRuns } from "../trainingStudio/api";

export type TrainingContext = { id: string; name?: string; runId?: string };

export function trainingQuery(training?: TrainingContext, checkpoint?: string) {
  const params = new URLSearchParams();
  if (training) params.set("experiment", training.id);
  if (training?.runId) params.set("run", training.runId);
  if (checkpoint) params.set("checkpoint", checkpoint);
  return params.size ? "?" + params : "";
}

export function readTrainingSelection(): TrainingContext | undefined {
  const params = new URLSearchParams(location.search);
  const id = params.get("experiment");
  return id ? { id, runId: params.get("run") || undefined } : undefined;
}

// The task tools are separate pages. Keep the exact selection in links while
// resolving its label, and never attach it to a newly saved task revision.
export function useTrainingContext(projectId: string, revisionId: string) {
  const { id, runId } = readTrainingSelection() ?? {};
  const [resolved, setResolved] = useState<TrainingContext | null>();

  useEffect(() => {
    if (!id) return;
    let cancelled = false;
    async function resolve() {
      const experiments = await listExperiments(projectId);
      if (cancelled) return;
      const match = experiments.find(item => item.id === id && item.task_revision_id === revisionId);
      if (!match) return setResolved(null);
      setResolved({ id: match.id, name: match.name, runId });
      if (runId) {
        const runs = await listRuns(match.id);
        if (!cancelled && !runs.some(run => run.id === runId)) {
          setResolved({ id: match.id, name: match.name });
        }
      }
    }
    void resolve().catch(() => {
      if (!cancelled) setResolved(previous => previous ?? { id, name: "—", runId });
    });
    return () => { cancelled = true; };
  }, [projectId, revisionId, id, runId]);

  if (!id || resolved === null) return undefined;
  return resolved?.id === id ? resolved : { id, runId };
}
