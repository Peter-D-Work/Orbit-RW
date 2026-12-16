import "../experimentLayout.css";
import { useCallback, useEffect, useRef, useState } from "react";
import { ActionLabel, AppFrame, Badge, Button, DataTable, Feedback } from "../design";
import { useT } from "../i18n";
import { approveRun, listActivity, listApprovals, rejectRun, subscribeAgentEvents } from "./api";
import {
  actorBadgeTone,
  actorDisplayLabel,
  formatDiffEntries,
  isPendingApproval,
  statusBadgeTone,
} from "./logic";
import type { ActivityItem, ActorKind, ApprovalItem } from "./types";

type Props = {
  projectId?: string;
};

type ActorFilter = "all" | ActorKind;
type ApprovalFilter = "pending" | "all";

function formatTimestamp(iso: string): string {
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) {
    return iso;
  }
  return parsed.toLocaleString();
}

export function ActivityCenterPage({ projectId }: Props) {
  const t = useT();
  const [actorFilter, setActorFilter] = useState<ActorFilter>("all");
  const [approvalFilter, setApprovalFilter] = useState<ApprovalFilter>("pending");
  const [activities, setActivities] = useState<ActivityItem[]>([]);
  const [approvals, setApprovals] = useState<ApprovalItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [busyRunId, setBusyRunId] = useState<string | null>(null);
  const [notesByRun, setNotesByRun] = useState<Record<string, string>>({});
  const [decisionErrors, setDecisionErrors] = useState<Record<string, string>>({});
  const refreshTimer = useRef<number | null>(null);

  const reload = useCallback(
    async (opts?: { silent?: boolean }) => {
      if (!opts?.silent) {
        setLoading(true);
      }
      setError(null);
      try {
        const [activityRows, approvalRows] = await Promise.all([
          listActivity({ actor: actorFilter, projectId, limit: 100 }),
          listApprovals({ status: approvalFilter, projectId, limit: 100 }),
        ]);
        setActivities(activityRows);
        setApprovals(approvalRows);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load activity");
      } finally {
        if (!opts?.silent) {
          setLoading(false);
        }
      }
    },
    [actorFilter, approvalFilter, projectId],
  );

  useEffect(() => {
    void reload();
  }, [reload]);

  useEffect(() => {
    const unsubscribe = subscribeAgentEvents(() => {
      if (refreshTimer.current !== null) {
        window.clearTimeout(refreshTimer.current);
      }
      refreshTimer.current = window.setTimeout(() => {
        refreshTimer.current = null;
        void reload({ silent: true });
      }, 250);
    });
    return () => {
      unsubscribe();
      if (refreshTimer.current !== null) {
        window.clearTimeout(refreshTimer.current);
        refreshTimer.current = null;
      }
    };
  }, [reload]);

  async function handleApprove(item: ApprovalItem) {
    setBusyRunId(item.run_id);
    setDecisionErrors((prev) => {
      const next = { ...prev };
      delete next[item.run_id];
      return next;
    });
    try {
      await approveRun(item.run_id, {
        approvalToken: item.approval_token,
        comment: (notesByRun[item.run_id] ?? "").trim(),
      });
      setNotesByRun((prev) => {
        const next = { ...prev };
        delete next[item.run_id];
        return next;
      });
      await reload({ silent: true });
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to approve run";
      setDecisionErrors((prev) => ({ ...prev, [item.run_id]: message }));
      // Refresh activity log only; keep the approval card state unchanged on server rejection.
      void listActivity({ actor: actorFilter, projectId, limit: 100 })
        .then(setActivities)
        .catch(() => {});
    } finally {
      setBusyRunId(null);
    }
  }

  async function handleReject(item: ApprovalItem) {
    setBusyRunId(item.run_id);
    setDecisionErrors((prev) => {
      const next = { ...prev };
      delete next[item.run_id];
      return next;
    });
    try {
      await rejectRun(item.run_id, {
        reason: (notesByRun[item.run_id] ?? "").trim(),
      });
      setNotesByRun((prev) => {
        const next = { ...prev };
        delete next[item.run_id];
        return next;
      });
      await reload({ silent: true });
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to reject run";
      setDecisionErrors((prev) => ({ ...prev, [item.run_id]: message }));
    } finally {
      setBusyRunId(null);
    }
  }

  return (
    <AppFrame home={false} activity={true} projectId={projectId}>
      <main className="ws-shell experiment-layout activity-layout" data-testid="activity-center">
        <header className="ws-header">
          <div>
            <h1>{t("Activity & approvals")}</h1>
            <p className="ws-muted">
              {t("Inspect GUI, CLI, and MCP operations from the shared AuditLog and approve or reject high-cost runs.")}
            </p>
          </div>
          <Button type="button" disabled={loading || busyRunId !== null} onClick={() => void reload()}>
            <ActionLabel name="Refresh" />
          </Button>
        </header>

        {error ? (
          <Feedback kind="error" request>
            {error}
          </Feedback>
        ) : null}

        <section className="ws-panel" aria-label={t("Approval queue")} data-testid="approval-queue">
          <div className="ac-toolbar">
            <h2>{t("Approval queue")} <Badge tone="neutral">{approvals.length}</Badge></h2>
            <div className="ac-filters" role="group" aria-label={t("Approval filter")}>
              <Button
                type="button"
                aria-pressed={approvalFilter === "pending"}
                onClick={() => setApprovalFilter("pending")}
              >
                <ActionLabel name="Pending" />
              </Button>
              <Button
                type="button"
                aria-pressed={approvalFilter === "all"}
                onClick={() => setApprovalFilter("all")}
              >
                <ActionLabel name="All" />
              </Button>
            </div>
          </div>

          {loading && approvals.length === 0 ? (
            <Feedback kind="loading">{t("Loading approvals…")}</Feedback>
          ) : null}
          {!loading && approvals.length === 0 ? (
            <Feedback kind="empty">{t(approvalFilter === "pending" ? "No pending requests. Choose All to review past decisions." : "No approval requests.")}</Feedback>
          ) : null}

          {approvals.length > 0 ? (
            <ul className="orbit-stack">
              {approvals.map((item) => {
                const pending = isPendingApproval(item);
                const diffEntries = formatDiffEntries(item.diff_summary);
                const itemError = decisionErrors[item.run_id];
                const isBusy = busyRunId === item.run_id;
                return (
                  <li
                    key={item.run_id}
                    className="ac-card"
                    data-testid={`approval-card-${item.run_id}`}
                    data-run-status={item.run_status}
                    data-approval-status={item.approval_status}
                  >
                    <div className="ac-card-head">
                      <div className="ac-card-meta">
                        <strong>{item.experiment_name || item.experiment_spec_id}</strong>
                        <Badge tone={actorBadgeTone(item.created_by)}>
                          {actorDisplayLabel(item.created_by)}
                        </Badge>
                        <Badge tone={statusBadgeTone(item.run_status)}>{pending ? t("Pending") : item.run_status}</Badge>
                        {!pending && item.approval_status !== item.run_status ? (
                          <Badge tone={statusBadgeTone(item.approval_status)}>
                            {item.approval_status}
                          </Badge>
                        ) : null}
                      </div>
                      <div className="ac-card-meta">
                        {item.href ? (
                          <a className="ac-asset-link" href={item.href}>
                            <ActionLabel name="Open asset" />
                          </a>
                        ) : null}
                        {item.model_id && item.model_revision_id ? (
                          <a
                            className="ac-asset-link"
                            href={`/models/${item.model_id}/revisions/${item.model_revision_id}`}
                          >
                            <ActionLabel name="Open Model Studio" />
                          </a>
                        ) : null}
                      </div>
                    </div>

                    <p className="ws-muted">
                      <code>{item.run_id}</code>
                      {item.project_name ? ` · ${item.project_name}` : ""}
                      {item.reason ? ` · ${item.reason}` : ""}
                    </p>

                    <dl className="ac-diff" aria-label={t("Approval diff")}>
                      {diffEntries.length > 0 ? (
                        diffEntries.map((entry) => (
                          <div key={entry.key}>
                            <dt>{entry.key}</dt>
                            <dd>
                              <code>{entry.value}</code>
                            </dd>
                          </div>
                        ))
                      ) : (
                        <>
                          <div>
                            <dt>num_envs</dt>
                            <dd>
                              <code>{item.num_envs ?? "—"}</code>
                            </dd>
                          </div>
                          <div>
                            <dt>max_iterations</dt>
                            <dd>
                              <code>{item.max_iterations ?? "—"}</code>
                            </dd>
                          </div>
                        </>
                      )}
                    </dl>

                    {item.decided_by ? (
                      <p className="ws-muted">
                        {t("Decided by {0}", actorDisplayLabel(item.decided_by))}
                        {item.rejection_reason ? ` · ${item.rejection_reason}` : ""}
                      </p>
                    ) : null}

                    {itemError ? (
                      <Feedback kind="error" request>
                        {itemError}
                      </Feedback>
                    ) : null}

                    {pending ? (
                      <div className="ac-decision-row">
                        <input
                          className="orbit-number"
                          type="text"
                          value={notesByRun[item.run_id] ?? ""}
                          onChange={(event) =>
                            setNotesByRun((prev) => ({
                              ...prev,
                              [item.run_id]: event.target.value,
                            }))
                          }
                          placeholder={t("Optional comment or rejection reason")}
                          aria-label={t("Approval note")}
                          disabled={isBusy}
                        />
                        <Button
                          type="button"
                          variant="primary"
                          disabled={busyRunId !== null}
                          onClick={() => void handleApprove(item)}
                        >
                          <ActionLabel name="Approve" />
                        </Button>
                        <Button
                          type="button"
                          disabled={busyRunId !== null}
                          onClick={() => void handleReject(item)}
                        >
                          <ActionLabel name="Reject" />
                        </Button>
                      </div>
                    ) : null}
                  </li>
                );
              })}
            </ul>
          ) : null}
        </section>

        <section className="ws-panel" aria-label={t("Activity log")} data-testid="activity-log">
          <div className="ac-toolbar">
            <h2>{t("Activity log")} <Badge tone="neutral">{activities.length}</Badge></h2>
            <div className="ac-filters" role="group" aria-label={t("Filter by actor")}>
              {(["all", "gui", "cli", "mcp"] as const).map((actor) => (
                <Button
                  key={actor}
                  type="button"
                  aria-pressed={actorFilter === actor}
                  onClick={() => setActorFilter(actor)}
                >
                  {actor === "all" ? <ActionLabel name="All" /> : actorDisplayLabel(actor)}
                </Button>
              ))}
            </div>
          </div>

          {loading && activities.length === 0 ? (
            <Feedback kind="loading">{t("Loading activity…")}</Feedback>
          ) : null}
          {!loading && activities.length === 0 ? (
            <Feedback kind="empty">{t("No activity recorded yet.")}</Feedback>
          ) : null}

          {activities.length > 0 ? (
            <DataTable
              label={t("Activity log")}
              headings={[
                t("Time"),
                t("Actor"),
                t("Operation"),
                t("Asset"),
                t("Outcome"),
                t("Details"),
              ]}
            >
              {activities.map((item) => {
                const targetLabel =
                  item.target.label ??
                  item.target.experiment_name ??
                  item.target.task_name ??
                  item.target.model_name ??
                  item.target.project_name ??
                  "—";
                return (
                  <tr key={item.id} data-testid={`activity-row-${item.id}`} data-actor={item.actor}>
                    <td>{formatTimestamp(item.created_at)}</td>
                    <td>
                      <Badge tone={actorBadgeTone(item.actor)}>
                        {actorDisplayLabel(item.actor)}
                      </Badge>
                    </td>
                    <td>
                      <code>{item.tool}</code>
                    </td>
                    <td>
                      {item.target.href ? (
                        <a className="ac-asset-link" href={item.target.href}>
                          {targetLabel}
                        </a>
                      ) : (
                        <span>{targetLabel}</span>
                      )}
                      {item.target.project_name && item.target.project_name !== targetLabel ? (
                        <span className="ws-muted"> · {item.target.project_name}</span>
                      ) : null}
                    </td>
                    <td>
                      <Badge tone={statusBadgeTone(item.status)}>{item.status}</Badge>
                      {item.failure_reason ? (
                        <div className="ac-failure">{item.failure_reason}</div>
                      ) : null}
                    </td>
                    <td>
                      <details className="ac-details">
                        <summary>{t("Diff")}</summary>
                        <pre>{JSON.stringify(item.diff_summary, null, 2)}</pre>
                        <code>{item.request_hash.slice(0, 16)}</code>
                      </details>
                    </td>
                  </tr>
                );
              })}
            </DataTable>
          ) : null}
        </section>
      </main>
    </AppFrame>
  );
}
