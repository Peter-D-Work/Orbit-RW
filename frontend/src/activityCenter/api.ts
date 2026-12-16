import { extractApiError } from "./logic";
import type { ActivityItem, ActorKind, AgentStreamEvent, ApprovalItem } from "./types";

export class ActivityApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ActivityApiError";
    this.status = status;
  }
}

async function readJson<T>(response: Response, fallback: string): Promise<T> {
  if (!response.ok) {
    const text = await response.text().catch(() => "");
    throw new ActivityApiError(extractApiError(response.status, text, fallback), response.status);
  }
  return (await response.json()) as T;
}

export async function listActivity(options?: {
  actor?: ActorKind | "all";
  projectId?: string;
  limit?: number;
}): Promise<ActivityItem[]> {
  const params = new URLSearchParams();
  if (options?.actor && options.actor !== "all") {
    params.set("actor", options.actor);
  }
  if (options?.projectId) {
    params.set("project_id", options.projectId);
  }
  params.set("limit", String(options?.limit ?? 100));
  const response = await fetch(`/api/v1/activity?${params.toString()}`);
  return readJson<ActivityItem[]>(response, "Failed to load activity");
}

export async function listApprovals(options?: {
  status?: "pending" | "all";
  projectId?: string;
  limit?: number;
}): Promise<ApprovalItem[]> {
  const params = new URLSearchParams();
  if (options?.status && options.status !== "all") {
    params.set("status", options.status);
  }
  if (options?.projectId) {
    params.set("project_id", options.projectId);
  }
  params.set("limit", String(options?.limit ?? 100));
  const response = await fetch(`/api/v1/approvals?${params.toString()}`);
  return readJson<ApprovalItem[]>(response, "Failed to load approvals");
}

export async function approveRun(
  runId: string,
  payload: { approvalToken: string | null; comment?: string },
): Promise<{ id: string; status: string }> {
  const response = await fetch(`/api/v1/runs/${encodeURIComponent(runId)}/approve`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Orbit-Actor": "gui",
    },
    body: JSON.stringify({
      actor: "gui",
      approval_token: payload.approvalToken,
      comment: payload.comment ?? "",
    }),
  });
  return readJson<{ id: string; status: string }>(response, "Failed to approve run");
}

export async function rejectRun(
  runId: string,
  payload: { reason?: string },
): Promise<{ id: string; status: string }> {
  const response = await fetch(`/api/v1/runs/${encodeURIComponent(runId)}/reject`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Orbit-Actor": "gui",
    },
    body: JSON.stringify({
      actor: "gui",
      reason: payload.reason ?? "",
    }),
  });
  return readJson<{ id: string; status: string }>(response, "Failed to reject run");
}

export function subscribeAgentEvents(
  onEvent: (event: AgentStreamEvent) => void,
  options?: { afterSeq?: number; eventTypes?: string[] },
): () => void {
  if (typeof EventSource === "undefined") {
    return () => {};
  }
  const params = new URLSearchParams();
  if (options?.afterSeq !== undefined) {
    params.set("after_seq", String(options.afterSeq));
  }
  const url = params.size > 0 ? `/api/v1/events/stream?${params.toString()}` : "/api/v1/events/stream";
  const source = new EventSource(url);
  const types = options?.eventTypes ?? [
    "audit.recorded",
    "approval.requested",
    "approval.approved",
    "approval.rejected",
    "model.updated",
    "task.updated",
    "run.status",
  ];
  const handler = (raw: MessageEvent<string>) => {
    try {
      const parsed = JSON.parse(raw.data) as AgentStreamEvent;
      onEvent(parsed);
    } catch {
      // Ignore malformed keepalive or non-JSON frames.
    }
  };
  for (const eventType of types) {
    source.addEventListener(eventType, handler as EventListener);
  }
  return () => {
    for (const eventType of types) {
      source.removeEventListener(eventType, handler as EventListener);
    }
    source.close();
  };
}
