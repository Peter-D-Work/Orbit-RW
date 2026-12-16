import type { ActivityItem, ActorKind, ApprovalItem } from "./types";

export type BadgeTone = "lime" | "mint" | "blue" | "violet" | "yellow" | "neutral";

export type DiffEntry = {
  key: string;
  value: string;
};

export function actorBadgeTone(actor: ActorKind): BadgeTone {
  switch (actor) {
    case "gui":
      return "blue";
    case "cli":
      return "violet";
    case "mcp":
      return "mint";
  }
}

export function actorDisplayLabel(actor: ActorKind): string {
  return actor.toUpperCase();
}

export function statusBadgeTone(status: string): BadgeTone {
  const normalized = status.toLowerCase();
  if (normalized === "pending_approval" || normalized === "pending") {
    return "yellow";
  }
  if (
    normalized === "ok" ||
    normalized === "approved" ||
    normalized === "completed" ||
    normalized === "running" ||
    normalized === "starting"
  ) {
    return "lime";
  }
  if (normalized === "dry_run") {
    return "blue";
  }
  return "neutral";
}

export function isPendingApproval(item: Pick<ApprovalItem, "run_status" | "approval_status">): boolean {
  return item.run_status === "pending_approval" && item.approval_status === "pending";
}

export function formatDiffEntries(diffSummary: Record<string, unknown> | null | undefined): DiffEntry[] {
  if (!diffSummary || typeof diffSummary !== "object") {
    return [];
  }
  const entries: DiffEntry[] = [];
  for (const [key, raw] of Object.entries(diffSummary)) {
    if (raw === null || raw === undefined || raw === "") {
      continue;
    }
    if (typeof raw === "object") {
      entries.push({ key, value: JSON.stringify(raw) });
    } else {
      entries.push({ key, value: String(raw) });
    }
  }
  return entries;
}

export function extractApiError(status: number, bodyText: string, fallback: string): string {
  try {
    const parsed = JSON.parse(bodyText) as {
      error?: { code?: string; message?: string };
      detail?: string | Array<{ msg?: string }>;
    };
    if (parsed.error?.message) {
      return parsed.error.code
        ? `${parsed.error.code}: ${parsed.error.message}`
        : parsed.error.message;
    }
    if (typeof parsed.detail === "string" && parsed.detail.trim()) {
      return parsed.detail.trim();
    }
    if (Array.isArray(parsed.detail) && parsed.detail[0]?.msg) {
      return parsed.detail[0].msg;
    }
  } catch {
    // Non-JSON error response; fall through to plain text or fallback.
  }
  const trimmed = bodyText.trim();
  if (trimmed) {
    return `${fallback} (${status}): ${trimmed}`;
  }
  return `${fallback} (${status})`;
}

export function filterActivityByActor(
  items: ActivityItem[],
  actor: ActorKind | "all",
): ActivityItem[] {
  if (actor === "all") {
    return items;
  }
  return items.filter((item) => item.actor === actor);
}
