import { afterEach, describe, expect, it, vi } from "vitest";
import { approveRun, rejectRun } from "./api";
import {
  actorBadgeTone,
  actorDisplayLabel,
  extractApiError,
  filterActivityByActor,
  formatDiffEntries,
  isPendingApproval,
} from "./logic";
import type { ActivityItem } from "./types";

function makeActivity(actor: "gui" | "cli" | "mcp", id: string): ActivityItem {
  return {
    id,
    actor,
    tool: "update_model_parameters",
    request_hash: "a".repeat(64),
    diff_summary: {},
    status: "ok",
    failure_reason: null,
    created_at: "2026-12-16T00:00:00Z",
    target: {
      kind: "model",
      project_id: "prj_01HZX4T2V3M4N5P6Q7R8S9T0VW",
      project_name: "demo",
      model_id: "mdl_01HZX4T2V3M4N5P6Q7R8S9T0VW",
      model_name: "bot",
      model_revision_id: "mrev_01HZX4T2V3M4N5P6Q7R8S9T0VW",
      task_id: null,
      task_name: null,
      task_revision_id: null,
      experiment_id: null,
      experiment_name: null,
      run_id: null,
      run_status: null,
      label: "bot",
      href: "/models/mdl_01HZX4T2V3M4N5P6Q7R8S9T0VW/revisions/mrev_01HZX4T2V3M4N5P6Q7R8S9T0VW",
    },
  };
}

describe("activityCenter logic and API", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("distinguishes gui, cli, and mcp actors by label, badge tone, and filter", () => {
    expect(actorDisplayLabel("gui")).toBe("GUI");
    expect(actorDisplayLabel("cli")).toBe("CLI");
    expect(actorDisplayLabel("mcp")).toBe("MCP");

    expect(new Set([actorBadgeTone("gui"), actorBadgeTone("cli"), actorBadgeTone("mcp")]).size).toBe(3);

    const rows = [
      makeActivity("gui", "aud_1"),
      makeActivity("cli", "aud_2"),
      makeActivity("mcp", "aud_3"),
    ];
    expect(filterActivityByActor(rows, "all")).toHaveLength(3);
    expect(filterActivityByActor(rows, "gui").map((r) => r.id)).toEqual(["aud_1"]);
    expect(filterActivityByActor(rows, "cli").map((r) => r.id)).toEqual(["aud_2"]);
    expect(filterActivityByActor(rows, "mcp").map((r) => r.id)).toEqual(["aud_3"]);
  });

  it("identifies pending approvals and formats diff summaries", () => {
    expect(isPendingApproval({ run_status: "pending_approval", approval_status: "pending" })).toBe(true);
    expect(isPendingApproval({ run_status: "stopped", approval_status: "rejected" })).toBe(false);
    expect(isPendingApproval({ run_status: "running", approval_status: "approved" })).toBe(false);

    const entries = formatDiffEntries({
      experiment_name: "walk_high_cost",
      num_envs: 512,
      max_iterations: 1000,
      empty: "",
      nested: { a: 1 },
    });
    expect(entries).toEqual([
      { key: "experiment_name", value: "walk_high_cost" },
      { key: "num_envs", value: "512" },
      { key: "max_iterations", value: "1000" },
      { key: "nested", value: '{"a":1}' },
    ]);
  });

  it("extracts server rejection code and message from JSON error payloads", () => {
    expect(
      extractApiError(
        403,
        JSON.stringify({
          error: { code: "INVALID_APPROVAL_TOKEN", message: "approval token is invalid" },
        }),
        "Failed to approve run",
      ),
    ).toBe("INVALID_APPROVAL_TOKEN: approval token is invalid");

    expect(
      extractApiError(409, JSON.stringify({ detail: "run is not pending_approval" }), "Fallback"),
    ).toBe("run is not pending_approval");
  });

  it("routes approve and reject through the backend service and surfaces server rejections", async () => {
    const fetchMock = vi.fn().mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          error: { code: "APPROVAL_FORBIDDEN", message: "not allowed" },
        }),
        { status: 403, headers: { "Content-Type": "application/json" } },
      ),
    );
    vi.stubGlobal("fetch", fetchMock);

    await expect(
      approveRun("run_123", { approvalToken: "tok_123", comment: "ok" }),
    ).rejects.toThrow("APPROVAL_FORBIDDEN: not allowed");

    expect(fetchMock).toHaveBeenCalledWith(
      "/api/v1/runs/run_123/approve",
      expect.objectContaining({
        method: "POST",
        headers: expect.objectContaining({ "X-Orbit-Actor": "gui" }),
      }),
    );

    fetchMock.mockResolvedValueOnce(
      new Response(JSON.stringify({ id: "run_123", status: "stopped" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );

    const rejected = await rejectRun("run_123", { reason: "too expensive" });
    expect(rejected.status).toBe("stopped");
    expect(rejected.status).not.toBe("running");
  });
});
