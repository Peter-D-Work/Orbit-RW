import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { expect, test } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("orbit.language", "en"));
});

const fixturePath = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../backend/tests/fixtures/mjcf/arm/robot.xml",
);

const API = "http://127.0.0.1:8090";

test("Activity center distinguishes gui/cli/mcp from real AuditLog and enforces service-backed approve/reject flows", async ({
  page,
  request,
}) => {
  // 1. Seed real AuditLog records across gui, cli, and mcp actors via the live backend.
  const project = (await (
    await request.post(`${API}/api/v1/projects`, {
      headers: { "X-Orbit-Actor": "gui" },
      data: { name: `activity-e2e-${Date.now()}` },
    })
  ).json()) as { id: string };

  const imported = (await (
    await request.post(`${API}/api/v1/projects/${project.id}/models`, {
      headers: { "X-Orbit-Actor": "gui" },
      multipart: {
        name: "arm_bot",
        created_by: "gui",
        file: {
          name: "robot.xml",
          mimeType: "application/xml",
          buffer: fs.readFileSync(fixturePath),
        },
      },
    })
  ).json()) as { model_id: string; revision_id: string };

  const cliRev = (await (
    await request.post(`${API}/api/v1/models/${imported.model_id}/revisions`, {
      headers: { "X-Orbit-Actor": "cli" },
      data: {
        parent_revision_id: imported.revision_id,
        overrides: [
          { target_type: "joint", target_name: "shoulder", attribute: "damping", value: 0.4 },
        ],
        dry_run: false,
        created_by: "cli",
      },
    })
  ).json()) as { revision_id: string };

  const task = (await (
    await request.post(`${API}/api/v1/projects/${project.id}/tasks`, {
      headers: { "X-Orbit-Actor": "mcp" },
      data: {
        name: "arm_task",
        control_dt: 0.02,
        decimation: 4,
        observations: [
          { name: "jp", component_type: "joint_pos", params: { joint_names: ["shoulder"] } },
        ],
        actions: [
          {
            name: "act",
            component_type: "joint_position",
            params: { actuator_names: ["shoulder_motor"] },
          },
        ],
        rewards: [
          {
            name: "alive",
            component_type: "constant_reward",
            params: { value: 1.0 },
            weight: 1.0,
          },
        ],
        role_binding: {
          base_body: "base",
          controlled_joints: ["shoulder"],
          actuators: ["shoulder_motor"],
          contact_bodies: [],
          pose_sensors: [],
          target_sites: [],
        },
      },
    })
  ).json()) as { task_id: string; revision_id: string };

  const exp = (await (
    await request.post(`${API}/api/v1/projects/${project.id}/experiments`, {
      headers: { "X-Orbit-Actor": "mcp" },
      data: {
        name: "arm-high-cost",
        model_revision_id: cliRev.revision_id,
        task_revision_id: task.revision_id,
        backend_id: "mujoco_cpu",
        num_envs: 512,
        max_iterations: 100,
      },
    })
  ).json()) as { id: string };

  // 2. Deterministic approval service fixture so browser E2E never spawns heavy engine-mjlab
  // processes (the real backend approval state machine is verified in backend pytest).
  type MockApproval = {
    run_id: string;
    experiment_spec_id: string;
    experiment_name: string;
    project_id: string;
    project_name: string;
    model_id: string;
    model_name: string;
    model_revision_id: string;
    task_id: string;
    task_name: string;
    task_revision_id: string;
    href: string;
    run_status: string;
    approval_status: string;
    approval_token: string;
    created_by: "gui" | "cli" | "mcp";
    kind: string;
    num_envs: number;
    max_iterations: number;
    reason: string;
    diff_summary: Record<string, unknown>;
    decided_by: "gui" | "cli" | "mcp" | null;
    decided_at: string | null;
    rejection_reason: string | null;
    created_at: string;
    updated_at: string;
  };

  const runApproveId = "run_01HZX4T2V3M4N5P6Q7R8S9T0AA";
  const runRejectId = "run_01HZX4T2V3M4N5P6Q7R8S9T0BB";
  const trainingHref = `/projects/${project.id}/tasks/${task.task_id}/revisions/${task.revision_id}/training`;

  const approvalItems: MockApproval[] = [
    {
      run_id: runApproveId,
      experiment_spec_id: exp.id,
      experiment_name: "arm-high-cost",
      project_id: project.id,
      project_name: "activity-e2e",
      model_id: imported.model_id,
      model_name: "arm_bot",
      model_revision_id: cliRev.revision_id,
      task_id: task.task_id,
      task_name: "arm_task",
      task_revision_id: task.revision_id,
      href: trainingHref,
      run_status: "pending_approval",
      approval_status: "pending",
      approval_token: "tok_approve_valid_123456",
      created_by: "mcp",
      kind: "train",
      num_envs: 512,
      max_iterations: 100,
      reason: "high-cost training exceeds agent threshold (num_envs=512, max_iterations=100)",
      diff_summary: {
        experiment_name: "arm-high-cost",
        backend_id: "mujoco_cpu",
        num_envs: 512,
        max_iterations: 100,
      },
      decided_by: null,
      decided_at: null,
      rejection_reason: null,
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
    },
    {
      run_id: runRejectId,
      experiment_spec_id: exp.id,
      experiment_name: "arm-high-cost",
      project_id: project.id,
      project_name: "activity-e2e",
      model_id: imported.model_id,
      model_name: "arm_bot",
      model_revision_id: cliRev.revision_id,
      task_id: task.task_id,
      task_name: "arm_task",
      task_revision_id: task.revision_id,
      href: trainingHref,
      run_status: "pending_approval",
      approval_status: "pending",
      approval_token: "tok_reject_valid_123456",
      created_by: "cli",
      kind: "train",
      num_envs: 512,
      max_iterations: 100,
      reason: "high-cost training exceeds agent threshold (num_envs=512, max_iterations=100)",
      diff_summary: {
        experiment_name: "arm-high-cost",
        backend_id: "mujoco_cpu",
        num_envs: 512,
        max_iterations: 100,
      },
      decided_by: null,
      decided_at: null,
      rejection_reason: null,
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
    },
  ];

  await page.route("**/api/v1/approvals**", async (route) => {
    const url = new URL(route.request().url());
    const status = url.searchParams.get("status");
    const filtered =
      status === "pending"
        ? approvalItems.filter((item) => item.approval_status === "pending")
        : approvalItems;
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(filtered),
    });
  });

  let rejectFirstApprove = true;
  let capturedApproveToken: string | null = null;
  let capturedApproveActorHeader: string | undefined;
  await page.route(`**/api/v1/runs/${runApproveId}/approve`, async (route) => {
    capturedApproveActorHeader = route.request().headers()["x-orbit-actor"];
    const body = route.request().postDataJSON() as { approval_token?: string };
    capturedApproveToken = body.approval_token ?? null;
    if (rejectFirstApprove) {
      rejectFirstApprove = false;
      await route.fulfill({
        status: 403,
        contentType: "application/json",
        body: JSON.stringify({
          error: { code: "INVALID_APPROVAL_TOKEN", message: "approval token is invalid" },
        }),
      });
      return;
    }
    const target = approvalItems.find((item) => item.run_id === runApproveId)!;
    target.run_status = "starting";
    target.approval_status = "approved";
    target.decided_by = "gui";
    target.decided_at = new Date().toISOString();
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ id: runApproveId, status: "starting" }),
    });
  });

  let capturedRejectReason = "";
  await page.route(`**/api/v1/runs/${runRejectId}/reject`, async (route) => {
    const body = route.request().postDataJSON() as { reason?: string };
    capturedRejectReason = body.reason ?? "";
    const target = approvalItems.find((item) => item.run_id === runRejectId)!;
    target.run_status = "stopped";
    target.approval_status = "rejected";
    target.decided_by = "gui";
    target.rejection_reason = capturedRejectReason;
    target.decided_at = new Date().toISOString();
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ id: runRejectId, status: "stopped" }),
    });
  });

  // 3. Open Activity & Approvals center for this project.
  await page.goto(`/projects/${project.id}/activity`);
  await expect(page.getByTestId("activity-center")).toBeVisible();

  // Verify real AuditLog entries distinguish gui, cli, and mcp actors.
  const log = page.getByTestId("activity-log");
  await expect(log.locator('tr[data-actor="gui"]').first()).toBeVisible();
  await expect(log.locator('tr[data-actor="cli"]').first()).toBeVisible();
  await expect(log.locator('tr[data-actor="mcp"]').first()).toBeVisible();

  // Verify actor filter isolates CLI entries via GET /api/v1/activity?actor=cli.
  await log.getByRole("button", { name: "CLI", exact: true }).click();
  await expect(log.locator('tr[data-actor="cli"]').first()).toBeVisible();
  await expect(log.locator('tr[data-actor="mcp"]')).toHaveCount(0);
  await log.getByRole("button", { name: "All", exact: true }).click();

  // 4. Server rejection keeps pending_approval unchanged and displays the reason.
  const approveCard = page.getByTestId(`approval-card-${runApproveId}`);
  await expect(approveCard).toBeVisible();
  await expect(approveCard).toHaveAttribute("data-run-status", "pending_approval");
  await expect(approveCard).toContainText("num_envs");
  await expect(approveCard).toContainText("512");

  await approveCard.getByRole("button", { name: "Approve", exact: true }).click();
  await expect(approveCard.getByRole("alert")).toContainText("INVALID_APPROVAL_TOKEN");
  await expect(approveCard).toHaveAttribute("data-run-status", "pending_approval");
  expect(capturedApproveActorHeader).toBe("gui");
  expect(capturedApproveToken).toBe("tok_approve_valid_123456");

  // 5. Rejecting second run records reason and transitions status to stopped (not running).
  const rejectCard = page.getByTestId(`approval-card-${runRejectId}`);
  await expect(rejectCard).toBeVisible();
  await rejectCard.getByLabel("Approval note").fill("too expensive");
  await rejectCard.getByRole("button", { name: "Reject", exact: true }).click();
  await expect(rejectCard).toHaveCount(0);
  expect(capturedRejectReason).toBe("too expensive");

  // 6. Approving first run via service transitions it out of pending_approval.
  await approveCard.getByRole("button", { name: "Approve", exact: true }).click();
  await expect(approveCard).toHaveCount(0);

  // Switch approval filter to All and verify final statuses reflect the service state.
  const queue = page.getByTestId("approval-queue");
  await queue.getByRole("button", { name: "All", exact: true }).click();
  await expect(page.getByTestId(`approval-card-${runApproveId}`)).toHaveAttribute(
    "data-run-status",
    "starting",
  );
  await expect(page.getByTestId(`approval-card-${runRejectId}`)).toHaveAttribute(
    "data-run-status",
    "stopped",
  );
  await expect(page.getByTestId(`approval-card-${runRejectId}`)).toContainText("too expensive");
});

test("Model Studio shows conflict banner when a model revision updates in the background while inspector has unsaved input", async ({
  page,
  request,
}) => {
  const project = (await (
    await request.post(`${API}/api/v1/projects`, {
      data: { name: `conflict-e2e-${Date.now()}` },
    })
  ).json()) as { id: string };

  const imported = (await (
    await request.post(`${API}/api/v1/projects/${project.id}/models`, {
      multipart: {
        name: "arm_conflict",
        created_by: "gui",
        file: {
          name: "robot.xml",
          mimeType: "application/xml",
          buffer: fs.readFileSync(fixturePath),
        },
      },
    })
  ).json()) as { model_id: string; revision_id: string };

  await page.goto(`/models/${imported.model_id}/revisions/${imported.revision_id}`);
  await expect(page.getByTestId("model-tree")).toBeVisible();

  // Select shoulder joint and type an unsaved value (do not press Enter or blur).
  await page.getByTestId("model-tree").getByRole("button", { name: "shoulder", exact: true }).click();
  const damping = page.getByTestId("inspector-damping");
  await expect(damping).toBeVisible();
  await damping.fill("0.88");

  // Agent updates the model in the background via MCP actor.
  const bgResp = await request.post(`${API}/api/v1/models/${imported.model_id}/revisions`, {
    headers: { "X-Orbit-Actor": "mcp" },
    data: {
      parent_revision_id: imported.revision_id,
      overrides: [
        { target_type: "joint", target_name: "shoulder", attribute: "damping", value: 0.35 },
      ],
      dry_run: false,
      created_by: "mcp",
    },
  });
  expect(bgResp.status()).toBe(200);
  const bgRev = (await bgResp.json()) as { revision_id: string };

  // Conflict banner MUST appear and unsaved input MUST NOT be silently overwritten.
  const banner = page.getByTestId("revision-conflict-banner");
  await expect(banner).toBeVisible({ timeout: 10_000 });
  await expect(banner).toContainText("joint.shoulder.damping");
  await expect(damping).toHaveValue("0.88");

  // Reloading latest revision switches to r2 and applies the background update.
  await banner.getByRole("button", { name: "Reload latest revision", exact: true }).click();
  await expect(banner).toHaveCount(0);
  await expect(page).toHaveURL(new RegExp(`/models/${imported.model_id}/revisions/${bgRev.revision_id}`));
  await expect(damping).toHaveValue("0.35");
});
