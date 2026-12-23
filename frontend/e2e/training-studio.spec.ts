import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { expect, test } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => {
    if (!localStorage.getItem("orbit.language")) localStorage.setItem("orbit.language", "en");
  });
});

const fixturePath = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../backend/tests/fixtures/mjcf/quadruped/robot.xml",
);

test("Training Studio creates an experiment and exposes smoke/train controls", async ({
  page,
  request,
}) => {
  test.setTimeout(90_000);
  const projectResponse = await request.post("http://127.0.0.1:8090/api/v1/projects", {
    data: {
      name: `e2e-train-${Date.now()}`,
      description: "playwright training studio",
    },
  });
  expect(projectResponse.ok()).toBeTruthy();
  const project = (await projectResponse.json()) as { id: string };

  const importResponse = await request.post(
    `http://127.0.0.1:8090/api/v1/projects/${project.id}/models`,
    {
      multipart: {
        name: "quad",
        created_by: "gui",
        file: {
          name: "robot.xml",
          mimeType: "application/xml",
          buffer: fs.readFileSync(fixturePath),
        },
      },
    },
  );
  expect(importResponse.status()).toBe(201);

  await page.goto(`/projects/${project.id}/tasks/new`);
  await page.getByLabel("Base body").fill("trunk");
  await page.getByRole("button", { name: "Create TaskRevision" }).click();
  await expect(page).toHaveURL(/\/task$/);

  await page.getByRole("link", { name: "Training" }).click();
  await expect(page.locator('.task-nav [aria-current="page"]')).toHaveText("Training");
  await expect(page.getByTestId("training-studio")).toBeVisible();

  await page.getByRole("button", { name: "New experiment" }).click();
  const create = page.getByRole("button", { name: "Create experiment" });
  await expect(create).toBeEnabled({ timeout: 15_000 });
  await create.click();
  await expect(page.getByText(/envs ·/)).toBeVisible({ timeout: 15_000 });
  await expect(page.getByRole("button", { name: "Smoke Run" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Start training" })).toBeVisible();
  await expect(page.getByText("Start a run to collect metrics.")).toBeVisible();
  await expect(create).toHaveCount(0);
  await page.getByRole("button", { name: "Experiments", exact: true }).click();
  await expect(page.getByRole("button", { name: "New experiment" })).toBeVisible();
  await page.getByRole("button", { name: /envs ·/ }).click();
  await expect(page.getByRole("heading", { name: "Live metrics" })).toBeVisible();
});

test("distillation start collects and posts the shared start fields", async ({ page }) => {
  const experiment = {
    id: "exp_distill",
    name: "Distill · Arm",
    model_revision_id: "mrev_1",
    task_revision_id: "rev_3",
    algorithm_profile_id: "distillation_default",
    num_envs: 64,
    max_iterations: 5,
  };
  const teachers = [
    { id: "par_walk", name: "Walk", frozen: true, observation_contract: { policy_id: "walk_teacher", declared_dimension: 1 } },
    { id: "par_recovery", name: "Recovery", frozen: true, observation_contract: { policy_id: "recovery_teacher", declared_dimension: 2 } },
  ];
  const rule = {
    experts: [
      { expert_id: "walk_teacher", priority: 20, observation_contract_id: "walk_teacher", selection: { type: "threshold", field: "q", op: "lt", value: 10 } },
      { expert_id: "recovery_teacher", priority: 10, observation_contract_id: "recovery_teacher", selection: { type: "threshold", field: "qd", op: "gt", value: -10 } },
    ],
    no_match_policy: { strategy: "none" },
  };
  let posted: Record<string, unknown> | null = null;
  await page.route("**/api/v1/**", async route => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    const ok = (json: unknown) => route.fulfill({ json });
    if (path.endsWith("/revisions/rev_3")) return ok({ name: "Arm", revision_number: 1 });
    if (path.endsWith("/models")) return ok([{ name: "Arm", revisions: [{ id: "mrev_1", revision_number: 1 }] }]);
    if (path.endsWith("/algorithm-profiles")) return ok({
      algorithm: ["rsl_rl_ppo", "distillation"],
      registry: [],
      profiles: [{ id: "distillation_default", algorithm: "distillation", hyperparameters: {}, implemented: true }],
    });
    if (path.endsWith("/teachers")) return ok(teachers);
    if (path.endsWith("/experiments")) return ok([experiment]);
    if (path.endsWith("/runs") && request.method() === "POST") {
      posted = request.postDataJSON() as Record<string, unknown>;
      return ok({ id: "run_distill", experiment_spec_id: experiment.id, status: "running", kind: "smoke", created_at: "2026-12-21T10:00:00Z", spec_snapshot: {} });
    }
    if (path.endsWith("/runs")) return ok([]);
    if (path.endsWith("/metrics")) return ok({
      run: { id: "run_distill", experiment_spec_id: experiment.id, status: "running", kind: "smoke", created_at: "2026-12-21T10:00:00Z", spec_snapshot: {} },
      metrics: [], log_tail: [], resources: {}, checkpoints: [],
    });
    return ok({ project: { name: "Arm" } });
  });
  await page.goto("/projects/prj_1/tasks/task_1/revisions/rev_3/training?experiment=exp_distill");
  await expect(page.getByRole("heading", { name: "Distillation start" })).toBeVisible();
  await page.getByLabel("Expert id").nth(0).fill("walk_teacher");
  await page.getByLabel("Teacher artifact").nth(0).selectOption("par_walk");
  await page.getByLabel("Expert id").nth(1).fill("recovery_teacher");
  await page.getByLabel("Teacher artifact").nth(1).selectOption("par_recovery");
  await page.getByLabel("Expert rule JSON").fill(JSON.stringify(rule));
  await page.getByLabel("Warm start checkpoint").fill("ckpt_student");
  await page.getByRole("button", { name: "Smoke Run" }).click();
  await expect.poll(() => posted).not.toBeNull();
  expect(posted).toEqual({
    kind: "smoke",
    created_by: "gui",
    teachers: [
      { expert_id: "walk_teacher", policy_artifact_id: "par_walk" },
      { expert_id: "recovery_teacher", policy_artifact_id: "par_recovery" },
    ],
    expert_rule_config: rule,
    warm_start_checkpoint_id: "ckpt_student",
  });
});

test("dashboard scopes runs to the revision and compares the selected curves", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  const experiments = [
    { id: "exp_1", name: "VelStand · HD1910", model_revision_id: "mr_1", task_revision_id: "rev_3", num_envs: 2048, max_iterations: 16000 },
    { id: "exp_2", name: "Previous revision", task_revision_id: "rev_2" },
  ];
  const runs = ["running", "failed", "completed", "pending_approval"].map((status, i) => ({
    id: "run_012345678" + i, experiment_spec_id: "exp_1", status, kind: "train",
    created_at: "2026-12-18T10:00:00Z",
    spec_snapshot: i === 1 ? { _runtime: {error: "INVALID_ACTION", error_target: "actions"} } : {},
  }));
  const samples = Array.from({length: 63}, (_, i) => ({
    iteration: 12000 + i, reward: Math.min(126, 14 + 3*i) + Math.sin(i/2), episode_length: i*2, fps: 15360-i,
  }));
  await page.route("**/api/v1/**", async route => {
    const path = new URL(route.request().url()).pathname;
    const ok = (json: unknown) => route.fulfill({ json });
    if (path.endsWith("/revisions/rev_3")) return ok({ name: "HD1910 · VelStand", revision_number: 3 });
    if (path.endsWith("/models")) return ok([{ name: "HD1910", revisions: [{ id: "mr_1", revision_number: 1 }] }]);
    if (path.endsWith("/checkpoints")) return ok([1, 0].map(i => ({
      experiment_id: "exp_1", experiment_name: experiments[0].name, task_revision_id: "rev_3", run_id: runs[i].id,
      checkpoint: { id: "ckpt_" + i, iteration: 12000 + i },
    })));
    if (path.endsWith("/evaluations")) return ok([]);
    if (path.endsWith("/algorithm-profiles")) return ok({
      algorithm: ["rsl_rl_ppo", "distillation"],
      registry: [],
      profiles: [{ id: "ppo_default", algorithm: "rsl_rl_ppo", hyperparameters: {}, implemented: true }],
    });
    if (path.endsWith("/teachers")) return ok([]);
    if (path.endsWith("/experiments")) return ok(experiments);
    if (path.endsWith("/runs")) return ok(runs);
    if (path.endsWith("/metrics")) {
      const run = runs.find(item => path.includes(item.id))!;
      return ok({run, metrics: run.status === "running" ? samples : [], log_tail: [], resources: {
        cpu: {load1: 2.3, load5: 2.14, load15: 1.92, cores: 16}, memory: {total_kib: 7937924, available_kib: 4200000},
        gpu: {devices: [{name: "NVIDIA GeForce RTX 4060", temperature_c: 54, utilization_pct: 64, memory_used_mib: 4500, memory_total_mib: 8192}]},
      }, checkpoints: [{id: "ckpt_12000", iteration: 12000, verified_finite: true}]});
    }
    if (path.endsWith("/compare")) {
      expect(route.request().postDataJSON().run_ids).toEqual([runs[0].id, runs[2].id]);
      return ok({runs: [], curves: [{run_id: runs[2].id,
        metrics: samples.map((sample,i) => ({...sample, reward: sample.reward*.7 - Math.cos(i/3)*7}))}]});
    }
    return ok({project: {name: "HD1910 · Robotics"}});
  });
  await page.goto("/projects/prj_1/tasks/task_1/revisions/rev_3/training?new=1");
  await expect(page.getByRole("button", { name: "Create experiment" })).toBeVisible();
  await page.getByRole("button", { name: "Experiments", exact: true }).click();
  await expect(page).toHaveURL(/rev_3\/training$/);
  await expect(page.getByRole("button", { name: /VelStand/ })).toBeVisible();
  await expect(page.getByText("Previous revision")).toHaveCount(0);
  await page.getByRole("button", { name: /VelStand/ }).click();
  const button = (name: string) => page.getByRole("button", { name, exact: true });
  await expect(button("Pause")).toBeEnabled();
  await expect(page.locator(".back-tasks")).toHaveAttribute("href", "/projects/prj_1#tasks");
  await expect(page.locator(".back-runs")).toHaveAttribute("href", "/projects/prj_1#training");
  await expect(page.locator(".project-link")).toHaveAttribute("href", "/projects/prj_1");
  await expect(page.locator(".task-experiment h2")).toHaveText(experiments[0].name);
  await page.locator(".task-nav").getByRole("link", { name: "Evaluation" }).click();
  await expect(page.locator(".back-tasks")).toHaveAttribute("href", "/projects/prj_1#tasks");
  await expect(page.locator(".experiment-choice[aria-pressed=true]")).toContainText("12000");
  await expect(page.locator(".task-experiment code")).toHaveAttribute("title", runs[0].id);
  await page.locator(".experiment-choice").filter({ hasText: "12001" }).click();
  await expect(page.locator(".task-experiment code")).toHaveAttribute("title", runs[1].id);
  await page.locator(".task-nav").getByRole("link", { name: "Training" }).click();
  await expect(page).toHaveURL(/training\?experiment=exp_1&run=run_0123456781$/);
  await expect(page.getByRole("alert")).toContainText("INVALID_ACTION");
  await page.locator(".task-nav").getByRole("link", { name: "Evaluation" }).click();
  await expect(page.locator(".experiment-choice[aria-pressed=true]")).toContainText("12001");
  await page.locator(".experiment-choice").filter({ hasText: "12000" }).click();
  await page.locator(".task-nav").getByRole("link", { name: "Training" }).click();
  await expect(page).toHaveURL(/training\?experiment=exp_1&run=run_0123456780$/);
  await expect(button("Pause")).toBeEnabled();
  await expect(button("Resume")).toBeDisabled();
  await expect(button("Stop")).toBeEnabled();
  await page.getByLabel("Compare with").selectOption(runs[2].id);
  await expect(button("New experiment")).toHaveCount(0);
  await expect(page.locator(".resource-card strong")).toHaveText(["64%", "2.30", "3.6"]);
  await expect(page.locator(".plot polyline")).toHaveCount(2);
  await expect(page.locator(".plot polyline").first()).toHaveAttribute("vector-effect","non-scaling-stroke");
  for (const tick of await page.locator(".plot .x-tick, .plot .y-tick").all()) {
    expect((await tick.boundingBox())!.height).toBeLessThan(22);
  }
  const hoverAt = async (fraction: number) => {
    const box = (await page.getByRole("slider").boundingBox())!;
    await page.mouse.move(box.x + box.width * fraction, box.y + box.height / 2);
  };
  const tooltip = page.getByRole("tooltip");
  await hoverAt(0.5);
  await expect(tooltip).toContainText("Iteration 12031");
  await expect(tooltip.locator("strong").first()).toHaveText(samples[31].reward.toPrecision(5));
  await expect(tooltip.locator("strong")).toHaveCount(2);
  for (const metric of ["Episode length", "FPS", "Reward"]) {
    await page.locator(".training-tiles button").filter({ hasText: metric }).click();
    await hoverAt(0.94);
    await expect(tooltip).toContainText("Iteration 12058 · " + metric);
    const tip = (await tooltip.boundingBox())!;
    const cursor = (await page.locator(".plot-cursor").boundingBox())!;
    expect(tip.x + tip.width).toBeLessThan(cursor.x);
  }
  await page.mouse.move(0, 0);
  await expect(tooltip).toHaveCount(0);
  await page.getByRole("slider").press("ArrowLeft");
  await expect(page.getByRole("slider")).toHaveAttribute("aria-valuenow","12061");
  await page.getByRole("slider").blur();
  await hoverAt(0.34);
  await page.screenshot({ path: "test-results/run-comparison.png", animations: "disabled" });
  await button("Settings").click();
  await page.getByRole("radio", {name:"简体中文"}).check();
  await page.keyboard.press("Escape");
  await button("设置").blur();
  await hoverAt(0.34);
  await expect(tooltip).toContainText("第 12021 轮");
  await page.screenshot({ path: "test-results/run-zh.png", animations: "disabled" });
  await page.setViewportSize({width:390,height:844});
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
  await page.getByRole("button", { name: /运行记录/ }).click();
  await page.locator(".run-index li button").nth(1).click();
  await expect(page.getByRole("alert")).toContainText("INVALID_ACTION");
  await expect(page.locator(".plot")).toHaveCount(0);
  await page.getByRole("button", { name: /运行记录/ }).click();
  await page.locator(".run-index li button").nth(3).click();
  await expect(page.getByRole("link", { name: /查看审批/ })).toHaveAttribute("href", "/projects/prj_1/activity");
  await expect(button("暂停")).toBeDisabled();
  await page.reload();
  await page.getByRole("button", { name: /运行记录/ }).click();
  await expect(page.locator(".run-index [aria-pressed=true]")).toContainText("0123456783");
});

test("policy links preserve the exact checkpoint and experiment", async ({ page }) => {
  const project = "prj_00000000000000000000000000";
  const policyPath = "/projects/" + project + "/policies";
  await page.route("**/api/v1/**", async route => {
    const path = new URL(route.request().url()).pathname;
    const ok = (json: unknown) => route.fulfill({ json });
    if (path.endsWith("/revisions/rev_3")) return ok({ name: "HD1910 · VelStand", revision_number: 3 });
    if (path.endsWith("/policies")) return ok([{
      policy: {id: "pol_A", name: "Walking"}, task_id: "task_1", task_revision_id: "rev_3",
      checkpoint_id: "ckpt_B", experiment_id: "exp_B", experiment_name: "Experiment B",
      latest_evaluation_id: "ev_1", status: "evaluated", downloads: {},
    }]);
    if (path.endsWith("/teachers")) return ok([]);
    if (path.endsWith("/checkpoints")) return ok(["A","B"].map((key,i) => ({
      experiment_name: "Experiment " + key, task_revision_id: "rev_3", checkpoint: { id: "ckpt_" + key, iteration: 100+i },
    })));
    if (path.endsWith("/experiments")) return ok(["A","B"].map(key => ({
      id: "exp_" + key, name: "Experiment " + key, task_revision_id: "rev_3", num_envs: 32, max_iterations: 200,
    })));
    if (/\/(models|runs|evaluations)$/.test(path)) return ok([]);
    return ok({ project: { name: "Project" } });
  });
  await page.goto(policyPath);
  await page.getByRole("link", {name:"Open evaluation"}).click();
  await expect(page.getByRole("button", { name: /Experiment B/ })).toHaveAttribute("aria-pressed", "true");
  await page.goto(policyPath);
  await page.getByRole("link", {name:"Continue training"}).click();
  await expect(page.getByRole("heading", {name: "Experiment B"})).toBeVisible();
});
