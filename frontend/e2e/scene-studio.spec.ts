import { expect, test } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("orbit.language", "en"));
});

test("Scene Studio preserves multi-obstacle rotations, independent ground X/Y, and unedited fields across save", async ({
  page,
  request,
}) => {
  const projectResponse = await request.post("http://127.0.0.1:8090/api/v1/projects", {
    data: {
      name: `e2e-scene-${Date.now()}`,
      description: "playwright scene studio integrity",
    },
  });
  expect(projectResponse.ok()).toBeTruthy();
  const project = (await projectResponse.json()) as { id: string };

  await page.goto(`/projects/${project.id}/tasks/new`);
  await page.getByLabel("Base body").fill("trunk");
  await page.getByRole("button", { name: "Create TaskRevision" }).click();
  await expect(page).toHaveURL(/\/tasks\/([^/]+)\/revisions\/([^/]+)\/task$/);

  const match = page.url().match(/\/tasks\/([^/]+)\/revisions\/([^/]+)\/task$/);
  expect(match).not.toBeNull();
  const [, taskId, initialRevisionId] = match!;

  const richScene = {
    ground: { size_x: 16, size_y: 12, friction: 1.0 },
    robot_init: {
      position: { x: 0.2, y: -0.3, z: 0.4 },
      orientation: { w: 0.9659258, x: 0, y: 0, z: 0.258819 },
      joint_positions: { fl_hip: 0.1 },
    },
    obstacles: [
      {
        name: "step_1",
        position: { x: 1.0, y: 0.0, z: 0.05 },
        half_extents: { x: 0.3, y: 0.6, z: 0.05 },
        orientation: { w: 0.9238795, x: 0.0, y: 0.0, z: 0.3826834 },
      },
      {
        name: "ramp_2",
        position: { x: 2.2, y: -0.5, z: 0.08 },
        half_extents: { x: 0.4, y: 0.5, z: 0.08 },
        orientation: { w: 0.9807853, x: 0.1950903, y: 0.0, z: 0.0 },
      },
      {
        name: "block_3",
        position: { x: 3.5, y: 0.4, z: 0.12 },
        half_extents: { x: 0.25, y: 0.25, z: 0.12 },
        orientation: { w: 0.7071068, x: 0.0, y: 0.7071068, z: 0.0 },
      },
      {
        name: "beam_4",
        position: { x: 4.8, y: -0.2, z: 0.06 },
        half_extents: { x: 0.5, y: 0.15, z: 0.06 },
        orientation: { w: 0.8660254, x: 0.0, y: 0.0, z: -0.5 },
      },
      {
        name: "platform_5",
        position: { x: 6.0, y: 0.3, z: 0.15 },
        half_extents: { x: 0.6, y: 0.6, z: 0.15 },
        orientation: { w: 0.5, x: 0.5, y: 0.5, z: 0.5 },
      },
    ],
    target: {
      mode: "position",
      position: { x: 8.5, y: 1.2, z: 0.4 },
      direction: null,
    },
    reset: { fall_height: 0.12, max_episode_steps: 1000 },
    physics: { gravity: { x: 0.05, y: -0.02, z: -9.81 }, timestep: 0.005 },
    randomization: {
      friction_range: [0.6, 1.3],
      gravity_z_range: [-10.2, -9.4],
      robot_xy_range: [-0.3, 0.3],
    },
  };

  const seedResponse = await request.post(
    `http://127.0.0.1:8090/api/v1/tasks/${taskId}/revisions`,
    {
      data: {
        parent_revision_id: initialRevisionId,
        scene: richScene,
      },
    },
  );
  expect(seedResponse.ok()).toBeTruthy();
  const seeded = (await seedResponse.json()) as { revision_id: string };

  await page.goto(`/projects/${project.id}/tasks/${taskId}/revisions/${seeded.revision_id}/scene`);
  await expect(page.getByTestId("scene-form")).toBeVisible();
  await expect(page.getByTestId("ground-friction-notice")).toBeVisible();
  await expect(page.getByTestId("ground-friction-warning")).toHaveCount(0);

  await expect(page.locator('input[name="ground.friction"]')).toHaveValue("1");
  await expect(page.locator('input[name="ground.size_x"]')).toHaveValue("16");
  await expect(page.locator('input[name="ground.size_y"]')).toHaveValue("12");
  for (let i = 0; i < 5; i += 1) {
    await expect(page.getByTestId(`scene-obstacle-${i}`)).toBeVisible();
    await expect(page.getByTestId(`obstacle-orientation-${i}`)).toBeVisible();
  }
  const preserved = page.getByTestId("scene-preserved-fields");
  await expect(preserved).toContainText("[-10.2, -9.4]");
  await expect(preserved).toContainText("[-0.3, 0.3]");
  await expect(preserved).toContainText("position (8.5, 1.2, 0.4)");

  // Changing static friction away from 1.0 surfaces the mjlab_warp warning.
  const frictionInput = page.locator('input[name="ground.friction"]');
  await frictionInput.fill("0.8");
  await expect(page.getByTestId("ground-friction-warning")).toBeVisible();
  await frictionInput.fill("1");
  await expect(page.getByTestId("ground-friction-warning")).toHaveCount(0);

  // Blank numeric input is rejected client-side without submitting NaN.
  const timestepInput = page.locator('input[name="physics.timestep"]');
  const beforeUrl = page.url();
  await timestepInput.fill("");
  await page.getByRole("button", { name: "Save scene revision" }).click();
  await expect(page.getByRole("alert")).toBeVisible();
  await expect(page).toHaveURL(beforeUrl);

  await page.locator(".scene-picker button").nth(3).hover();
  await expect(page.getByTestId("scene-obstacle-3")).toHaveAttribute("data-hover", "true");
  await page.locator(".scene-picker button").nth(3).click();
  await expect(page.getByTestId("scene-obstacle-3")).toHaveAttribute("data-selected", "true");
  await page.locator('input[name="obstacle.1.name"]').focus();
  await expect(page.locator(".scene-picker button").nth(1)).toHaveAttribute("aria-pressed", "true");

  // Valid edit to timestep saves cleanly while preserving all 5 obstacles, rotations, ground X/Y, and extra fields.
  await timestepInput.fill("0.002");
  await page.getByRole("button", { name: "Save scene revision" }).click();
  await expect(page).not.toHaveURL(beforeUrl);

  const savedMatch = page.url().match(/\/revisions\/([^/]+)\/scene$/);
  expect(savedMatch).not.toBeNull();
  const savedRevisionId = savedMatch![1];

  const verifyResponse = await request.get(
    `http://127.0.0.1:8090/api/v1/tasks/${taskId}/revisions/${savedRevisionId}`,
  );
  expect(verifyResponse.ok()).toBeTruthy();
  const savedRevision = (await verifyResponse.json()) as { scene: typeof richScene };
  expect(savedRevision.scene).toEqual({
    ...richScene,
    physics: { ...richScene.physics, timestep: 0.002 },
  });
});
