import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { expect, test } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("orbit.language", "en"));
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
  await expect(page.getByRole("heading", { name: "Training Studio" })).toBeVisible();
  await expect(page.getByTestId("training-studio")).toBeVisible();

  const create = page.getByRole("button", { name: "Create experiment" });
  await expect(create).toBeEnabled({ timeout: 15_000 });
  await create.click();
  await expect(page.getByRole("button", { name: /envs ·/ })).toBeVisible({ timeout: 15_000 });
  await expect(page.getByRole("button", { name: "Smoke Run" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Start training" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Pause" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Resume" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Stop" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Compare experiments" })).toBeVisible();
});
