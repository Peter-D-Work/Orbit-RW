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

test("Evaluation Lab is reachable from Task nav", async ({ page, request }) => {
  test.setTimeout(90_000);
  const projectResponse = await request.post("http://127.0.0.1:8090/api/v1/projects", {
    data: {
      name: `e2e-eval-${Date.now()}`,
      description: "playwright evaluation lab",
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

  await page.getByRole("link", { name: "Evaluation" }).click();
  await expect(page.locator('.task-nav [aria-current="page"]')).toHaveText("Evaluation");
  await expect(page.getByTestId("evaluation-lab")).toBeVisible();
  await expect(page.getByRole("button", { name: "Run evaluation" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Export ONNX bundle" })).toBeVisible();
});
