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

test("Task Studio creates from template, edits reward weight, validates and smokes", async ({
  page,
  request,
}) => {
  test.setTimeout(90_000);
  const projectResponse = await request.post("http://127.0.0.1:8090/api/v1/projects", {
    data: {
      name: `e2e-task-${Date.now()}`,
      description: "playwright task studio",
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
  await expect(page.getByRole("heading", { name: "New Task" })).toBeVisible();
  await expect(page.getByTestId("task-create-form")).toBeVisible();

  await page.getByLabel("Base body").fill("trunk");
  await page.getByRole("button", { name: "Create TaskRevision" }).click();

  await expect(page).toHaveURL(/\/task$/);
  await expect(page.locator('.task-nav [aria-current="page"]')).toHaveText("Setup");
  await expect(page.getByTestId("task-validation")).toBeVisible();
  await expect(page.getByRole("heading", { name: "rewards" })).toBeVisible();

  const weight = page.getByRole("spinbutton", { name: "track_lin_vel weight" });
  await weight.scrollIntoViewIfNeeded();
  await expect(weight).toBeVisible();
  await weight.fill("2.5");

  const validation = page.getByTestId("task-validation");
  await page.getByRole("button", { name: "Run validation" }).click();
  await expect(validation.getByText("✓ Valid")).toBeVisible({ timeout: 45_000 });
  await expect(validation.getByText("Observation dim", { exact: true })).toBeVisible();

  await page.getByRole("button", { name: "Run CPU smoke" }).click();
  await expect(validation.getByText(/Passed ·/)).toBeVisible({ timeout: 45_000 });
});

test("Task Studio json parameter field keeps typed text verbatim through invalid states", async ({
  page,
  request,
}) => {
  test.setTimeout(90_000);
  const projectResponse = await request.post("http://127.0.0.1:8090/api/v1/projects", {
    data: { name: `e2e-json-${Date.now()}`, description: "playwright json param typing" },
  });
  expect(projectResponse.ok()).toBeTruthy();
  const project = (await projectResponse.json()) as { id: string };

  await page.goto(`/projects/${project.id}/tasks/new`);
  await page.getByLabel("Base body").fill("trunk");
  await page.getByRole("button", { name: "Create TaskRevision" }).click();
  await expect(page).toHaveURL(/\/task$/);

  await page.getByLabel("Add events component").selectOption("reset_pose_mixture");
  const modes = page.getByLabel(/reset_pose_mixture_\d+ modes/);
  await modes.scrollIntoViewIfNeeded();
  await expect(modes).toHaveValue("");

  const text = '[{"name":"stand","weight":1}]';
  await modes.pressSequentially(text);
  await expect(modes).toHaveValue(text);
  await expect(page.getByRole("alert").filter({ hasText: "Invalid JSON" })).toHaveCount(0);

  // delete the closing bracket: invalid draft, text shown verbatim (no quotes / escapes added)
  await modes.press("End");
  await modes.press("Backspace");
  await expect(modes).toHaveValue('[{"name":"stand","weight":1}');
  await expect(modes).toHaveAttribute("aria-invalid", "true");
  await expect(page.getByRole("alert").filter({ hasText: "Invalid JSON" })).toBeVisible();
  await modes.press("Backspace");
  await expect(modes).toHaveValue('[{"name":"stand","weight":1');
  await modes.pressSequentially("}]");
  await expect(modes).toHaveValue(text);
  await expect(modes).not.toHaveAttribute("aria-invalid", "true");

  // clearing the field unsets the parameter
  await modes.fill("");
  await expect(modes).toHaveValue("");
});
