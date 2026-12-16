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

test("Model Studio loads arm fixture, toggles layers, and selects a tree node", async ({
  page,
  request,
}) => {
  const projectResponse = await request.post("http://127.0.0.1:8090/api/v1/projects", {
    data: {
      name: `e2e-arm-${Date.now()}`,
      description: "playwright smoke",
    },
  });
  expect(projectResponse.ok()).toBeTruthy();
  const project = (await projectResponse.json()) as { id: string };

  const importResponse = await request.post(
    `http://127.0.0.1:8090/api/v1/projects/${project.id}/models`,
    {
      multipart: {
        name: "arm",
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
  const revision = (await importResponse.json()) as {
    model_id: string;
    revision_id: string;
    validation_status: string;
  };
  expect(revision.validation_status).toBe("valid");

  const studioPath = `/models/${revision.model_id}/revisions/${revision.revision_id}`;
  await page.goto(studioPath);

  await expect(page).toHaveURL(new RegExp(`/models/${revision.model_id}/revisions/${revision.revision_id}`));
  await expect(page.getByRole("heading", { name: "Model Studio" })).toBeVisible();
  await expect(page.getByTestId("model-tree")).toBeVisible();
  await expect(page.getByText("Loading…")).toHaveCount(0);

  const visual = page.getByRole("checkbox", { name: "Visual" });
  const collision = page.getByRole("checkbox", { name: "Collision" });
  await expect(visual).toBeChecked();
  await expect(collision).toBeChecked();

  await visual.uncheck();
  await expect(visual).not.toBeChecked();
  await visual.check();
  await expect(visual).toBeChecked();

  await collision.uncheck();
  await expect(collision).not.toBeChecked();
  await collision.check();
  await expect(collision).toBeChecked();

  const tree = page.getByTestId("model-tree");
  await tree.getByRole("button", { name: "base", exact: true }).click();
  await expect(page.getByTestId("inspector-name")).toHaveText("base");
});
