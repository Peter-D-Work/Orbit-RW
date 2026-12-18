import { expect, test } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("orbit.language", "en"));
});

test("workspace retains projects and supports project management on narrow screens", async ({ page }) => {
  const name = "Orbital Arm " + String(Date.now()).slice(-4);
  await page.goto("/");
  await page.getByLabel("Project name").fill(name);
  await page.getByRole("button", { name: "Create" }).click();
  const link = page.getByRole("link", { name, exact: true });
  await expect(link).toBeVisible();
  await page.reload();
  await expect(link).toBeVisible();
  const projectRow = page.locator(".ws-list-item").filter({ has: link });
  await projectRow.hover();
  await expect(projectRow.getByRole("link")).toHaveCount(1);
  for (const name of ["Rename", "Archive"]) {
    await expect(projectRow.getByRole("button", { name })).toHaveCSS("color", "rgb(23, 23, 27)");
  }
  await page.screenshot({ path: "test-results/home.png" });
  await projectRow.click({ position: { x: 18, y: 24 } });
  await expect(page.getByRole("heading", { name: "Model library" })).toBeVisible();
  const overviewUrl = page.url();
  const nav = page.locator(".project-sections");
  await expect(nav.getByRole("link")).toHaveCount(5);
  await nav.getByRole("link", { name: "Tasks", exact: true }).click();
  await expect(page.locator(".ws-tasks")).toBeVisible();
  await expect(page.locator(".project-title")).toHaveCount(0);
  await nav.getByRole("link", { name: "Models", exact: true }).click();
  await expect(page.locator(".ws-tasks")).toHaveCount(0);
  await expect(page.locator("#project-models")).toBeVisible();
  await page.goBack();
  await expect(nav.getByRole("link", { name: "Tasks", exact: true })).toHaveAttribute("aria-current", "page");
  await page.locator(".project-link").click();
  await expect(page).toHaveURL(overviewUrl);
  await expect(page.getByText(/No models yet/)).toBeVisible();
  await expect(page.getByRole("button", { name: "Import" })).toBeDisabled();
  await page.getByLabel("MJCF file").setInputFiles("../backend/tests/fixtures/mjcf/arm/robot.xml");
  await page.getByRole("button", { name: "Import" }).click();
  await expect(page.getByText("Open Model Studio")).toBeVisible();
  await expect(page.locator(".ws-counts strong").first()).toHaveText("1");
  await page.screenshot({ path: "test-results/overview.png", fullPage: true });
  await page.getByText("Open Model Studio").click();
  const tree = page.getByTestId("model-tree");
  await tree.getByRole("button", { name: "shoulder", exact: true }).click();
  await expect(page.getByTestId("inspector-name")).toHaveText("shoulder");
  await page.getByLabel("Collision").check();
  await page.evaluate(() => document.fonts.ready);
  await page.screenshot({ path: "test-results/studio.png" });
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
  await page.screenshot({ path: "test-results/studio-mobile.png", fullPage: true });
  const damping = page.getByRole("spinbutton", { name: "Damping" });
  await damping.fill("0.15");
  await damping.press("Enter");
  await expect(page.getByTestId("revision-history").getByRole("button", { name: "r2" })).toBeVisible();
  await tree.getByRole("button", { name: "shoulder", exact: true }).click();
  await expect(damping).toHaveValue("0.15");
  await page.getByRole("link", { name: "Back to project", exact: true }).click();
  await expect(page).toHaveURL(overviewUrl);
  await expect(page.getByRole("table").getByText("Open Model Studio")).toHaveCount(2);
  await page.setViewportSize({ width: 360, height: 800 });
  await expect(page.getByRole("heading", { name })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(360);
  await page.screenshot({ path: "test-results/overview-mobile.png", fullPage: true });
  page.once("dialog", dialog => dialog.accept());
  await page.getByRole("button", { name: "Archive" }).click();
  await expect(page.locator(".ws-counts strong").first()).toHaveText("0");
  await page.getByRole("link", { name: "Projects", exact: true }).click();
  const renamed = name + " B";
  page.once("dialog", dialog => dialog.accept(renamed));
  await page.getByRole("listitem").filter({ hasText: name }).getByText("Rename").click();
  const row = page.getByRole("listitem").filter({ hasText: renamed });
  await expect(row).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(360);
  page.once("dialog", dialog => dialog.accept());
  await row.getByText("Archive").click();
  await expect(row).toHaveCount(0);
});

test("unknown project links provide a way back to projects", async ({ page }) => {
  await page.goto("/projects/prj_00000000000000000000000000");
  await expect(page.getByRole("alert")).toBeVisible();
  await page.screenshot({ path: "test-results/error.png" });
  await page.getByText("Back to projects").click();
  await expect(page.getByLabel("Project name")).toBeVisible();
});
