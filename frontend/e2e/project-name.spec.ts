import { expect, test } from "@playwright/test";

test("both project names stay stable through a delayed overview request", async ({ page }) => {
  const id = "prj_00000000000000000000000000";
  const project = { id, name: "MicroDuck HD1910", updated_at: "2026-12-18T10:00:00Z" };
  let requests = 0;
  let release!: () => void;
  const hold = () => new Promise<void>(resolve => { release = resolve; });
  let gate = hold();
  await page.route("**/api/v1/**", async route => {
    const path = new URL(route.request().url()).pathname;
    if (path.endsWith("/projects")) return route.fulfill({ json: [project] });
    if (!path.endsWith("/" + id)) return route.fulfill({ json: [] });
    requests++;
    await gate;
    return route.fulfill({ json: {
      project, counts: { models: 0, tasks: 0, experiments: 0 }, running_experiments: 0,
    } });
  });
  await page.goto("/");
  await page.getByRole("link", { name: project.name }).click();
  const titles = page.locator(".project-link, .project-title h1");
  await expect.poll(() => requests).toBe(1);
  await expect(titles).toHaveText([project.name, project.name]);
  release();
  await expect(page.locator(".feature-panel")).toBeVisible();
  expect(requests).toBe(1);

  await page.evaluate(() => sessionStorage.clear());
  gate = hold();
  await page.reload();
  await expect.poll(() => requests).toBe(2);
  await expect(titles).toHaveText(["", ""]);
  await expect(titles.locator(".name-placeholder")).toHaveCount(2);
  release();
  await expect(titles).toHaveText([project.name, project.name]);
  expect(requests).toBe(2);
});
