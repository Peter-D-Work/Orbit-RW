import { expect, test } from "@playwright/test";

const id = "prj_00000000000000000000000000";
const tasks = ["恒速巡航行走","平地行走","起伏地形","单脚平衡","平地站立恢复","平地行走加恢复"].map((label,i) => ({
  name: "hd1910-" + ["cruise","flat","rough","single-leg","standup","velstand"][i] + " · " + label,
  task_id: "task_" + i, latest_revision_id: "rev_" + i, latest_revision_number: i ? 3 : 4,
}));
const experiments = tasks.map((task,i) => ({
  id: "exp_" + i, name: ["Cruise","Flat","Rough","Single Leg","Stand Up","VelStand"][i] + " · HD1910",
  task_revision_id: i ? task.latest_revision_id : "rev_previous", num_envs: 2048, max_iterations: 16000,
}));
const overview = {project: {id, name:"MicroDuck HD1910", description:"Local HD1910 model and six task revisions."},
  counts: {models:1,tasks:6,experiments:6}, running_experiments:1};
const models = [{id:"mdl_01",name:"MicroDuck HD1910",revisions:[{id:"mr_1",revision_number:1,validation_status:"valid"}],
  readiness:{files_archived:true,mujoco_compile_ok:true,cpu_simulation_ready:true,mjlab_warp_compatible:true,task_configured:true}}];

for (const chinese of [true, false]) {
  test("project navigation preserves task revisions and active runs · " + (chinese ? "zh" : "en"), async ({ page }) => {
    const errors: string[] = [];
    page.on("pageerror", e => errors.push(e.message));
    page.on("console", msg => { if (msg.type() === "error") errors.push(msg.text()); });
    await page.addInitScript(zh => localStorage.setItem("orbit.language", zh ? "zh-CN" : "en"), chinese);
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.route("**/api/v1/**", async route => {
      const path = new URL(route.request().url()).pathname;
      const ok = (json: unknown) => route.fulfill({ json });
      if (path.endsWith("/tasks")) return ok(tasks);
      if (path.endsWith("/models")) return ok(models);
      if (path.endsWith("/experiments")) return ok(experiments);
      if (path.endsWith("/runs")) return ok(path.includes("/exp_0/") ?
        [{id:"run_1",status:"paused",kind:"train",created_at:"2026-12-18T10:00:00Z"},
         {id:"run_2",status:"completed",kind:"smoke",created_at:"2026-12-17T10:00:00Z"}] : []);
      if (path.endsWith("/rev_previous")) return ok({revision_number:3, name:tasks[0].name});
      if (path.endsWith("/rev_0")) return ok({parent_revision_id:"rev_previous"});
      if (path.endsWith("/policies") || path.endsWith("/checkpoints")) return ok([]);
      if (path.endsWith("/" + id)) return ok(overview);
      return ok({});
    });
    const nav = page.locator(".project-sections");
    const capture = async (name: string) => {
      await page.mouse.move(0,0);
      await page.evaluate(async () => {
        await document.fonts.ready;
        await Promise.all(document.getAnimations().map(animation => animation.finished.catch(() => {})));
      });
      await page.screenshot({ path: "test-results/" + name + (chinese ? "" : "-en") + ".png" });
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(1440);
    };
    await page.goto("/projects/" + id);
    await expect(nav.locator("strong")).toHaveText(["1","6","6","1","0"]);
    await expect(nav.locator(".deck-mark")).toHaveCount(5);
    await expect(page.locator(".feature-link")).toHaveAttribute("href", "/models/mdl_01/revisions/mr_1");
    await expect(page.locator(".studio-bar .project-nav")).toHaveCount(0);
    await capture("project");
    // A document navigation would remount the bar and briefly reset the counts.
    const bar = await nav.elementHandle();
    for (let index = 0; index < 4; index++) {
      await nav.getByRole("link").nth(index).click();
      await nav.getByRole("link").nth(4).click();
      await expect(page.getByTestId("policy-library")).toBeVisible();
      await expect(page).toHaveURL(/\/policies$/);
      expect(await bar!.evaluate(node => node.isConnected)).toBe(true);
      await page.goBack();
      await expect(nav.getByRole("link").nth(index)).toHaveAttribute("aria-current", "page");
    }
    for (const [index, section] of ["models","tasks","experiments","training","policies"].entries()) {
      const tab = nav.getByRole("link").nth(index);
      await tab.click();
      await expect(tab).toHaveAttribute("aria-current", "page");
      await expect(page.locator(".project-title")).toHaveCount(0);
      if (section === "models") {
        await expect(page.getByRole("table")).toBeVisible();
      } else if (section === "tasks") {
        await expect(page.locator(".task-cards li")).toHaveCount(6);
        await expect(page.locator(".task-steps").first().getByRole("link")).toHaveCount(6);
        await expect(page.locator(".task-steps a").first()).toHaveAttribute("href", /task_0\/revisions\/rev_0\/task$/);
        await expect(page.locator(".task-steps a").nth(1)).toHaveAttribute("href", /task_0\/revisions\/rev_0\/scene$/);
      } else if (section === "experiments") {
        await expect(page.locator(".project-browser > .hub-entries a.hub-row").first()).toHaveAttribute("href", /rev_previous\/training\?experiment=exp_0$/);
      } else if (section === "training") {
        const run = page.locator(".project-browser > .hub-entries a.hub-row");
        await expect(run).toHaveCount(1);
        await expect(run).toHaveAttribute("href", /rev_previous\/training\?experiment=exp_0&run=run_1$/);
      } else {
        await expect(page.getByTestId("policy-library")).toBeVisible();
        await expect(nav.locator("strong")).toHaveText(["1","6","6","1","0"]);
      }
      await capture("hub-" + section);
      if (section === "experiments") {
        await page.locator(".project-browser button[aria-haspopup=dialog]").click();
        const picker = page.getByRole("dialog");
        await expect(picker.getByRole("link")).toHaveCount(6);
        await expect(picker.getByRole("link").first()).toHaveAttribute("href", /rev_0\/training\?new=1$/);
        await page.keyboard.press("Escape");
        await expect(picker).toBeHidden();
      }
      if (section === "tasks") {
        await nav.getByRole("link").first().click();
        const openImport = page.locator("#project-models [aria-haspopup=dialog]");
        await openImport.click();
        await page.locator(".ws-import-form input:not([type=file])").fill("draft");
        await page.keyboard.press("Escape");
        await nav.getByRole("link").nth(1).click();
        await nav.getByRole("link").first().click();
        await openImport.click();
        await expect(page.locator(".ws-import-form input:not([type=file])")).toHaveValue("draft");
        await page.keyboard.press("Escape");
      }
    }
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.setViewportSize({ width: 390, height: 844 });
    await nav.getByRole("link").nth(1).click();
    await expect(page.locator(".ws-task")).toHaveCount(6);
    await page.locator(".ws-tasks .hub-heading a").focus();
    await page.keyboard.press("Tab");
    await expect(page.locator(".ws-task a").first()).toBeFocused();
    await expect(page.locator(".ws-task a").first()).toHaveCSS("outline-style","solid");
    expect(await page.evaluate(() => document.getAnimations().length)).toBe(0);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
    expect(errors).toEqual([]);
  });
}
