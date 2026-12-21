import { expect, test } from "@playwright/test";

test("language changes preserve drafts and persist across workspace routes", async ({ page }) => {
  // Environment diagnostics waits on a backend engine check; budget for cold CI startups.
  test.setTimeout(120_000);
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "工作区" })).toBeVisible();
  await page.getByLabel("项目名称").fill("Atlas");
  await page.getByRole("button", { name: "设置" }).click();
  await page.screenshot({ path: "test-results/settings.png" });
  await page.getByRole("radio", { name: "English" }).check();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("button", { name: "Settings" })).toBeFocused();
  await expect(page.getByLabel("Project name")).toHaveValue("Atlas");
  await page.reload();
  await expect(page.locator("html")).toHaveAttribute("lang", "en");
  await page.getByRole("button", { name: "Settings" }).click();
  await page.getByRole("link", { name: "Environment" }).click();
  await expect(page.getByRole("heading", { name: "Environment" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Capability" })).toBeVisible({ timeout: 60_000 });
  await page.getByRole("button", { name: "Settings" }).click();
  await page.getByRole("radio", { name: "简体中文" }).check();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("heading", { name: "运行能力" })).toBeVisible();
  await page.reload();
  await expect(page.locator("html")).toHaveAttribute("lang", "zh-CN");
});

test("Chinese studio workflow keeps the revision across scene, binding and debugger", async ({ page }) => {
  test.setTimeout(150000);
  const button = (name: string) => page.getByRole("button", { name, exact: true });
  const link = (name: string) => page.getByRole("link", { name, exact: true });
  const checkLayout = async (name: string) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.mouse.move(0, 0);
    const measureMobile = async (locale: string) => {
      await expect(page.locator("dialog.orbit-settings").first()).toBeHidden();
      await page.setViewportSize({ width: 390, height: 844 });
      await page.evaluate(async () => { await document.fonts.ready; });
      expect.soft(await page.evaluate(() => document.documentElement.scrollWidth), name + locale).toBe(390);
      if (name === "model") {
        const canvas = await page.locator(".ms-viewport-wrap").boundingBox();
        const tree = await page.getByTestId("model-tree").boundingBox();
        expect(canvas!.y + canvas!.height).toBeLessThanOrEqual(tree!.y);
        await page.screenshot({ path: "test-results/model-mobile-" + locale + ".png", fullPage: true });
      }
      const sizes = await page.locator(".orbit-nav > :is(a,span,button), .orbit-button:visible, .ws-actions a, .ms-toolbar label")
        .evaluateAll(nodes => nodes.map(node => [node.clientWidth, node.clientHeight]));
      await page.setViewportSize({ width: 1440, height: 900 });
      return sizes;
    };
    const measure = async (locale: string) => {
      await expect(page.locator("html")).toHaveAttribute("lang", locale);
      await page.locator(".settings-trigger").blur();
      if (["task","scene","binding","debug","training","evaluation"].includes(name)) {
        await expect(page.locator(".back-tasks")).toHaveAttribute("href", /\/projects\/[^/]+#tasks$/);
        await expect(page.locator(".task-nav > *")).toHaveCount(6);
        await expect(page.locator(".task-identity h1")).toHaveCSS("font-size", "22px");
        const sizes = await page.locator(".task-nav > :is(a, span)").evaluateAll(links => links.map(link => ({
          active: link.hasAttribute("aria-current"),
          size: parseFloat(getComputedStyle(link).fontSize),
        })));
        expect(sizes.find(link => link.active)!.size).toBeGreaterThan(sizes.find(link => !link.active)!.size);
      }
      await page.evaluate(async () => { await document.fonts.ready; });
      await page.evaluate(async () => {
        await Promise.all(document.getAnimations().filter(a => a.effect?.getTiming().iterations !== Infinity).map(anim => anim.finished.catch(() => {})));
      });
      await page.screenshot({ path: "test-results/" + name + (locale === "en" ? "-en" : "") + ".png" });
      return page.locator([
        ".orbit-nav > :is(a, span, button)", ".orbit-button:visible", ".ws-actions a", ".ws-header > a",
        ".ws-task a", ".ms-toolbar label", ".ms-main", ".scene-preview", ".task-index a",
        "input:not([type=radio])", "select", "textarea",
      ].join(", ")).evaluateAll(nodes => nodes.map(el => {
        const { width, height } = el.getBoundingClientRect();
        return [Math.round(width), Math.round(height)];
      }));
    };
    if (["task", "binding", "scene"].includes(name)) {
      await page.setViewportSize({width: 1280, height: 720});
      expect(await page.evaluate(() => document.documentElement.scrollHeight), name).toBe(720);
      expect(await page.evaluate(() => document.documentElement.scrollWidth), name).toBe(1280);
      await page.setViewportSize({width: 1440, height: 900});
    }
    const zh = await measure("zh-CN");
    await button("设置").click();
    await page.getByRole("radio", { name: "English" }).check();
    await page.keyboard.press("Escape");
    const en = await measure("en");
    expect.soft(zh, name).toEqual(en);
    const mobileEn = await measureMobile("en");
    await button("Settings").click();
    await page.getByRole("radio", { name: "简体中文" }).check();
    await page.keyboard.press("Escape");
    expect.soft(await measureMobile("zh-CN"), name + " mobile").toEqual(mobileEn);
  };
  await page.goto("/");
  const project = "Quadruped " + String(Date.now()).slice(-4);
  await page.getByLabel("项目名称").fill(project);
  await button("创建").click();
  await expect(link(project)).toBeVisible();
  await checkLayout("projects");
  await link(project).click();
  await link("模型").click();
  await button("导入模型").click();
  await page.getByLabel("MJCF 文件").setInputFiles("e2e/fixtures/q4.xml");
  await page.getByLabel("模型名称").fill("Atlas Q4");
  await button("导入").click();
  await link("打开模型工作台").click();
  await button("fl_hip_joint").click();
  await expect(page.getByTestId("inspector-name")).toHaveText("fl_hip_joint");
  await checkLayout("model");
  await button("隐藏 trunk").click();
  await button("显示 trunk").click();
  await button("隐藏面板").click();
  await expect(page.getByTestId("model-tree")).toBeHidden();
  await button("显示面板").click();
  await button("物理仿真").click();
  await button("播放").click();
  await button("暂停").click();
  await button("单步").click();
  await expect(button("播放")).toBeEnabled();
  await checkLayout("physics");
  await link("返回项目").click();
  await link("任务").click();
  await link("从模板创建").click();
  await page.getByLabel("基座刚体").fill("trunk");
  await checkLayout("create");
  await button("创建任务修订").click();
  await expect(page.getByTestId("task-form")).toBeVisible();
  await button("运行校验").click();
  await expect(page.getByText("✓ 通过")).toBeVisible();
  await checkLayout("task");
  const observations = page.locator('.task-index a[href="#observations"]');
  await page.setViewportSize({width: 1280, height: 720});
  const header = await page.locator(".task-context").boundingBox();
  await observations.click();
  expect(await page.locator(".task-context").boundingBox()).toEqual(header);
  await expect(page.locator("#task-edit #observations")).toBeVisible();
  await expect(page.locator("#task-edit #timing")).toHaveCount(0);
  await expect(observations).toHaveAttribute("aria-current", "location");
  await page.mouse.move(0, 0);
  await page.screenshot({ path: "test-results/index.png" });
  await page.locator('.task-index a[href="#timing"]').click();
  await expect(page.locator("#task-edit #observations")).toHaveCount(0);
  await page.locator('.task-index a[href="#all"]').click();
  await expect(page.locator("#task-edit #timing")).toBeVisible();
  await expect(page.locator("#task-edit #observations")).toBeVisible();
  const first = page.locator('input[name="component.name"]').first();
  await first.fill("renamed");
  await expect(first).toBeFocused();
  await expect(page.getByText("✓ 通过")).toHaveCount(0);
  await first.fill("velocity");
  const taskNav = await page.locator(".task-nav").elementHandle();
  await link("场景").click();
  await expect(page.locator(".task-nav [aria-current]")).toHaveText("场景");
  expect(await taskNav?.evaluate(nav => nav.isConnected)).toBe(true);
  await expect(page.getByTestId("scene-preview")).toBeVisible();
  await expect(page.getByTestId("ground-friction-notice")).toBeVisible();
  await button("添加障碍物").click();
  await checkLayout("scene");
  const sceneUrl = page.url();
  await button("保存场景修订").click();
  await expect(page).not.toHaveURL(sceneUrl);
  await expect(page.locator('input[name="obstacle.0.name"]')).toHaveValue("crate");
  await link("角色绑定").click();
  const names = page.getByLabel("受控关节");
  await names.fill("fl_hip_joint\n");
  await expect(names).toHaveValue("fl_hip_joint\n");
  await button("应用建议").click();
  await expect(page.getByLabel("基座刚体")).toHaveValue("trunk");
  await button("保存角色绑定").click();
  await expect(page.getByTestId("binding-status")).toBeVisible();
  await button("修订历史").click();
  await expect(page.locator("dialog.revision-history a")).toHaveCount(4);
  await expect(page.locator("dialog.revision-history a[aria-current]")).toContainText("r4");
  await page.keyboard.press("Escape");
  await checkLayout("binding");
  await link("调试").click();
  await button("启动单环境调试").click();
  await expect(page.getByTestId("debug-status")).toBeVisible();
  await button("单步").click();
  await expect(page.getByTestId("debug-status")).toContainText("1/32");
  await checkLayout("debug");
  await link("训练").click();
  await expect(page.getByTestId("training-studio")).toBeVisible();
  await expect(page.locator('.task-nav [aria-current="page"]')).toHaveText("训练");
  await expect(page.locator(".task-identity .orbit-badge")).toHaveText("r4");
  await checkLayout("training");
  await link("评估").click();
  await expect(page.locator(".task-identity .orbit-badge")).toHaveText("r4");
  await checkLayout("evaluation");
  await link("任务列表").click();
  await expect(page).toHaveURL(/#tasks$/);
  await expect(page.locator(".ws-task")).toHaveCount(1);
  await page.locator(".task-steps").getByRole("link", { name: "配置" }).click();
  await expect(page.locator(".task-identity .orbit-badge")).toHaveText("r4");
  await link("返回项目").click();
  await expect(page.locator(".feature-link")).toBeVisible();
  await checkLayout("library");
  await button("设置").click();
  await link("环境诊断").click();
  await expect(page.getByRole("heading", { name: "运行能力" })).toBeVisible({ timeout: 30000 });
  await checkLayout("environment");
  await page.goto("/projects/prj_00000000000000000000000000");
  await expect(page.getByRole("alert")).toBeVisible();
  await checkLayout("missing");
});
