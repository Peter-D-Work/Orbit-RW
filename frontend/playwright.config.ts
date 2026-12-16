import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { defineConfig, devices } from "@playwright/test";

const rootDir = path.dirname(fileURLToPath(import.meta.url));
const backendDir = path.resolve(rootDir, "..", "backend");
const workspace =
  process.env.ORBIT_WORKSPACE ?? fs.mkdtempSync(path.join(os.tmpdir(), "orbit-e2e-"));

export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  workers: 1,
  reporter: [["list"], ["html", { open: "never" }]],
  use: {
    baseURL: "http://127.0.0.1:5173",
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"] },
    },
  ],
  webServer: [
    {
      command: "uv run --frozen uvicorn orbit_backend.main:app --host 127.0.0.1 --port 8090",
      cwd: backendDir,
      url: "http://127.0.0.1:8090/health",
      timeout: 120_000,
      reuseExistingServer: !process.env.CI,
      env: {
        ...process.env,
        ORBIT_WORKSPACE: workspace,
        ORBIT_HOST: "127.0.0.1",
        // Keep envdiag responsive in e2e; cold engine imports can exceed the default 90s check.
        ORBIT_ENGINE_CHECK_TIMEOUT_S: process.env.ORBIT_ENGINE_CHECK_TIMEOUT_S ?? "8",
      },
    },
    {
      command: "npm run dev",
      cwd: rootDir,
      url: "http://127.0.0.1:5173",
      timeout: 120_000,
      reuseExistingServer: !process.env.CI,
    },
  ],
});
