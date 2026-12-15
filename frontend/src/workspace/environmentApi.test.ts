import { describe, expect, it } from "vitest";
import type { EnvironmentReport } from "./environmentApi";

describe("environment report contract", () => {
  it("keeps CPU workspace and GPU training as separate flags", () => {
    const sample: EnvironmentReport = {
      checked_at: "2026-12-15T00:00:00Z",
      platform: {
        system: "Linux",
        release: "6.x",
        version: "",
        is_linux: true,
        is_wsl: true,
      },
      backend_python: { version: "3.12.0", executable: "/usr/bin/python" },
      mujoco_cpu: { ok: true, version: "3.2.0", source: "backend", error: null },
      packages: {
        torch: { available: true, version: "2.9.1", error: null },
        warp: { available: false, version: null, error: "missing" },
        mjlab: { available: false, version: null, error: "missing" },
      },
      cuda: {
        available: false,
        torch_version: "2.9.1",
        torch_cuda_version: null,
        device_count: 0,
        devices: [],
        error: "CUDA driver not available",
      },
      graphics: {
        recommended_mode: "osmesa",
        active_mode: "osmesa",
        requested_mujoco_gl: null,
        error: null,
      },
      host: {
        cpu_count: 8,
        memory: { total_kib: 1, available_kib: 1, error: null },
        disk: { path: "/", total_bytes: 1, used_bytes: 0, free_bytes: 1, error: null },
      },
      active_compute_tasks: 0,
      gpu_training_available: false,
      cpu_workspace_available: true,
      overall_ok: false,
      engine_check: {
        ok: true,
        timed_out: false,
        error: null,
        command: ["python", "-m", "orbit_engine_mjlab.env_check"],
        returncode: 1,
      },
    };

    expect(sample.mujoco_cpu.ok).toBe(true);
    expect(sample.cuda.available).toBe(false);
    expect(sample.cpu_workspace_available).toBe(true);
    expect(sample.gpu_training_available).toBe(false);
    expect(sample.overall_ok).toBe(false);
  });
});
