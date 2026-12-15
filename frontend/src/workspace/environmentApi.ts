import type { ApiError } from "./api";

export type EnvironmentPackageStatus = {
  available: boolean;
  version: string | null;
  error: string | null;
};

export type EnvironmentCudaDevice = {
  index: number;
  name: string;
  total_vram_mib: number;
};

export type EnvironmentReport = {
  checked_at: string;
  platform: {
    system: string;
    release: string;
    version: string;
    is_linux: boolean;
    is_wsl: boolean;
  };
  backend_python: {
    version: string;
    executable: string;
  };
  mujoco_cpu: {
    ok: boolean;
    version: string | null;
    source: string;
    error: string | null;
  };
  packages: {
    torch: EnvironmentPackageStatus;
    warp: EnvironmentPackageStatus;
    mjlab: EnvironmentPackageStatus;
  };
  cuda: {
    available: boolean;
    torch_version: string | null;
    torch_cuda_version: string | null;
    device_count: number;
    devices: EnvironmentCudaDevice[];
    error: string | null;
  };
  graphics: {
    recommended_mode: string;
    active_mode: string;
    requested_mujoco_gl: string | null;
    cpu_headless_fallback?: boolean;
    error: string | null;
  };
  host: {
    cpu_count: number | null;
    memory: {
      total_kib: number | null;
      available_kib: number | null;
      error: string | null;
    };
    disk: {
      path: string;
      total_bytes: number | null;
      used_bytes: number | null;
      free_bytes: number | null;
      error: string | null;
    };
  };
  active_compute_tasks: number;
  gpu_training_available: boolean;
  cpu_workspace_available: boolean;
  overall_ok: boolean;
  engine_check: {
    ok: boolean;
    timed_out: boolean;
    error: string | null;
    command: string[] | null;
    returncode: number | null;
  };
};

async function readError(response: Response): Promise<ApiError> {
  try {
    const body = (await response.json()) as { error?: { code?: string; message?: string } };
    return {
      status: response.status,
      code: body.error?.code ?? "HTTP_ERROR",
      message: body.error?.message ?? response.statusText,
    };
  } catch {
    return { status: response.status, code: "HTTP_ERROR", message: response.statusText };
  }
}

export async function getEnvironmentReport(): Promise<EnvironmentReport> {
  const response = await fetch("/api/v1/environment");
  if (!response.ok) {
    throw await readError(response);
  }
  return (await response.json()) as EnvironmentReport;
}
