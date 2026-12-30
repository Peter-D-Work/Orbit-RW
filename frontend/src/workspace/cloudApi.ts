import type { ApiError } from "./api";

export type CloudJobEvent = {
  seq: number;
  status: string;
  step: string;
  detail: string;
  at: string;
};

export type CloudPending = {
  kind: "host_key" | "shutdown" | "stop_jobs" | "confirm";
  confirmation_id: string;
  created_at: string;
  expires_at: string;
  host?: string;
  port?: number;
  user?: string;
  key_type?: string;
  fingerprint?: string;
  prompt?: string;
};

export type CloudJobStatus =
  | "running"
  | "awaiting_confirmation"
  | "cancelling"
  | "succeeded"
  | "failed"
  | "cancelled";

export type CloudJob = {
  id: string;
  op: string;
  status: CloudJobStatus;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  exit_code: number | null;
  error: string | null;
  events: CloudJobEvent[];
  pending: CloudPending | null;
  can_cancel: boolean;
};

export type FrontendBuildInfo = {
  status: "ok" | "missing" | "stale" | "unknown";
  detail: string;
  built_at: string | null;
  newest_source_at: string | null;
  newest_source: string | null;
};

export type CloudInstance = {
  instance_id: string;
  user: string;
  host: string;
  port: number;
  data_disk: string;
  remote_root: string;
  workspace_dir: string;
  remote_port: number;
  local_port: number;
  created_at: string;
  updated_at: string;
  last_pull: { at?: string; local_dir?: string; fingerprint?: string } | null;
  last_shutdown: { at?: string } | null;
  tunnel_running: boolean;
  tunnel_pid: number | null;
  ssh_command: string;
  workbench_url: string;
};

export type CloudState = {
  is_cloud_workbench: boolean;
  platform: { name: string; display_name: string };
  instance: CloudInstance | null;
  frontend_build: FrontendBuildInfo;
  job: CloudJob | null;
  recycle_notes: string[];
};

export type CloudUpInput = {
  sshCommand: string;
  password?: string;
  localPort: number;
  remotePort: number;
  useSystemDisk?: boolean;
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

async function parse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    throw await readError(response);
  }
  return (await response.json()) as T;
}

export function cloudUpRequestBody(input: CloudUpInput): Record<string, string | number | boolean> {
  const body: Record<string, string | number | boolean> = {
    ssh_command: input.sshCommand.trim(),
    local_port: input.localPort,
    remote_port: input.remotePort,
    use_system_disk: Boolean(input.useSystemDisk),
  };
  if (input.password) {
    body.password = input.password;
  }
  return body;
}

export function isActiveCloudJob(job: CloudJob | null | undefined): boolean {
  return Boolean(job && !["succeeded", "failed", "cancelled"].includes(job.status));
}

export async function getCloudState(): Promise<CloudState> {
  return parse<CloudState>(await fetch("/api/v1/cloud/state"));
}

export async function getCloudJob(jobId: string): Promise<CloudJob> {
  return parse<CloudJob>(await fetch(`/api/v1/cloud/jobs/${encodeURIComponent(jobId)}`));
}

export async function startCloudUp(input: CloudUpInput): Promise<CloudJob> {
  return parse<CloudJob>(
    await fetch("/api/v1/cloud/up", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(cloudUpRequestBody(input)),
    }),
  );
}

export async function startCloudStatus(): Promise<CloudJob> {
  return parse<CloudJob>(await fetch("/api/v1/cloud/status", { method: "POST" }));
}

export async function startCloudPull(): Promise<CloudJob> {
  return parse<CloudJob>(await fetch("/api/v1/cloud/pull", { method: "POST" }));
}

export async function startCloudDown(): Promise<CloudJob> {
  return parse<CloudJob>(await fetch("/api/v1/cloud/down", { method: "POST" }));
}

export async function forgetCloudHost(sshCommand: string): Promise<CloudJob> {
  return parse<CloudJob>(
    await fetch("/api/v1/cloud/forget-host", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ssh_command: sshCommand.trim() }),
    }),
  );
}

export async function confirmCloudJob(
  jobId: string,
  confirmation: { confirmationId: string; accept: boolean; fingerprint?: string },
): Promise<CloudJob> {
  return parse<CloudJob>(
    await fetch(`/api/v1/cloud/jobs/${encodeURIComponent(jobId)}/confirm`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        confirmation_id: confirmation.confirmationId,
        accept: confirmation.accept,
        ...(confirmation.fingerprint !== undefined ? { fingerprint: confirmation.fingerprint } : {}),
      }),
    }),
  );
}

export async function cancelCloudJob(jobId: string): Promise<CloudJob> {
  return parse<CloudJob>(
    await fetch(`/api/v1/cloud/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" }),
  );
}
