import { afterEach, describe, expect, it, vi } from "vitest";
import {
  cloudUpRequestBody,
  confirmCloudJob,
  isActiveCloudJob,
  startCloudUp,
  type CloudJob,
} from "./cloudApi";

function makeJob(overrides: Partial<CloudJob> = {}): CloudJob {
  return {
    id: "job-1",
    op: "up",
    status: "running",
    created_at: "2026-12-30T00:00:00+00:00",
    started_at: "2026-12-30T00:00:00+00:00",
    finished_at: null,
    exit_code: null,
    error: null,
    events: [],
    pending: null,
    can_cancel: true,
    ...overrides,
  };
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("cloud API requests", () => {
  it("builds the up body with only required inputs and optional password", () => {
    expect(
      cloudUpRequestBody({ sshCommand: "  ssh -p 23 root@1.2.3.4  ", localPort: 8190, remotePort: 8090 }),
    ).toEqual({
      ssh_command: "ssh -p 23 root@1.2.3.4",
      local_port: 8190,
      remote_port: 8090,
      use_system_disk: false,
    });
    expect(
      cloudUpRequestBody({
        sshCommand: "ssh -p 23 root@1.2.3.4",
        password: "first-time-secret",
        localPort: 8191,
        remotePort: 8091,
        useSystemDisk: true,
      }),
    ).toEqual({
      ssh_command: "ssh -p 23 root@1.2.3.4",
      password: "first-time-secret",
      local_port: 8191,
      remote_port: 8091,
      use_system_disk: true,
    });
  });

  it("recognizes active and terminal job statuses", () => {
    for (const status of ["running", "awaiting_confirmation", "cancelling"] as const) {
      expect(isActiveCloudJob(makeJob({ status }))).toBe(true);
    }
    for (const status of ["succeeded", "failed", "cancelled"] as const) {
      expect(isActiveCloudJob(makeJob({ status }))).toBe(false);
    }
    expect(isActiveCloudJob(null)).toBe(false);
  });

  it("posts the up form as JSON and sends the exact pending fingerprint on confirmation", async () => {
    const calls: Array<{ url: string; init?: RequestInit }> = [];
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      calls.push({ url: String(input), init });
      return new Response(JSON.stringify(makeJob()), { status: 200, headers: { "Content-Type": "application/json" } });
    });
    vi.stubGlobal("fetch", fetchMock);

    await startCloudUp({ sshCommand: "ssh -p 23 root@1.2.3.4", password: "pw", localPort: 8190, remotePort: 8090 });
    expect(calls[0].url).toBe("/api/v1/cloud/up");
    expect(calls[0].init?.method).toBe("POST");
    expect(JSON.parse(String(calls[0].init?.body))).toEqual({
      ssh_command: "ssh -p 23 root@1.2.3.4",
      password: "pw",
      local_port: 8190,
      remote_port: 8090,
      use_system_disk: false,
    });

    await confirmCloudJob("job-1", {
      confirmationId: "conf-1",
      accept: true,
      fingerprint: "SHA256:exact",
    });
    expect(calls[1].url).toBe("/api/v1/cloud/jobs/job-1/confirm");
    expect(JSON.parse(String(calls[1].init?.body))).toEqual({
      confirmation_id: "conf-1",
      accept: true,
      fingerprint: "SHA256:exact",
    });
  });
});
