import { describe, expect, it } from "vitest";
import viteConfig from "../../vite.config";
import {
  devProxyRejectReason,
  localApiGuardMiddleware,
  originHostName,
  parseHostHeader,
} from "./viteProxyGuard";

type FakeResponse = {
  statusCode: number;
  headers: Record<string, string>;
  body: string;
  setHeader: (name: string, value: string) => void;
  end: (body?: string) => void;
};

function fakeResponse(): FakeResponse {
  return {
    statusCode: 200,
    headers: {},
    body: "",
    setHeader(name, value) {
      this.headers[name.toLowerCase()] = value;
    },
    end(body) {
      this.body = body ?? "";
    },
  };
}

describe("Vite dev proxy guard", () => {
  it("drops changeOrigin and registers the local API guard plugin", () => {
    const server = viteConfig.server;
    expect(server?.host).toBe("127.0.0.1");
    const proxy = server?.proxy?.["/api"] as Record<string, unknown> | undefined;
    expect(proxy).toBeTruthy();
    expect(proxy?.changeOrigin).not.toBe(true);
    expect(proxy?.changeOrigin).toBeUndefined();
    const plugins = Array.isArray(viteConfig.plugins) ? viteConfig.plugins : [];
    expect(plugins.some((plugin) => plugin && typeof plugin === "object" && "name" in plugin && plugin.name === "orbit-local-api-guard")).toBe(true);
  });

  it("parses loopback hosts and rejects malformed or LAN hosts", () => {
    expect(parseHostHeader("localhost:5173")).toBe("localhost");
    expect(parseHostHeader("127.0.0.1:5173")).toBe("127.0.0.1");
    expect(parseHostHeader("[::1]:5173")).toBe("::1");
    expect(parseHostHeader("192.168.1.20:5173")).toBe("192.168.1.20");
    expect(parseHostHeader("localhost:80@evil.com")).toBeNull();
    expect(originHostName("http://127.0.0.1:5173")).toBe("127.0.0.1");
    expect(originHostName("http://192.168.1.20:5173")).toBe("192.168.1.20");
    expect(originHostName("null")).toBeNull();
  });

  it("blocks LAN reads and writes at the proxy middleware", () => {
    for (const url of ["/api/v1/cloud/state", "/api/v1/cloud/jobs/abc/confirm", "/api/v1/cloud/up"]) {
      const res = fakeResponse();
      let nextCalled = false;
      localApiGuardMiddleware(
        { url, headers: { host: "192.168.1.20:5173", origin: "http://192.168.1.20:5173" } },
        res,
        () => {
          nextCalled = true;
        },
      );
      expect(nextCalled).toBe(false);
      expect(res.statusCode).toBe(403);
      expect(JSON.parse(res.body).error.code).toBe("HOST_NOT_ALLOWED");
    }

    const lanOrigin = fakeResponse();
    let nextCalled = false;
    localApiGuardMiddleware(
      { url: "/api/v1/cloud/state", headers: { host: "127.0.0.1:5173", origin: "http://192.168.1.20:5173" } },
      lanOrigin,
      () => {
        nextCalled = true;
      },
    );
    expect(nextCalled).toBe(false);
    expect(lanOrigin.statusCode).toBe(403);
    expect(JSON.parse(lanOrigin.body).error.code).toBe("ORIGIN_NOT_ALLOWED");

    const forwarded = fakeResponse();
    localApiGuardMiddleware(
      { url: "/api/v1/cloud/state", headers: { host: "127.0.0.1:5173", "x-forwarded-for": "192.168.1.20" } },
      forwarded,
      () => {
        throw new Error("should not pass");
      },
    );
    expect(forwarded.statusCode).toBe(403);
    expect(JSON.parse(forwarded.body).error.code).toBe("CLOUD_PROXY_NOT_ALLOWED");
  });

  it("allows loopback browser requests through to the proxy", () => {
    for (const headers of [
      { host: "localhost:5173" },
      { host: "127.0.0.1:5173", origin: "http://127.0.0.1:5173" },
      { host: "[::1]:5173", origin: "http://[::1]:5173" },
    ]) {
      const res = fakeResponse();
      let nextCalled = false;
      localApiGuardMiddleware({ url: "/api/v1/cloud/state", headers }, res, () => {
        nextCalled = true;
      });
      expect(nextCalled).toBe(true);
      expect(res.statusCode).toBe(200);
    }
    expect(devProxyRejectReason({ host: "127.0.0.1:5173", origin: "http://localhost:5173" })).toBeNull();
  });
});
