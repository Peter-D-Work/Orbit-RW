import { describe, expect, it } from "vitest";
import viteConfig from "../../vite.config";
import {
  configuredHostIsLoopback,
  isLoopbackAddress,
  localApiGuardMiddleware,
  originHostName,
  parseHostHeader,
  type ProxyHeaders,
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

function invoke(
  url: string,
  headers: ProxyHeaders,
  options: { configuredHost?: string | boolean; remoteAddress?: string } = {},
) {
  const res = fakeResponse();
  let nextCalled = false;
  const remoteAddress = "remoteAddress" in options ? options.remoteAddress : "127.0.0.1";
  localApiGuardMiddleware(
    { url, headers, socket: { remoteAddress } },
    res,
    () => {
      nextCalled = true;
    },
    { configuredHost: options.configuredHost ?? "127.0.0.1" },
  );
  return { res, nextCalled };
}

describe("Vite dev proxy guard", () => {
  it("drops changeOrigin and registers the local API guard plugin", () => {
    const server = viteConfig.server;
    expect(server?.host).toBe("127.0.0.1");
    const proxy = server?.proxy?.["/api"] as Record<string, unknown> | undefined;
    expect(proxy).toBeTruthy();
    expect(proxy?.changeOrigin).toBeUndefined();
    const plugins = Array.isArray(viteConfig.plugins) ? viteConfig.plugins : [];
    expect(
      plugins.some(
        (plugin) =>
          plugin &&
          typeof plugin === "object" &&
          "name" in plugin &&
          plugin.name === "orbit-local-api-guard",
      ),
    ).toBe(true);
  });

  it("wires the configured Vite server.host into the /api guard hook", () => {
    const plugins = (Array.isArray(viteConfig.plugins) ? viteConfig.plugins : []) as Array<{
      name?: string;
      configureServer?: (server: {
        config: { server: { host?: string | boolean } };
        middlewares: { use: (fn: (...args: any[]) => void) => void };
      }) => void;
    }>;
    const plugin = plugins.find((item) => item && item.name === "orbit-local-api-guard");
    expect(plugin?.configureServer).toBeTypeOf("function");
    let middleware: ((req: any, res: any, next: () => void) => void) | undefined;
    plugin!.configureServer!({
      config: { server: { host: "0.0.0.0" } },
      middlewares: {
        use(fn) {
          middleware = fn;
        },
      },
    });
    expect(middleware).toBeTypeOf("function");
    const res = fakeResponse();
    let nextCalled = false;
    middleware!(
      { url: "/api/v1/cloud/state", headers: { host: "127.0.0.1:5173" }, socket: { remoteAddress: "127.0.0.1" } },
      res,
      () => {
        nextCalled = true;
      },
    );
    expect(nextCalled).toBe(false);
    expect(res.statusCode).toBe(403);
    expect(JSON.parse(res.body).error.code).toBe("CLOUD_VITE_HOST_NOT_LOOPBACK");
  });

  it("parses loopback hosts/addresses and rejects malformed or LAN values", () => {
    expect(parseHostHeader("localhost:5173")).toBe("localhost");
    expect(parseHostHeader("127.0.0.1:5173")).toBe("127.0.0.1");
    expect(parseHostHeader("[::1]:5173")).toBe("::1");
    expect(parseHostHeader("192.168.1.20:5173")).toBe("192.168.1.20");
    expect(parseHostHeader("localhost:80@evil.com")).toBeNull();
    expect(originHostName("http://127.0.0.1:5173")).toBe("127.0.0.1");
    expect(originHostName("http://192.168.1.20:5173")).toBe("192.168.1.20");
    expect(originHostName("null")).toBeNull();
    expect(isLoopbackAddress("127.0.0.1")).toBe(true);
    expect(isLoopbackAddress("127.0.0.2")).toBe(true);
    expect(isLoopbackAddress("::1")).toBe(true);
    expect(isLoopbackAddress("::ffff:127.0.0.1")).toBe(true);
    expect(isLoopbackAddress("192.168.1.20")).toBe(false);
    expect(isLoopbackAddress("::ffff:192.168.1.20")).toBe(false);
    expect(isLoopbackAddress(undefined)).toBe(false);
    expect(configuredHostIsLoopback("127.0.0.1")).toBe(true);
    expect(configuredHostIsLoopback("localhost")).toBe(true);
    expect(configuredHostIsLoopback("::1")).toBe(true);
    expect(configuredHostIsLoopback("0.0.0.0")).toBe(false);
    expect(configuredHostIsLoopback("::")).toBe(false);
    expect(configuredHostIsLoopback(true)).toBe(false);
    expect(configuredHostIsLoopback("192.168.1.20")).toBe(false);
  });

  it("blocks LAN reads and writes at the proxy middleware", () => {
    for (const url of [
      "/api/v1/cloud/state",
      "/api/v1/cloud/jobs/abc/confirm",
      "/api/v1/cloud/up",
      "/api%2Fv1/cloud/state",
      "/api?v=1",
    ]) {
      const { res, nextCalled } = invoke(url, {
        host: "192.168.1.20:5173",
        origin: "http://192.168.1.20:5173",
      });
      expect(nextCalled).toBe(false);
      expect(res.statusCode).toBe(403);
      expect(JSON.parse(res.body).error.code).toBe("HOST_NOT_ALLOWED");
    }

    const lanOrigin = invoke("/api/v1/cloud/state", {
      host: "127.0.0.1:5173",
      origin: "http://192.168.1.20:5173",
    });
    expect(lanOrigin.nextCalled).toBe(false);
    expect(lanOrigin.res.statusCode).toBe(403);
    expect(JSON.parse(lanOrigin.res.body).error.code).toBe("ORIGIN_NOT_ALLOWED");

    const forwarded = invoke("/api/v1/cloud/state", {
      host: "127.0.0.1:5173",
      "x-forwarded-for": "192.168.1.20",
    });
    expect(forwarded.nextCalled).toBe(false);
    expect(forwarded.res.statusCode).toBe(403);
    expect(JSON.parse(forwarded.res.body).error.code).toBe("CLOUD_PROXY_NOT_ALLOWED");
  });

  it("refuses /api when the configured Vite host is not loopback", () => {
    for (const configuredHost of ["0.0.0.0", "::", true, "192.168.1.20"]) {
      const { res, nextCalled } = invoke(
        "/api/v1/cloud/state",
        { host: "127.0.0.1:5173" },
        { configuredHost },
      );
      expect(nextCalled).toBe(false);
      expect(res.statusCode).toBe(403);
      expect(JSON.parse(res.body).error.code).toBe("CLOUD_VITE_HOST_NOT_LOOPBACK");
    }
  });

  it("rejects non-loopback socket peers", () => {
    for (const remoteAddress of ["192.168.1.20", "::ffff:192.168.1.20", "8.8.8.8", undefined]) {
      const { res, nextCalled } = invoke(
        "/api%2Fv1/cloud/state",
        { host: "127.0.0.1:5173", origin: "http://127.0.0.1:5173" },
        { remoteAddress },
      );
      expect(nextCalled).toBe(false);
      expect(res.statusCode).toBe(403);
      expect(JSON.parse(res.body).error.code).toBe("CLOUD_LOOPBACK_REQUIRED");
    }
  });

  it("allows loopback browser requests through to the proxy", () => {
    for (const [url, headers, remoteAddress] of [
      ["/api/v1/cloud/state", { host: "localhost:5173" }, "127.0.0.1"],
      ["/api/v1/cloud/state", { host: "127.0.0.1:5173", origin: "http://127.0.0.1:5173" }, "::1"],
      [
        "/api%2Fv1/cloud/state",
        { host: "[::1]:5173", origin: "http://[::1]:5173" },
        "::ffff:127.0.0.1",
      ],
    ] as const) {
      const { res, nextCalled } = invoke(url, headers, { remoteAddress });
      expect(nextCalled).toBe(true);
      expect(res.statusCode).toBe(200);
    }
    const bypass = invoke("/other", { host: "192.168.1.20:5173" });
    expect(bypass.nextCalled).toBe(true);
  });
});
