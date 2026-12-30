// Guard for the Vite dev-server `/api` proxy so exposing Vite on the LAN cannot
// reach local management endpoints. The proxy must keep the browser's Host
// header (no `changeOrigin`); this middleware additionally rejects non-loopback
// Host/Origin and forwarding headers for reads and writes.

export type ProxyHeaders = Record<string, string | string[] | undefined>;

export type ProxyRejectReason = {
  code: string;
  message: string;
};

const LOOPBACK_HOSTS = new Set(["localhost", "127.0.0.1", "::1"]);
const FORWARDED_HEADERS = [
  "forwarded",
  "via",
  "x-forwarded-for",
  "x-forwarded-host",
  "x-forwarded-proto",
  "x-forwarded-port",
  "x-real-ip",
  "x-client-ip",
  "true-client-ip",
];
const HOST_RE = /^(?:\[([0-9a-f:.]+)\]|([a-z0-9](?:[a-z0-9.-]*[a-z0-9])?))(?::([0-9]{1,5}))?$/i;

function headerValue(headers: ProxyHeaders, name: string): string | undefined {
  const direct = headers[name] ?? headers[name.toLowerCase()];
  if (Array.isArray(direct)) return direct[0];
  return direct;
}

export function parseHostHeader(value: string): string | null {
  const match = HOST_RE.exec(value.trim().toLowerCase());
  if (!match) return null;
  if (match[3] !== undefined && Number(match[3]) > 65535) return null;
  return (match[1] ?? match[2] ?? "").toLowerCase() || null;
}

export function originHostName(origin: string): string | null {
  try {
    const parsed = new URL(origin);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
    if (parsed.username || parsed.password || origin.includes("@")) return null;
    if (parsed.pathname !== "/" || parsed.search || parsed.hash) return null;
    if (!parsed.hostname) return null;
    return parsed.hostname.toLowerCase().replace(/^\[|\]$/g, "");
  } catch {
    return null;
  }
}

export function devProxyRejectReason(headers: ProxyHeaders): ProxyRejectReason | null {
  for (const name of FORWARDED_HEADERS) {
    if (headerValue(headers, name) !== undefined) {
      return {
        code: "CLOUD_PROXY_NOT_ALLOWED",
        message: "Cloud management rejects proxied requests (forwarding headers are present)",
      };
    }
  }
  const host = parseHostHeader(headerValue(headers, "host") ?? "");
  if (host === null || !LOOPBACK_HOSTS.has(host)) {
    return { code: "HOST_NOT_ALLOWED", message: "Host header is not a loopback address" };
  }
  const origin = headerValue(headers, "origin");
  if (origin !== undefined) {
    const originHost = originHostName(origin);
    if (originHost === null || !LOOPBACK_HOSTS.has(originHost)) {
      return { code: "ORIGIN_NOT_ALLOWED", message: "Origin is not a loopback origin" };
    }
  }
  if ((headerValue(headers, "sec-fetch-site") ?? "").trim().toLowerCase() === "cross-site") {
    return { code: "CROSS_SITE_REQUEST", message: "Cross-site requests are not allowed" };
  }
  return null;
}

export type GuardRequest = { url?: string; headers: ProxyHeaders };
export type GuardResponse = {
  statusCode: number;
  setHeader: (name: string, value: string) => unknown;
  end: (body?: string) => unknown;
};

export function localApiGuardMiddleware(
  req: GuardRequest,
  res: GuardResponse,
  next: () => void,
): void {
  const url = req.url ?? "";
  if (url !== "/api" && !url.startsWith("/api/")) {
    next();
    return;
  }
  const reason = devProxyRejectReason(req.headers);
  if (reason === null) {
    next();
    return;
  }
  res.statusCode = 403;
  res.setHeader("Content-Type", "application/json");
  res.setHeader("Cache-Control", "no-store");
  res.end(
    JSON.stringify({
      error: { code: reason.code, message: reason.message, details: [] },
    }),
  );
}
