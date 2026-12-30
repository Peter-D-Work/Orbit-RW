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

function normalizeAddress(address: string): string {
  let value = address.trim().toLowerCase();
  if (value.startsWith("[") && value.endsWith("]")) {
    value = value.slice(1, -1);
  }
  if (value.startsWith("::ffff:")) {
    const mapped = value.slice("::ffff:".length);
    if (/^\d+\.\d+\.\d+\.\d+$/.test(mapped)) {
      value = mapped;
    }
  }
  return value;
}

export function isLoopbackAddress(address: string | undefined): boolean {
  if (!address) return false;
  const value = normalizeAddress(address);
  if (value === "localhost" || value === "::1") return true;
  const ipv4 = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(value);
  if (ipv4) {
    const octets = ipv4.slice(1).map(Number);
    return octets.every((part) => part >= 0 && part <= 255) && octets[0] === 127;
  }
  return false;
}

export function configuredHostIsLoopback(host: string | boolean | undefined): boolean {
  if (host === undefined || host === false) return true;
  if (host === true) return false;
  const trimmed = host.trim();
  if (!trimmed) return true;
  return isLoopbackAddress(trimmed);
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

export type GuardRequest = {
  url?: string;
  headers: ProxyHeaders;
  socket?: { remoteAddress?: string };
};
export type GuardResponse = {
  statusCode: number;
  setHeader: (name: string, value: string) => unknown;
  end: (body?: string) => unknown;
};
export type GuardOptions = { configuredHost?: string | boolean };

function reject(res: GuardResponse, reason: ProxyRejectReason): void {
  res.statusCode = 403;
  res.setHeader("Content-Type", "application/json");
  res.setHeader("Cache-Control", "no-store");
  res.end(
    JSON.stringify({
      error: { code: reason.code, message: reason.message, details: [] },
    }),
  );
}

export function localApiGuardMiddleware(
  req: GuardRequest,
  res: GuardResponse,
  next: () => void,
  options?: GuardOptions,
): void {
  const url = req.url ?? "";
  // Match the proxy's prefix predicate exactly (Vite matches url.startsWith('/api')),
  // so encoded paths such as /api%2Fv1/... cannot slip past the guard.
  if (!url.startsWith("/api")) {
    next();
    return;
  }
  if (!configuredHostIsLoopback(options?.configuredHost)) {
    reject(res, {
      code: "CLOUD_VITE_HOST_NOT_LOOPBACK",
      message: "Vite dev server is configured to listen on a non-loopback host; /api proxy is disabled",
    });
    return;
  }
  if (!isLoopbackAddress(req.socket?.remoteAddress)) {
    reject(res, {
      code: "CLOUD_LOOPBACK_REQUIRED",
      message: "Cloud management requires a loopback client",
    });
    return;
  }
  const reason = devProxyRejectReason(req.headers);
  if (reason !== null) {
    reject(res, reason);
    return;
  }
  next();
}
