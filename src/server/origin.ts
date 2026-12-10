/**
 * @packageDocumentation
 * Origin and Host checks for WebSocket upgrades and mutating HTTP routes.
 *
 * LlamaForge is a single-user local app. These checks stop other websites from
 * driving the local API or subscribing to the log/token WebSocket.
 */

const LOOPBACK_HOSTS = new Set(["localhost", "127.0.0.1", "::1"]);
const STRICT_HOST_HEADER_RE = /^(?:(\[[0-9a-fA-F:.]+\])|([a-zA-Z0-9.-]+))(?::(\d{1,5}))?$/;
const DIST_BUNDLE_PATH_RE = /(?:^|[\\/])dist[\\/]server[\\/]/;

/**
 * Parses and validates an HTTP `Host` header value using strict `host[:port]` syntax.
 *
 * Rejects userinfo (`user@host`), paths, queries, fragments, and out-of-range ports
 * that `new URL("http://" + hostHeader)` would otherwise accept.
 *
 * @param hostHeader - Raw HTTP `Host` header value.
 * @returns Normalized hostname when valid, or `null` when malformed.
 */
function parseStrictHostHeader(hostHeader: string): string | null {
  const trimmed = hostHeader.trim();
  const match = STRICT_HOST_HEADER_RE.exec(trimmed);
  if (!match) return null;
  const rawPort = match[3];
  if (rawPort !== undefined) {
    const portNum = Number(rawPort);
    if (!Number.isInteger(portNum) || portNum < 1 || portNum > 65535) {
      return null;
    }
  }
  try {
    const parsed = new URL(`http://${trimmed}`);
    if (
      parsed.username ||
      parsed.password ||
      parsed.pathname !== "/" ||
      parsed.search ||
      parsed.hash
    ) {
      return null;
    }
    return normalizeHostname(parsed.hostname) || null;
  } catch {
    return null;
  }
}

/**
 * Normalizes a hostname for loopback comparison, stripping optional IPv6 brackets.
 *
 * @param hostname - Raw hostname from a URL or Host header.
 * @returns Lowercased hostname without surrounding brackets.
 */
function normalizeHostname(hostname: string): string {
  const trimmed = hostname.trim().toLowerCase();
  if (trimmed.startsWith("[") && trimmed.endsWith("]")) {
    return trimmed.slice(1, -1);
  }
  return trimmed;
}

/**
 * Returns the effective TCP port for an HTTP(S) URL, accounting for scheme defaults.
 *
 * @param parsed - Parsed HTTP or HTTPS URL.
 * @returns Explicit or default port string.
 */
function effectivePort(parsed: URL): string {
  if (parsed.port) return parsed.port;
  return parsed.protocol === "https:" ? "443" : "80";
}

/**
 * Returns whether the current process is running in production mode.
 *
 * @param nodeEnv - Optional `NODE_ENV` value (defaults to `process.env.NODE_ENV`).
 * @param entrypoint - Optional script entrypoint path (defaults to `Bun.argv[1]`).
 * @returns `true` when `NODE_ENV === "production"` or running from a built `dist/server/` bundle.
 */
export function isProductionMode(
  nodeEnv: string | undefined = process.env.NODE_ENV,
  entrypoint: string = Bun.argv[1] ?? "",
): boolean {
  return nodeEnv === "production" || DIST_BUNDLE_PATH_RE.test(entrypoint);
}

/**
 * Returns whether a hostname refers to the loopback interface.
 *
 * @param hostname - Hostname from a URL or Host header, without a port.
 * @returns `true` when the host is localhost or a loopback address.
 */
export function isLoopbackHostname(hostname: string): boolean {
  return LOOPBACK_HOSTS.has(normalizeHostname(hostname));
}

/**
 * Parses an HTTP(S) Origin header into a URL.
 *
 * @param origin - Raw Origin header, such as `http://127.0.0.1:3000`.
 * @returns The parsed URL, or `null` when missing or not an HTTP(S) URL.
 */
function parseOriginUrl(origin: string | null): URL | null {
  if (!origin) return null;
  try {
    const parsed = new URL(origin);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return null;
    }
    return parsed;
  } catch {
    return null;
  }
}

/**
 * Reads the hostname the request was addressed to.
 *
 * Checks the explicit `Host` header first when present, falling back to `parsedUrl` / `req.url`.
 *
 * @param req - Incoming HTTP request.
 * @param parsedUrl - Optional pre-parsed `URL` for `req.url` to avoid duplicate URL parsing.
 * @returns Normalized hostname from the Host header or request URL.
 */
export function getRequestHostname(req: Request, parsedUrl?: URL): string {
  const hostHeader = req.headers.get("Host");
  if (hostHeader !== null) {
    return parseStrictHostHeader(hostHeader) ?? "";
  }
  try {
    return normalizeHostname((parsedUrl ?? new URL(req.url)).hostname);
  } catch {
    return "";
  }
}

/**
 * Validates that the incoming request targets an allowed local Host.
 *
 * Blocks DNS-rebinding attacks where a remote domain resolves to `127.0.0.1`
 * and sends requests with `Host: evil.example:11435`.
 *
 * @param req - Incoming HTTP or WebSocket upgrade request.
 * @param allowedHosts - Optional explicit host allowlist. Defaults to loopback hosts.
 * @param parsedUrl - Optional pre-parsed `URL` for `req.url` to avoid duplicate URL parsing.
 * @returns `true` when the request's Host header and URL host are permitted.
 */
export function isAllowedHostHeader(
  req: Request,
  allowedHosts: ReadonlySet<string> = LOOPBACK_HOSTS,
  parsedUrl?: URL,
): boolean {
  const hostHeader = req.headers.get("Host");
  if (hostHeader !== null) {
    const parsedHost = parseStrictHostHeader(hostHeader);
    if (!parsedHost || !allowedHosts.has(parsedHost)) {
      return false;
    }
  }

  try {
    const urlHost = normalizeHostname((parsedUrl ?? new URL(req.url)).hostname);
    return Boolean(urlHost) && allowedHosts.has(urlHost);
  } catch {
    return false;
  }
}

/**
 * Returns whether an Origin is allowed to talk to this request's host.
 *
 * Because LlamaForge binds strictly to `127.0.0.1`, both the origin and request
 * hostnames must belong to the loopback allowlist. Matching an arbitrary
 * non-loopback `originHost === requestHost` is rejected to prevent DNS rebinding.
 *
 * @param originHostname - Hostname parsed from the Origin header.
 * @param requestHostname - Hostname the request was sent to.
 * @returns `true` when both hosts are loopback addresses.
 */
export function isAllowedOriginHost(originHostname: string, requestHostname: string): boolean {
  const originHost = normalizeHostname(originHostname);
  const requestHost = normalizeHostname(requestHostname);
  if (!originHost || !requestHost) return false;
  return isLoopbackHostname(originHost) && isLoopbackHostname(requestHost);
}

/**
 * Validates that an Origin header matches the server's host allowlist and, in
 * production, matches the request's TCP port.
 *
 * @param req - Incoming HTTP or WebSocket request.
 * @param originHeader - Raw Origin header value.
 * @param parsedUrl - Optional pre-parsed `URL` for `req.url`.
 * @returns `true` when the Origin is permitted.
 */
function isAllowedOriginForRequest(req: Request, originHeader: string, parsedUrl?: URL): boolean {
  if (!isAllowedHostHeader(req, LOOPBACK_HOSTS, parsedUrl)) return false;
  const originUrl = parseOriginUrl(originHeader);
  if (!originUrl) return false;
  if (!isAllowedOriginHost(originUrl.hostname, getRequestHostname(req, parsedUrl))) {
    return false;
  }
  if (isProductionMode()) {
    try {
      const requestUrl = parsedUrl ?? new URL(req.url);
      if (effectivePort(originUrl) !== effectivePort(requestUrl)) {
        return false;
      }
    } catch {
      return false;
    }
  }
  return true;
}

/**
 * Validates the Origin header for a WebSocket upgrade.
 *
 * Browsers always send Origin on WebSocket handshakes. Missing or unexpected
 * origins are rejected so a third-party page cannot subscribe to `/ws`.
 *
 * @param req - Incoming upgrade request.
 * @param parsedUrl - Optional pre-parsed `URL` for `req.url`.
 * @returns `true` when the upgrade may proceed.
 */
export function isAllowedWebSocketOrigin(req: Request, parsedUrl?: URL): boolean {
  const originHeader = req.headers.get("Origin");
  if (!originHeader) return false;
  return isAllowedOriginForRequest(req, originHeader, parsedUrl);
}

/**
 * Validates the Origin header for state-changing HTTP API routes.
 *
 * Same-origin browser requests send Origin. Non-browser clients (tests, curl)
 * talking to loopback often omit it; those are allowed only when the request
 * host itself is loopback.
 *
 * @param req - Incoming HTTP request.
 * @param parsedUrl - Optional pre-parsed `URL` for `req.url`.
 * @returns `true` when the mutation may proceed.
 */
export function isAllowedMutationOrigin(req: Request, parsedUrl?: URL): boolean {
  if (!isAllowedHostHeader(req, LOOPBACK_HOSTS, parsedUrl)) return false;
  const originHeader = req.headers.get("Origin");

  if (!originHeader) {
    return isLoopbackHostname(getRequestHostname(req, parsedUrl));
  }

  return isAllowedOriginForRequest(req, originHeader, parsedUrl);
}

/**
 * Returns whether an HTTP method can change server state.
 *
 * @param method - HTTP method string.
 * @returns `true` for POST, PUT, PATCH, and DELETE.
 */
export function isMutatingMethod(method: string): boolean {
  const normalized = method.toUpperCase();
  return (
    normalized === "POST" ||
    normalized === "PUT" ||
    normalized === "PATCH" ||
    normalized === "DELETE"
  );
}
