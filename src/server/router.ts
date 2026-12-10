/**
 * @packageDocumentation
 * Top-level HTTP and WebSocket router for the LlamaForge Bun backend.
 *
 * Enforces Host/Origin checks, serves production static assets, wraps all API
 * domain handlers in a single error boundary, and dispatches WebSocket frames.
 */

import path from "node:path";
import type { Server, ServerWebSocket } from "bun";
import { getHardwareInfo } from "./hardwareProbe";
import { logAccess, logVerbose } from "./logger";
import {
  createModelRefreshCoordinator,
  type ModelRefreshCoordinator,
} from "./modelRefreshCoordinator";
import {
  isAllowedHostHeader,
  isAllowedMutationOrigin,
  isAllowedWebSocketOrigin,
  isMutatingMethod,
  isProductionMode,
} from "./origin";
import { handleAttachmentRoutes } from "./routes/attachments";
import { handleChatRoutes } from "./routes/chats";
import { jsonResponse, resolveContainedPath, routeErrorResponse } from "./routes/httpHelpers";
import { handlePresetRoutes } from "./routes/presets";
import { handleServerRoutes } from "./routes/server";
import { dispatchClientFrame, handleClientSocketClosed, observeWebSocketTask } from "./wsControl";
import { addConnection, recordPong, removeConnection } from "./wsHub";

/**
 * Current hardware probe implementation used by backend routing.
 *
 * This value may be replaced during testing to avoid calling the real
 * hardware probe and to exercise predictable responses.
 */
export let getHardwareInfoImpl = getHardwareInfo;

/**
 * Overrides the runtime hardware probe implementation for test injection.
 *
 * @param override - Object containing a replacement `getHardwareInfo` implementation.
 * @returns No return value.
 * @internal
 */
export function __setHardwareProbe(override: { getHardwareInfo: typeof getHardwareInfo }) {
  getHardwareInfoImpl = override.getHardwareInfo;
}

/**
 * Checks whether an HTTP method is safe for static file serving.
 *
 * @param method - Incoming request method.
 * @returns `true` for static asset-safe methods.
 */
function isStaticMethod(method: string): boolean {
  return method === "GET" || method === "HEAD";
}

/**
 * Determines whether a pathname looks like a static asset request.
 *
 * @param pathname - URL pathname to inspect.
 * @returns `true` when the pathname points to an asset-like resource.
 */
function isAssetLikePath(pathname: string): boolean {
  if (pathname === "/") return false;
  if (pathname.startsWith("/assets/")) return true;
  return path.posix.basename(pathname).includes(".");
}

/**
 * Determines whether the client prefers an HTML document response.
 *
 * @param req - Incoming HTTP request.
 * @returns `true` when the request accepts HTML content.
 */
function wantsHtmlDocument(req: Request): boolean {
  const accept = req.headers.get("accept")?.toLowerCase() ?? "";
  return accept.includes("text/html") || accept.includes("application/xhtml+xml");
}

/** Matches content-hashed Bun (`/chunk-<hash>.*`) or Vite (`/assets/<name>-<hash>.*`) assets. */
const IMMUTABLE_HASHED_ASSET_PATTERN =
  /^\/(?:chunk-[a-z0-9]+\.[a-z0-9]+|assets\/.+-[a-z0-9_-]{8,}\.[a-z0-9]+)$/i;

/**
 * Resolves the `Cache-Control` header value for a static production asset.
 *
 * Content-hashed JS/CSS/font bundles can be cached immutably; unhashed static
 * files get a short cache window.
 *
 * @param pathname - Requested static asset pathname.
 * @returns HTTP `Cache-Control` directive string.
 */
function staticAssetCacheControl(pathname: string): string {
  return IMMUTABLE_HASHED_ASSET_PATTERN.test(pathname)
    ? "public, max-age=31536000, immutable"
    : "public, max-age=3600";
}

/**
 * Checks whether an `If-None-Match` header matches the candidate weak or strong ETag.
 *
 * @param headerValue - Raw `If-None-Match` request header.
 * @param etag - Weak ETag generated for the static file.
 * @returns `true` when the client's cached copy matches and `304 Not Modified` should be sent.
 */
function matchesIfNoneMatch(headerValue: string | null, etag: string): boolean {
  if (!headerValue) return false;
  const trimmed = headerValue.trim();
  if (trimmed === "*") return true;
  const normalizeWeak = (tag: string) => tag.trim().replace(/^W\//, "");
  const target = normalizeWeak(etag);
  for (const part of trimmed.split(",")) {
    if (normalizeWeak(part) === target) return true;
  }
  return false;
}

/**
 * Builds a static file HTTP response with weak `ETag` and `304 Not Modified` support,
 * falling back cleanly when a test double replaces `Bun.file` without `.stat()`.
 *
 * @param req - Incoming GET/HEAD request.
 * @param file - Bun file handle pointing to the resolved static asset.
 * @param cacheControl - `Cache-Control` directive string.
 * @returns `200 OK` file response, `304 Not Modified`, or `null` when the file is absent.
 */
async function buildStaticFileResponse(
  req: Request,
  file: ReturnType<typeof Bun.file>,
  cacheControl: string,
): Promise<Response | null> {
  let etag: string | undefined;
  let confirmedFile = false;
  if (typeof file.stat === "function") {
    try {
      const stat = await file.stat();
      if (!stat.isFile()) return null;
      confirmedFile = true;
      etag = `W/"${stat.size}-${Math.trunc(stat.mtimeMs)}"`;
    } catch (err: unknown) {
      const code =
        err && typeof err === "object" && "code" in err
          ? String((err as { code: unknown }).code)
          : undefined;
      if (code === "ENOENT" || code === "ENOTDIR" || code === "EISDIR") {
        return null;
      }
      // Non-filesystem Blob test doubles throw without a POSIX errno; fall back to `exists()`.
    }
  }
  if (!confirmedFile && !(await file.exists())) {
    return null;
  }

  const headers: Record<string, string> = {
    "Cache-Control": cacheControl,
    ...(etag ? { ETag: etag } : {}),
  };

  if (etag && matchesIfNoneMatch(req.headers.get("if-none-match"), etag)) {
    return new Response(null, { status: 304, headers });
  }

  return new Response(req.method === "HEAD" ? null : file, { headers });
}

/**
 * Serves built frontend assets and SPA document fallbacks in production mode.
 *
 * @param req - Incoming HTTP request.
 * @param url - Parsed request URL.
 * @param staticRoot - Resolved absolute directory containing built client assets.
 * @returns Static file, 304 Not Modified, or 404 response.
 */
async function serveProductionStaticAsset(
  req: Request,
  url: URL,
  staticRoot: string,
): Promise<Response> {
  if (!isStaticMethod(req.method)) {
    return new Response("Not Found", { status: 404 });
  }

  const relativeUrlPath = url.pathname.replace(/^\/+/, "");
  const requestedPath = resolveContainedPath(staticRoot, relativeUrlPath);

  if (requestedPath && url.pathname !== "/") {
    const assetResponse = await buildStaticFileResponse(
      req,
      Bun.file(requestedPath),
      staticAssetCacheControl(url.pathname),
    );
    if (assetResponse) return assetResponse;
  } else if (!requestedPath && isAssetLikePath(url.pathname)) {
    return new Response("Not Found", { status: 404 });
  }

  const isDocumentRequest =
    url.pathname === "/" || (!isAssetLikePath(url.pathname) && wantsHtmlDocument(req));
  if (!isDocumentRequest) {
    return new Response("Not Found", { status: 404 });
  }

  const indexPath = resolveContainedPath(staticRoot, "index.html");
  if (!indexPath) {
    return new Response("Not Found", { status: 404 });
  }
  const indexResponse = await buildStaticFileResponse(req, Bun.file(indexPath), "no-cache");
  return indexResponse ?? new Response("Not Found", { status: 404 });
}

/**
 * The Bun server surface used by {@link createRouter}'s fetch handler.
 * Only WebSocket upgrades are read; HTTP callers may pass a no-op `upgrade`.
 */
export type RouterServer = Pick<Server<unknown>, "upgrade">;

/**
 * Optional runtime dependencies injected into {@link createRouter}.
 */
export interface CreateRouterOptions {
  /** Shared model refresh coordinator; defaults to an isolated per-router coordinator. */
  modelCoordinator?: ModelRefreshCoordinator | undefined;
  /** Optional directory for built production frontend assets; defaults to `dist/client`. */
  staticRoot?: string | undefined;
}

/**
 * Creates the main application router for HTTP and WebSocket requests.
 *
 * @param options - Optional shared dependencies such as the startup model coordinator.
 * @returns An object containing `fetch` and `websocket` handlers compatible with `Bun.serve`.
 * @example
 * ```typescript
 * const router = createRouter();
 * Bun.serve({
 *   fetch: router.fetch,
 *   websocket: router.websocket,
 * });
 * ```
 */
export function createRouter(options: CreateRouterOptions = {}) {
  const modelCoordinator = options.modelCoordinator ?? createModelRefreshCoordinator();
  const resolvedStaticRoot = path.resolve(
    options.staticRoot ?? path.resolve(process.cwd(), "dist/client"),
  );
  const isProd = isProductionMode();

  return {
    /**
     * Handles all HTTP requests routed through the Bun backend.
     *
     * @param req - Incoming HTTP request.
     * @param server - Bun server instance used for WebSocket upgrades.
     * @returns Response to send to the client, or `undefined` when a WebSocket upgrade succeeds.
     */
    async fetch(req: Request, server: RouterServer): Promise<Response | undefined> {
      let url: URL;
      try {
        url = new URL(req.url);
      } catch {
        return jsonResponse({ error: "Forbidden host." }, 403);
      }

      if (!isAllowedHostHeader(req, undefined, url)) {
        return jsonResponse({ error: "Forbidden host." }, 403);
      }

      if (url.pathname === "/ws") {
        logAccess(`API Request: ${req.method} ${url.pathname}`);
        if (!isAllowedWebSocketOrigin(req, url)) {
          return jsonResponse({ error: "Forbidden origin." }, 403);
        }
        if (server.upgrade(req, { data: null })) {
          return; // upgrade successful
        }
        return new Response("Upgrade failed", { status: 400 });
      }

      if (isProd && !url.pathname.startsWith("/api/") && !url.pathname.startsWith("/health")) {
        logVerbose(`Static Asset: ${req.method} ${url.pathname}`);
        return serveProductionStaticAsset(req, url, resolvedStaticRoot);
      }

      logAccess(`API Request: ${req.method} ${url.pathname}`);

      if (isMutatingMethod(req.method) && url.pathname.startsWith("/api/")) {
        if (!isAllowedMutationOrigin(req, url)) {
          return jsonResponse({ error: "Forbidden origin." }, 403);
        }
      }

      try {
        const serverResponse = await handleServerRoutes(req, url, {
          modelCoordinator,
          getHardwareProbe: () => getHardwareInfoImpl,
        });
        if (serverResponse) return serverResponse;

        const chatResponse = await handleChatRoutes(req, url);
        if (chatResponse) return chatResponse;

        const presetResponse = await handlePresetRoutes(req, url);
        if (presetResponse) return presetResponse;

        const attachmentResponse = await handleAttachmentRoutes(req, url);
        if (attachmentResponse) return attachmentResponse;

        return new Response("Not Found", { status: 404 });
      } catch (err: unknown) {
        return routeErrorResponse(err, "Internal server error.");
      }
    },
    websocket: {
      /**
       * Handles inbound WebSocket control frames from the client.
       *
       * @param ws - WebSocket connection that sent the message.
       * @param message - Raw WebSocket message payload.
       * @returns No return value.
       */
      message(ws: ServerWebSocket<unknown>, message: string | Buffer) {
        observeWebSocketTask(dispatchClientFrame(ws, message));
      },
      /**
       * Registers a newly opened WebSocket connection.
       *
       * @param ws - Open WebSocket connection.
       * @returns No return value.
       */
      open(ws: ServerWebSocket<unknown>) {
        addConnection(ws);
      },
      /**
       * Records heartbeat activity from a connected WebSocket client.
       *
       * @param ws - WebSocket connection that responded to a ping.
       * @returns No return value.
       */
      pong(ws: ServerWebSocket<unknown>) {
        recordPong(ws);
      },
      /**
       * Cleans up a closing WebSocket connection and cancels pending approvals tied to disconnected clients.
       *
       * @param ws - WebSocket connection that closed.
       * @returns No return value.
       */
      close(ws: ServerWebSocket<unknown>) {
        removeConnection(ws);
        observeWebSocketTask(handleClientSocketClosed());
      },
    },
  };
}
