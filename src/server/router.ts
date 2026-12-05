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
import { logAccess } from "./logger";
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
 * Serves built frontend assets and SPA document fallbacks in production mode.
 *
 * @param req - Incoming HTTP request.
 * @param url - Parsed request URL.
 * @param staticRootOverride - Optional directory containing the built client assets; defaults to `dist/client`.
 * @returns Static file or 404 response.
 */
async function serveProductionStaticAsset(
  req: Request,
  url: URL,
  staticRootOverride?: string,
): Promise<Response> {
  if (!isStaticMethod(req.method)) {
    return new Response("Not Found", { status: 404 });
  }

  const staticRoot = path.resolve(staticRootOverride ?? path.resolve(process.cwd(), "dist/client"));
  const relativeUrlPath = url.pathname.replace(/^\/+/, "");
  const requestedPath = resolveContainedPath(staticRoot, relativeUrlPath);

  if (requestedPath) {
    const requestedFile = Bun.file(requestedPath);
    if (url.pathname !== "/" && (await requestedFile.exists())) {
      return new Response(requestedFile, {
        headers: {
          "Cache-Control": staticAssetCacheControl(url.pathname),
        },
      });
    }
  } else if (isAssetLikePath(url.pathname)) {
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
  const indexFile = Bun.file(indexPath);
  if (!(await indexFile.exists())) {
    return new Response("Not Found", { status: 404 });
  }

  return new Response(indexFile, {
    headers: {
      "Cache-Control": "no-cache",
    },
  });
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

  return {
    /**
     * Handles all HTTP requests routed through the Bun backend.
     *
     * @param req - Incoming HTTP request.
     * @param server - Bun server instance used for WebSocket upgrades.
     * @returns Response to send to the client, or `undefined` when a WebSocket upgrade succeeds.
     */
    async fetch(req: Request, server: RouterServer): Promise<Response | undefined> {
      if (!isAllowedHostHeader(req)) {
        return jsonResponse({ error: "Forbidden host." }, 403);
      }

      const url = new URL(req.url);
      logAccess(`API Request: ${req.method} ${url.pathname}`);

      if (url.pathname === "/ws") {
        if (!isAllowedWebSocketOrigin(req)) {
          return jsonResponse({ error: "Forbidden origin." }, 403);
        }
        if (server.upgrade(req, { data: null })) {
          return; // upgrade successful
        }
        return new Response("Upgrade failed", { status: 400 });
      }

      if (isMutatingMethod(req.method) && url.pathname.startsWith("/api/")) {
        if (!isAllowedMutationOrigin(req)) {
          return jsonResponse({ error: "Forbidden origin." }, 403);
        }
      }

      if (
        isProductionMode() &&
        !url.pathname.startsWith("/api/") &&
        !url.pathname.startsWith("/health")
      ) {
        return serveProductionStaticAsset(req, url, options.staticRoot);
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
