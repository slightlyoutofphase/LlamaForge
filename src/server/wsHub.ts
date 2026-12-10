/**
 * @packageDocumentation
 * Registry for WebSocket connections to broadcast frames.
 * Manages client lifecycle (add/remove) and various broadcast helpers.
 */

import type { LlamaServerStatus, WsFrame } from "../shared/types";
import type { ServerWebSocket } from "bun";
import { logWarn } from "./logger";
const connections = new Set<ServerWebSocket<unknown>>();
const MAX_BUFFER_SIZE = 200;
/**
 * Fixed-capacity circular ring buffer of pre-serialized `log` WebSocket frames
 * so `broadcastLog` stringifies once and `addConnection` replays in O(1) per entry.
 */
const logBuffer = new Array<string>(MAX_BUFFER_SIZE);
let logBufferHead = 0;
let logBufferCount = 0;

/**
 * Appends a pre-serialized log frame into the fixed-capacity circular buffer.
 *
 * @param serialized - JSON-encoded `log` frame.
 * @returns No return value.
 */
function pushLogBuffer(serialized: string): void {
  if (logBufferCount < MAX_BUFFER_SIZE) {
    logBuffer[(logBufferHead + logBufferCount) % MAX_BUFFER_SIZE] = serialized;
    logBufferCount += 1;
  } else {
    logBuffer[logBufferHead] = serialized;
    logBufferHead = (logBufferHead + 1) % MAX_BUFFER_SIZE;
  }
}

interface SocketHealth {
  /** Last inbound client activity: protocol pong, heartbeat, or any message. */
  lastInboundAt: number;
  /** Consecutive scheduled checks with no inbound activity and no event-loop stall. */
  missedPings: number;
}

const socketHealth = new WeakMap<ServerWebSocket<unknown>, SocketHealth>();

/**
 * How often the server pings each browser socket and emits an application heartbeat.
 * Menu panels and token rendering can stall a tick; the stall check below refuses
 * to treat that delay as a dead browser.
 */
export const WS_PING_INTERVAL_MS = 15_000;

/**
 * Inbound silence required before a scheduled check counts as a missed ping.
 * Two consecutive misses close the socket. A single late timer tick does not.
 */
export const WS_STALE_THRESHOLD_MS = 45_000;

const MISSED_PINGS_TO_CLOSE = 2;
/** Maximum queued bytes tolerated on a backpressured socket before dropping it. */
const MAX_WS_BUFFERED_BYTES = 4 * 1024 * 1024;
let pingInterval: ReturnType<typeof setInterval> | null = null;
let lastHeartbeatTickAt = 0;
let deadSocketDropHandler: (() => void) | null = null;

/**
 * Registers a synchronous callback invoked when {@link dropSocket} fails to
 * close an already-dead socket and Bun's `websocket.close` handler will not fire.
 *
 * @param handler - Callback that handles post-close cleanup (e.g. aborting generations).
 * @returns No return value.
 */
export function setDeadSocketDropHandler(handler: (() => void) | null): void {
  deadSocketDropHandler = handler;
}

/**
 * Notes that a browser socket is still receiving and answering.
 *
 * Protocol pongs are not sufficient on their own: a token flood can leave the
 * ping frame queued behind unsent deltas, so the page also sends heartbeats
 * and every client message counts.
 *
 * @param ws - Socket that just produced inbound traffic.
 * @returns No return value.
 */
export function recordActivity(ws: ServerWebSocket<unknown>): void {
  const health = socketHealth.get(ws);
  if (!health) return;
  health.lastInboundAt = Date.now();
  health.missedPings = 0;
}

/**
 * Sends one protocol ping and one small application heartbeat.
 *
 * A failed ping is a miss for a later tick to judge. It does not drop the
 * socket on its own, because backpressure during inference is not a disconnect.
 *
 * @param ws - Socket to probe.
 * @param getHeartbeatPayload - Lazy supplier for the shared tick heartbeat JSON string.
 * @returns No return value.
 */
function probeSocket(ws: ServerWebSocket<unknown>, getHeartbeatPayload: () => string): void {
  try {
    if (typeof ws.ping !== "function") return;
    const pingResult = ws.ping();
    if (typeof pingResult === "number" && pingResult < 0) {
      return;
    }
  } catch {
    return;
  }
  sendPayload(ws, getHeartbeatPayload());
}

/**
 * Closes a socket the browser has stopped answering.
 *
 * @param ws - Socket to remove and close.
 * @param reason - Close reason sent to the browser when the socket still accepts it.
 * @returns No return value.
 */
function dropSocket(ws: ServerWebSocket<unknown>, reason: string): void {
  connections.delete(ws);
  socketHealth.delete(ws);
  stopHeartbeatIfEmpty();
  try {
    ws.close(1001, reason);
  } catch {
    // Connection already dead — Bun will not invoke the websocket.close callback,
    // so run the empty-client handler directly to abort orphaned generations.
    if (deadSocketDropHandler) {
      deadSocketDropHandler();
    } else {
      void import("./wsControl")
        .then(({ handleClientSocketClosed }) => handleClientSocketClosed())
        .catch(() => {});
    }
  }
}

/**
 * Starts the periodic heartbeat loop used to detect stale WebSocket clients.
 *
 * @returns No return value.
 */
function startHeartbeat(): void {
  if (pingInterval) return;
  lastHeartbeatTickAt = Date.now();
  pingInterval = setInterval(() => {
    const now = Date.now();
    const sinceLastTick = lastHeartbeatTickAt === 0 ? 0 : now - lastHeartbeatTickAt;
    const stalled = sinceLastTick > WS_STALE_THRESHOLD_MS;
    lastHeartbeatTickAt = now;
    let cachedHeartbeatPayload: string | null = null;
    const getHeartbeatPayload = (): string => {
      if (cachedHeartbeatPayload === null) {
        cachedHeartbeatPayload = JSON.stringify({ type: "heartbeat", ts: now });
      }
      return cachedHeartbeatPayload;
    };
    for (const ws of connections) {
      const health = socketHealth.get(ws);
      if (!health) continue;
      if (stalled) {
        // The event loop was busy (a menu fetch, a long synchronous stretch).
        // The browser did not get a fair chance to answer the previous ping.
        health.missedPings = 0;
        probeSocket(ws, getHeartbeatPayload);
        continue;
      }
      if (now - health.lastInboundAt <= WS_STALE_THRESHOLD_MS) {
        health.missedPings = 0;
        probeSocket(ws, getHeartbeatPayload);
        continue;
      }
      health.missedPings += 1;
      if (health.missedPings >= MISSED_PINGS_TO_CLOSE) {
        dropSocket(ws, "Heartbeat timeout");
        logWarn("[wsHub] Closing stale WebSocket (no pong received)");
        continue;
      }
      probeSocket(ws, getHeartbeatPayload);
    }
  }, WS_PING_INTERVAL_MS);
  if (typeof pingInterval === "object" && pingInterval !== null && "unref" in pingInterval) {
    (pingInterval as { unref?: () => void }).unref?.();
  }
}

/**
 * Stops the heartbeat timer when there are no active WebSocket clients left.
 *
 * @returns No return value.
 */
function stopHeartbeatIfEmpty(): void {
  if (connections.size === 0 && pingInterval) {
    clearInterval(pingInterval);
    pingInterval = null;
    lastHeartbeatTickAt = 0;
  }
}

/**
 * Adds a new WebSocket connection to the broadcast registry.
 *
 * @param ws - The newly opened {@link ServerWebSocket}.
 * @returns No return value.
 */
export function addConnection(ws: ServerWebSocket<unknown>): void {
  connections.add(ws);
  socketHealth.set(ws, { lastInboundAt: Date.now(), missedPings: 0 });
  // Send buffered logs to new connection; abort replay if the socket closes mid-stream.
  for (let i = 0; i < logBufferCount; i++) {
    if (!connections.has(ws)) break;
    const payload = logBuffer[(logBufferHead + i) % MAX_BUFFER_SIZE];
    if (payload) sendPayload(ws, payload);
  }
  if (connections.size > 0) {
    startHeartbeat();
  }
}

/**
 * Removes a WebSocket connection from the broadcast registry.
 *
 * @param ws - The {@link ServerWebSocket} that has closed.
 * @returns No return value.
 */
export function removeConnection(ws: ServerWebSocket<unknown>): void {
  connections.delete(ws);
  socketHealth.delete(ws);
  stopHeartbeatIfEmpty();
}

/**
 * Records a pong response from a WebSocket client, updating its last-seen time.
 *
 * @param ws - The {@link ServerWebSocket} that responded to a ping.
 * @returns No return value.
 */
export function recordPong(ws: ServerWebSocket<unknown>): void {
  recordActivity(ws);
}

/**
 * Closes every registered browser socket.
 *
 * Used when the process itself is going away so the page observes a close
 * frame instead of a half-open connection that keeps the composer in a
 * generating state.
 *
 * @param code - WebSocket close code.
 * @param reason - Short close reason.
 * @returns No return value.
 */
export function closeAllConnections(code = 1001, reason = "Server shutting down"): void {
  for (const ws of connections) {
    connections.delete(ws);
    socketHealth.delete(ws);
    try {
      ws.close(code, reason);
    } catch {
      // Connection already dead
    }
  }
  stopHeartbeatIfEmpty();
}

/**
 * Returns the number of currently registered WebSocket connections.
 *
 * @returns Active connection count.
 */
export function getConnectionCount(): number {
  return connections.size;
}

/**
 * Returns whether the given WebSocket is currently registered.
 *
 * @param ws - WebSocket instance to check.
 * @returns `true` when the socket is in the active connection set.
 */
export function hasConnection(ws: ServerWebSocket<unknown>): boolean {
  return connections.has(ws);
}

/**
 * Sends a JSON payload to a WebSocket client, dropping closed or wedged sockets.
 *
 * In Bun's `ServerWebSocket.send` contract:
 * - `> 0`: bytes written immediately.
 * - `0`: socket is closed/dropped and must be removed from the registry.
 * - `-1`: backpressure (queued); keep the socket unless buffered bytes grow unbounded.
 *
 * @param ws - Target WebSocket.
 * @param data - Serialized frame text.
 * @returns `true` when the send was accepted.
 */
function sendPayload(ws: ServerWebSocket<unknown>, data: string): boolean {
  try {
    const result = ws.send(data);
    if (result === 0) {
      dropSocket(ws, "Socket closed");
      return false;
    }
    if (typeof result === "number" && result < 0) {
      const buffered = typeof ws.getBufferedAmount === "function" ? ws.getBufferedAmount() : 0;
      if (buffered > MAX_WS_BUFFERED_BYTES) {
        dropSocket(ws, "Backpressure limit exceeded");
        logWarn("[wsHub] Dropping wedged WebSocket exceeding buffered byte limit", { buffered });
        return false;
      }
      // The browser is momentarily behind (a large render, an open menu, a token flood).
      // Drop this frame and keep the socket.
      return false;
    }
    return true;
  } catch (err) {
    dropSocket(ws, "Send failed");
    logWarn("Failed to send frame to websocket, removing connection:", err);
    return false;
  }
}

/**
 * Broadcasts a standard WebSocket frame to all connected clients.
 *
 * @param frame - The {@link WsFrame} to stringify and send.
 * @returns No return value.
 */
export function broadcast(frame: WsFrame): void {
  if (connections.size === 0) return;
  const data = JSON.stringify(frame);
  for (const ws of connections) {
    sendPayload(ws, data);
  }
}

/**
 * Broadcasts the current model server status to all clients.
 *
 * @param status - The new {@link LlamaServerStatus}.
 * @returns No return value.
 */
export function broadcastStatus(status: LlamaServerStatus): void {
  broadcast({ type: "server_status", status });
}

/**
 * Broadcasts real-time model-loading progress to all connected clients.
 *
 * @param progress - Overall completion percentage (`0`–`100`), or `null` when indeterminate.
 * @param stage - Active `llama-server` loading stage identifier.
 * @param detail - Optional human-readable description of the active stage.
 * @returns No return value.
 */
export function broadcastLoadProgress(
  progress: number | null,
  stage: string,
  detail?: string,
): void {
  broadcast({
    type: "load_progress",
    progress,
    stage,
    ...(detail ? { detail } : {}),
  });
}

/**
 * Broadcasts a system log message to all clients.
 *
 * @param level - The severity level of the log.
 * @param message - The text content of the log message.
 * @returns No return value.
 */
export function broadcastLog(level: string, message: string): void {
  const normalizedLevel: Extract<WsFrame, { type: "log" }>["level"] =
    level === "info" ||
    level === "warn" ||
    level === "error" ||
    level === "debug" ||
    level === "server"
      ? level
      : "server";
  const logFrame: Extract<WsFrame, { type: "log" }> = {
    type: "log",
    level: normalizedLevel,
    body: message,
    ts: Date.now(),
  };
  const serialized = JSON.stringify(logFrame);
  pushLogBuffer(serialized);
  if (connections.size === 0) return;
  for (const ws of connections) {
    sendPayload(ws, serialized);
  }
}
/**
 * Removes all active WebSocket connections and clears the log buffer.
 * Primarily used for ensuring isolation between automated tests.
 *
 * @returns No return value.
 */
export function clearConnections(): void {
  connections.clear();
  logBufferHead = 0;
  logBufferCount = 0;
  logBuffer.fill("");
  stopHeartbeatIfEmpty();
}
