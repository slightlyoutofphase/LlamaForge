/**
 * @packageDocumentation
 * Inbound WebSocket control frames for generation lifetime.
 *
 * Disconnect, unload, and the last browser tab closing must abort inference.
 * Leaving the llama-server stream running after the page has gone away is what
 * lets a later reconnect paint tokens the user already tried to stop.
 */

import type { ServerWebSocket } from "bun";
import type { GenerationAbortReason } from "./generationRegistry";
import { logError } from "./logger";
import { abortAllGenerations, abortGeneration } from "./streamProxy";
import { cancelPendingApprovals } from "./tools";
import {
  getConnectionCount,
  hasConnection,
  recordActivity,
  setDeadSocketDropHandler,
} from "./wsHub";

/**
 * Reads a JSON object field as a string.
 *
 * @param record - Parsed client frame.
 * @param key - Field name.
 * @returns The string value, or `null` when the field is missing or empty.
 */
function readString(record: Record<string, unknown>, key: string): string | null {
  const value = record[key];
  return typeof value === "string" && value.length > 0 ? value : null;
}

/**
 * Aborts every active generation synchronously when no browser socket remains.
 *
 * @param reason - Why the generations are stopping.
 * @returns No return value.
 */
function abortIfNoClients(reason: GenerationAbortReason): void {
  if (getConnectionCount() !== 0) return;
  abortAllGenerations(reason);
  cancelPendingApprovals(undefined, reason === "unloaded" ? "unloaded" : "disconnected");
}

/**
 * Logs a WebSocket handler failure without closing the socket.
 *
 * The Bun server does not catch promise rejections from `message` or `close`.
 * Attaching this keeps a bad frame from becoming an unhandled rejection.
 *
 * @param task - Handler promise that may reject.
 * @returns No return value.
 */
export function observeWebSocketTask(task: Promise<void>): void {
  void task.catch((err: unknown) => {
    logError("WebSocket frame handling failed", err);
  });
}

/**
 * Handles one client WebSocket payload.
 *
 * @param ws - Socket that sent the payload. Activity on it resets the stale timer.
 * @param raw - Raw text or binary frame.
 * @returns A promise that resolves once any requested abort has been issued.
 */
export async function dispatchClientFrame(
  ws: ServerWebSocket<unknown>,
  raw: string | Buffer,
): Promise<void> {
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw.toString());
  } catch {
    return;
  }
  if (!parsed || typeof parsed !== "object") return;
  recordActivity(ws);
  const frame = parsed as Record<string, unknown>;
  if (frame["type"] === "heartbeat") return;
  if (frame["type"] === "session_close") {
    // Only stop inference when no other browser tab is connected.
    // Check synchronously with static imports so a concurrent reconnect cannot race.
    const count = getConnectionCount();
    const isSoleClient = count === 0 || (count === 1 && hasConnection(ws));
    if (!isSoleClient) return;
    abortAllGenerations("disconnected");
    cancelPendingApprovals(undefined, "disconnected");
    return;
  }
  if (frame["type"] === "cancel") {
    const chatId = readString(frame, "chatId");
    if (!chatId) return;
    const generationId = readString(frame, "generationId");
    if (generationId) abortGeneration(generationId, "cancelled");
    // The follow-up after a tool call uses a new generation id. Stop must
    // reach that generation even when the client still has the previous id.
    abortGeneration(chatId, "cancelled");
  }
}

/**
 * Stops inference after the last browser socket closes.
 *
 * An explicit `session_close` frame already aborted. Calling this again is a
 * no-op when nothing is left running, and it still covers a tab that died
 * without sending that frame.
 *
 * @returns A promise that resolves once the empty-client check has finished.
 */
export async function handleClientSocketClosed(): Promise<void> {
  abortIfNoClients("disconnected");
}

setDeadSocketDropHandler(() => {
  observeWebSocketTask(handleClientSocketClosed());
});
