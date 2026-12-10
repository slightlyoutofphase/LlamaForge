/**
 * @packageDocumentation
 * Estimates the token occupancy of a chat relative to the loaded context window.
 */

import type { ChatContextUsage, MessageMetrics } from "../shared/types";
import { getServerStatus } from "./llamaServer";
import { getDb } from "./persistence/db";

const MAX_OCCUPANCY_CACHE_ENTRIES = 500;

/** Last completion occupancy, kept after unload so the meter does not rebuild a prompt. */
const lastOccupancyByChat = new Map<string, number>();

/** Last context-usage result that can be reused while the memo key is unchanged. */
let contextUsageCache: { key: string; usage: ChatContextUsage } | null = null;

/**
 * Remembers `cache_n + prompt_n + predicted_n` for a chat using LRU eviction.
 *
 * @param chatId - Chat that just finished a completion.
 * @param usedTokens - Occupancy from that completion's timings.
 * @returns No return value.
 */
export function recordChatOccupancy(chatId: string, usedTokens: number): void {
  if (!Number.isFinite(usedTokens) || usedTokens <= 0) return;
  lastOccupancyByChat.delete(chatId);
  lastOccupancyByChat.set(chatId, Math.floor(usedTokens));
  if (lastOccupancyByChat.size > MAX_OCCUPANCY_CACHE_ENTRIES) {
    const oldest = lastOccupancyByChat.keys().next().value;
    if (oldest !== undefined) lastOccupancyByChat.delete(oldest);
  }
  if (contextUsageCache?.key.startsWith(`${chatId}\0`)) contextUsageCache = null;
}

/**
 * Invalidates cached occupancy and context-usage entries for a chat after edits or deletions.
 *
 * @param chatId - Chat whose cached occupancy is now stale.
 * @returns No return value.
 */
export function invalidateChatContextUsage(chatId: string): void {
  lastOccupancyByChat.delete(chatId);
  if (contextUsageCache?.key.startsWith(`${chatId}\0`)) {
    contextUsageCache = null;
  }
}

/**
 * Clears the memoized context-usage result. Intended for tests.
 *
 * @returns No return value.
 * @internal
 */
export function __resetContextUsageCache(): void {
  contextUsageCache = null;
  lastOccupancyByChat.clear();
}

/**
 * Reads occupancy from the newest assistant metrics that came from completion timings.
 *
 * `evaluatedPromptTokens` is `cache_n + prompt_n`. `predictedTokens` is `predicted_n`.
 * The pre-send `promptTokens` estimate is not used.
 *
 * @param metrics - Persisted assistant metrics.
 * @returns Occupancy, or `null` when the timings were not stored.
 */
function occupancyFromMetrics(metrics: MessageMetrics | undefined): number | null {
  if (!metrics) return null;
  if (
    !Number.isFinite(metrics.evaluatedPromptTokens) ||
    !Number.isFinite(metrics.predictedTokens)
  ) {
    return null;
  }
  if (metrics.evaluatedPromptTokens <= 0 && metrics.predictedTokens <= 0) return null;
  return metrics.evaluatedPromptTokens + metrics.predictedTokens;
}

/**
 * Returns the last completion occupancy for a chat.
 *
 * This does not rebuild the prompt. While a model is running, `contextSize` is
 * the loaded window. After unload it is empty and the used-token number stays.
 *
 * @param chatId - Chat whose occupancy should be read.
 * @returns Context usage, or `null` when the chat does not exist.
 */
export async function getChatContextUsage(chatId: string): Promise<ChatContextUsage | null> {
  const db = getDb();
  const chatRow = db
    .query<{ updated_at: number }, [string]>("SELECT updated_at FROM chats WHERE id = ?")
    .get(chatId);
  if (!chatRow) return null;

  const summary = db
    .query<{ total: number; lastId: string | null }, [string, string]>(
      "SELECT COUNT(*) as total, (SELECT id FROM messages WHERE chat_id = ? ORDER BY position DESC LIMIT 1) as lastId FROM messages WHERE chat_id = ?",
    )
    .get(chatId, chatId);

  const server = getServerStatus();
  const contextSize =
    server.status === "running" && server.config?.contextSize ? server.config.contextSize : null;
  const cachedOccupancy = lastOccupancyByChat.get(chatId);
  const cacheKey = [
    chatId,
    String(summary?.total ?? 0),
    summary?.lastId ?? "",
    String(chatRow.updated_at),
    String(contextSize),
    String(cachedOccupancy ?? ""),
  ].join("\0");
  if (contextUsageCache?.key === cacheKey) return contextUsageCache.usage;

  let usedTokens = cachedOccupancy;
  if (usedTokens === undefined) {
    const metricIter = db
      .query<{ metrics_json: string }, [string]>(
        "SELECT metrics_json FROM messages WHERE chat_id = ? AND role = 'assistant' AND metrics_json IS NOT NULL ORDER BY position DESC",
      )
      .iterate(chatId);
    for (const row of metricIter) {
      try {
        const parsed = JSON.parse(row.metrics_json) as MessageMetrics;
        const fromMetrics = occupancyFromMetrics(parsed);
        if (fromMetrics !== null) {
          usedTokens = fromMetrics;
          break;
        }
      } catch {
        // Ignore malformed metrics_json and continue scanning older assistant rows.
      }
    }
    if (usedTokens !== undefined && usedTokens > 0) {
      recordChatOccupancy(chatId, usedTokens);
    }
  }
  const usage = { usedTokens: usedTokens ?? 0, contextSize };
  const resolvedCacheKey =
    cachedOccupancy === undefined && usedTokens !== undefined && usedTokens > 0
      ? [
          chatId,
          String(summary?.total ?? 0),
          summary?.lastId ?? "",
          String(chatRow.updated_at),
          String(contextSize),
          String(Math.floor(usedTokens)),
        ].join("\0")
      : cacheKey;
  contextUsageCache = { key: resolvedCacheKey, usage };
  return usage;
}
