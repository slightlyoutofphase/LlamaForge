/**
 * @packageDocumentation
 * In-process registry of active llama-server generations.
 * Kept separate from streamProxy so autoname can inspect the slot without a cycle.
 */

/**
 * Why an in-flight generation was aborted.
 *
 * `timeout` is an inactivity limit. The other reasons are explicit lifecycle
 * stops and must not surface as a transport failure in the chat UI.
 */
export type GenerationAbortReason = "cancelled" | "disconnected" | "unloaded" | "timeout";

export type GenerationSession = {
  chatId: string;
  controller: AbortController;
  messageId: string;
  startedAt: number;
  /** Set immediately before the session's AbortController fires. */
  abortReason?: GenerationAbortReason;
  /** Resolves once the generation's stream teardown and final DB writes have settled. */
  done?: Promise<void> | undefined;
};

const activeGenerations = new Map<string, GenerationSession>();
const settlingGenerationsByChat = new Map<string, Set<Promise<void>>>();

/**
 * Returns the live generation session map used by streamProxy.
 *
 * @returns Mutable map of generation ID to session.
 */
export function getActiveGenerations(): Map<string, GenerationSession> {
  return activeGenerations;
}

/**
 * Tracks an in-flight generation's settlement promise per chat so callers such
 * as chat deletion can await cleanup even after the session leaves {@link getActiveGenerations}.
 *
 * @param chatId - Chat ID owning the generation.
 * @param donePromise - Promise that resolves after stream cleanup and DB writes complete.
 * @returns No return value.
 */
export function registerGenerationSettlement(chatId: string, donePromise: Promise<void>): void {
  let set = settlingGenerationsByChat.get(chatId);
  if (!set) {
    set = new Set();
    settlingGenerationsByChat.set(chatId, set);
  }
  const tracked = donePromise
    .catch(() => {})
    .finally(() => {
      const current = settlingGenerationsByChat.get(chatId);
      current?.delete(tracked);
      if (current && current.size === 0) {
        settlingGenerationsByChat.delete(chatId);
      }
    });
  set.add(tracked);
}

/**
 * Waits for all active or recently aborted generations belonging to `chatId` to
 * finish their teardown and database writes, bounded by `timeoutMs`.
 *
 * @param chatId - Chat ID whose generations must settle.
 * @param timeoutMs - Maximum milliseconds to wait before returning.
 * @returns A promise that resolves once all tracked generations settle or the timeout elapses.
 */
export async function waitForChatGenerationsToSettle(
  chatId: string,
  timeoutMs = 5_000,
): Promise<void> {
  const pending: Promise<void>[] = [];
  const tracked = settlingGenerationsByChat.get(chatId);
  if (tracked) {
    pending.push(...tracked);
  }
  for (const session of activeGenerations.values()) {
    if (session.chatId === chatId && session.done) {
      pending.push(session.done.catch(() => {}));
    }
  }
  if (pending.length === 0) return;

  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeoutPromise = new Promise<void>((resolve) => {
    timer = setTimeout(resolve, timeoutMs);
  });
  try {
    await Promise.race([Promise.allSettled(pending).then(() => {}), timeoutPromise]);
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
}

/**
 * Returns whether any generation is currently active without allocating a `Set`.
 *
 * @returns `true` when at least one generation session is in flight.
 */
export function hasActiveGenerations(): boolean {
  return activeGenerations.size > 0;
}

/**
 * Returns the set of chat IDs that currently have active generations in progress.
 *
 * @returns Chat IDs with an in-flight generation.
 */
export function getActiveGenerationChatIds(): Set<string> {
  const chatIds = new Set<string>();
  for (const session of activeGenerations.values()) {
    chatIds.add(session.chatId);
  }
  return chatIds;
}
