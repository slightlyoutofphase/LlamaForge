/**
 * @packageDocumentation
 * Disk-backed KV prompt cache persistence for llama-server slot 0.
 *
 * Uses `--slot-save-path {appDataDir}/slot-cache` alongside
 * `POST /slots/0?action=save` and `POST /slots/0?action=restore` so switching
 * back to an earlier chat or reloading the same model reuses pre-evaluated KV
 * state instead of re-prefilling thousands of tokens from scratch.
 */

import fs from "node:fs/promises";
import path from "node:path";
import { resolveEnabledLoraAdapters } from "../shared/llamaArgs";
import type { ModelLoadConfig } from "../shared/types";
import { logDebug, logInfo, logWarn } from "./logger";
import { getAppDataDir } from "./persistence/db";

/** Minimum total tokens in context before persisting slot 0 to disk is worthwhile. */
export const MIN_SLOT_CACHE_TOKENS = 256;

/** Maximum number of saved slot `.bin` files retained on disk (LRU evicted). */
export const MAX_SLOT_CACHE_FILES = 16;

/** Maximum aggregate disk footprint (bytes) for saved slot `.bin` files (4 GiB). */
export const MAX_SLOT_CACHE_BYTES = 4 * 1024 * 1024 * 1024;

/** Timeout for llama-server `/slots/0?action=save|restore` calls in milliseconds. */
const SLOT_IO_TIMEOUT_MS = 30_000;

/** Trailing debounce delay before persisting slot 0 after a turn finishes. */
const DEFAULT_SLOT_SAVE_DEBOUNCE_MS = 1_500;

/** Parameters for saving llama-server slot 0 KV cache for one chat. */
export interface SaveSlotCacheParams {
  /** Chat session identifier. */
  chatId: string;
  /** Active llama-server HTTP port. */
  port: number;
  /** Active model load configuration. */
  serverConfig: ModelLoadConfig | null;
  /** Total prompt + generated tokens occupying slot 0. */
  totalTokens: number;
}

interface PendingScheduledSlotSave {
  params: SaveSlotCacheParams;
  timer: ReturnType<typeof setTimeout>;
}

let activeSlotChatId: string | null = null;
let activeServerFingerprint: string | null = null;
let activeServerPort: number | null = null;
let slotIoQueue: Promise<void> = Promise.resolve();
let slotIoInFlightCount = 0;
let pendingScheduledSave: PendingScheduledSlotSave | null = null;

/**
 * Returns the directory where llama-server reads and writes slot KV cache files.
 *
 * @returns Absolute path to `{appDataDir}/slot-cache`.
 */
export function getSlotCacheDir(): string {
  return path.join(getAppDataDir(), "slot-cache");
}

/**
 * Sanitizes a chat identifier into a safe filename token without path separators.
 *
 * @param chatId - Raw chat session UUID or identifier.
 * @returns Alphanumeric/dash/underscore token safe for strict basenames.
 */
function sanitizeChatToken(chatId: string): string {
  const token = chatId.replace(/[^a-zA-Z0-9_-]/g, "");
  return token.length > 0 ? token.slice(0, 64) : "chat";
}

/**
 * Computes a deterministic compatibility fingerprint for a loaded model configuration.
 *
 * Any change to the model path, context window, KV cache quantization, SWA/Flash
 * Attention settings, projector presence, or active LoRA scales yields a distinct
 * fingerprint so incompatible KV buffers are never restored into slot 0.
 *
 * @param config - Active llama-server model load configuration.
 * @returns 16-character lowercase hex digest identifying compatible KV state.
 */
export function computeSlotCacheFingerprint(config: ModelLoadConfig): string {
  const enabledLoras = resolveEnabledLoraAdapters(config).map((adapter) => ({
    path: path.resolve(adapter.path).toLowerCase(),
    scale: Math.round(adapter.scale * 1000) / 1000,
  }));
  const payload = JSON.stringify({
    modelPath: path.resolve(config.modelPath).toLowerCase(),
    contextSize: config.contextSize,
    kvCacheTypeK: config.kvCacheTypeK,
    kvCacheTypeV: config.kvCacheTypeV,
    swaFull: Boolean(config.swaFull),
    flashAttn: config.flashAttn ?? "auto",
    kvUnified: config.kvUnified !== false,
    mmProjPath:
      config.loadMmproj !== false && config.mmProjPath
        ? path.resolve(config.mmProjPath).toLowerCase()
        : "",
    loraAdapters: enabledLoras,
  });
  const hasher = new Bun.CryptoHasher("sha256");
  hasher.update(payload);
  return hasher.digest("hex").slice(0, 16);
}

/**
 * Builds the strict basename passed to llama-server's `/slots/0?action=save|restore`.
 *
 * @param chatId - Owning chat session identifier.
 * @param fingerprint - Compatibility fingerprint from {@link computeSlotCacheFingerprint}.
 * @returns Safe `.bin` filename with no directory separators.
 */
export function buildSlotCacheFilename(chatId: string, fingerprint: string): string {
  const safeChat = sanitizeChatToken(chatId);
  const safeFp = fingerprint.replace(/[^a-f0-9]/gi, "").slice(0, 32) || "default";
  return `slot-${safeChat}-${safeFp}.bin`;
}

/**
 * Cancels any pending debounced slot save timer, optionally scoped to one chat.
 *
 * @param chatId - When provided, cancels only if the scheduled save targets this chat.
 * @returns No return value.
 */
export function cancelPendingSlotCacheSave(chatId?: string): void {
  if (!pendingScheduledSave) return;
  if (chatId !== undefined && pendingScheduledSave.params.chatId !== chatId) return;
  clearTimeout(pendingScheduledSave.timer);
  pendingScheduledSave = null;
}

/**
 * Immediately executes any pending debounced slot save and awaits completion
 * (for example right before switching chats or unloading llama-server).
 *
 * @returns Promise resolving once the pending save has completed or if none was scheduled.
 */
export async function flushPendingSlotCacheSave(): Promise<void> {
  const pending = pendingScheduledSave;
  if (!pending) return;
  clearTimeout(pending.timer);
  pendingScheduledSave = null;
  await saveSlotCacheForChat(pending.params);
}

/**
 * Schedules a trailing debounced background slot save after a chat turn finishes.
 * Consecutive turns in the same chat cancel the pending dump instead of stalling
 * llama-server between rapid follow-ups; switching chats or unloading flushes it.
 *
 * @param params - Finished chat, active server port, load config, and total token count.
 * @param debounceMs - Trailing delay in milliseconds before issuing `POST /slots/0?action=save`.
 * @returns No return value.
 */
export function scheduleSlotCacheSaveForChat(
  params: SaveSlotCacheParams,
  debounceMs: number = DEFAULT_SLOT_SAVE_DEBOUNCE_MS,
): void {
  if (
    params.serverConfig?.slotCacheEnabled !== true ||
    !Number.isFinite(params.totalTokens) ||
    params.totalTokens < MIN_SLOT_CACHE_TOKENS
  ) {
    return;
  }

  cancelPendingSlotCacheSave();
  if (debounceMs <= 0) {
    void saveSlotCacheForChat(params);
    return;
  }

  const timer = setTimeout(() => {
    if (pendingScheduledSave?.timer !== timer) return;
    pendingScheduledSave = null;
    void saveSlotCacheForChat(params);
  }, debounceMs);
  timer.unref?.();
  pendingScheduledSave = { params, timer };
}

/**
 * Clears in-memory tracking of which chat currently occupies slot 0 in RAM.
 * Must be called whenever llama-server reloads, unloads, or updates LoRA scales.
 *
 * @returns No return value.
 */
export function resetActiveSlotState(): void {
  cancelPendingSlotCacheSave();
  activeSlotChatId = null;
  activeServerFingerprint = null;
  activeServerPort = null;
}

/**
 * Serializes slot 0 disk save/restore operations so an asynchronous save from a
 * finished turn never races with a restore for the next chat turn.
 *
 * @param task - Async operation interacting with slot 0 disk state.
 * @returns Promise resolving to the task's result.
 */
function enqueueSlotIo<T>(task: () => Promise<T>): Promise<T> {
  slotIoInFlightCount += 1;
  const run = async (): Promise<T> => {
    try {
      return await task();
    } finally {
      slotIoInFlightCount = Math.max(0, slotIoInFlightCount - 1);
    }
  };
  const result = slotIoQueue.then(run, run);
  slotIoQueue = result.then(
    () => undefined,
    () => undefined,
  );
  return result;
}

/**
 * Waits for any currently running slot I/O operation to finish, exiting early
 * if `abortSignal` fires.
 *
 * @param abortSignal - Optional abort signal for the caller's request.
 * @returns Promise resolving once the queue drains or the caller aborts.
 */
async function awaitActiveSlotIo(abortSignal?: AbortSignal): Promise<void> {
  if (slotIoInFlightCount <= 0) return;
  if (!abortSignal) {
    await slotIoQueue;
    return;
  }
  if (abortSignal.aborted) return;
  await new Promise<void>((resolve) => {
    const onAbort = () => resolve();
    abortSignal.addEventListener("abort", onAbort, { once: true });
    void slotIoQueue.finally(() => {
      abortSignal.removeEventListener("abort", onAbort);
      resolve();
    });
  });
}

/**
 * Restores a previously saved disk KV cache into llama-server slot 0 when switching
 * chats or after reloading the same model.
 *
 * Skips disk I/O when slot 0 already holds the requested chat on the same loaded
 * server configuration, or when no matching cache file exists. Corrupt or
 * incompatible cache files are removed gracefully without failing inference.
 *
 * @param params - Active chat, server port, load config, and optional abort signal.
 * @returns `true` if slot 0 was restored from disk, `false` if skipped or unavailable.
 */
export async function ensureSlotRestoredForChat(params: {
  chatId: string;
  port: number;
  serverConfig: ModelLoadConfig | null;
  abortSignal?: AbortSignal | undefined;
}): Promise<boolean> {
  const { chatId, port, serverConfig, abortSignal } = params;
  if (serverConfig?.slotCacheEnabled !== true) {
    return false;
  }
  if (abortSignal?.aborted) {
    return false;
  }

  // If a debounced save is pending for this exact chat, cancel it — slot 0 is about
  // to advance in RAM. If it belongs to a different chat, flush it before overwriting slot 0.
  if (pendingScheduledSave) {
    if (pendingScheduledSave.params.chatId === chatId) {
      cancelPendingSlotCacheSave(chatId);
    } else {
      await flushPendingSlotCacheSave();
      if (abortSignal?.aborted) {
        return false;
      }
    }
  }

  const fingerprint = computeSlotCacheFingerprint(serverConfig);
  if (
    activeSlotChatId === chatId &&
    activeServerFingerprint === fingerprint &&
    activeServerPort === port
  ) {
    if (slotIoInFlightCount > 0) {
      await awaitActiveSlotIo(abortSignal);
    }
    return false;
  }

  return enqueueSlotIo(async () => {
    if (abortSignal?.aborted) {
      return false;
    }
    if (
      activeSlotChatId === chatId &&
      activeServerFingerprint === fingerprint &&
      activeServerPort === port
    ) {
      return false;
    }

    const cacheDir = getSlotCacheDir();
    const filename = buildSlotCacheFilename(chatId, fingerprint);
    const fullPath = path.join(cacheDir, filename);

    let exists = false;
    try {
      exists = await Bun.file(fullPath).exists();
    } catch {
      exists = false;
    }

    if (!exists) {
      activeSlotChatId = chatId;
      activeServerFingerprint = fingerprint;
      activeServerPort = port;
      return false;
    }

    const timeoutSignal = AbortSignal.timeout(SLOT_IO_TIMEOUT_MS);
    const signal = abortSignal ? AbortSignal.any([abortSignal, timeoutSignal]) : timeoutSignal;

    try {
      const res = await fetch(`http://127.0.0.1:${port}/slots/0?action=restore`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename }),
        signal,
      });
      if (!res.ok) {
        const detail = await res.text().catch(() => "");
        logWarn("[slotCache] Slot restore rejected by llama-server; removing stale cache file", {
          chatId,
          filename,
          status: res.status,
          detail: detail.slice(0, 200),
        });
        await Bun.file(fullPath)
          .delete()
          .catch(() => {});
        activeSlotChatId = chatId;
        activeServerFingerprint = fingerprint;
        activeServerPort = port;
        return false;
      }

      const body = (await res.json().catch(() => ({}))) as {
        n_restored?: number;
        n_read?: number;
        timings?: { restore_ms?: number };
      };
      activeSlotChatId = chatId;
      activeServerFingerprint = fingerprint;
      activeServerPort = port;
      const now = new Date();
      await fs.utimes(fullPath, now, now).catch(() => {});
      logInfo("[slotCache] Restored slot 0 KV cache from disk", {
        chatId,
        filename,
        nRestored: body.n_restored ?? 0,
        nRead: body.n_read ?? 0,
        restoreMs: body.timings?.restore_ms ?? null,
      });
      return true;
    } catch (err: unknown) {
      if (!abortSignal?.aborted) {
        logWarn("[slotCache] Slot restore failed; continuing with cold prompt evaluation", {
          chatId,
          filename,
          error: err instanceof Error ? err.message : String(err),
        });
      }
      activeSlotChatId = chatId;
      activeServerFingerprint = fingerprint;
      activeServerPort = port;
      return false;
    }
  });
}

/**
 * Enforces bounded file count and disk footprint across `{appDataDir}/slot-cache`
 * by evicting the least-recently-used `.bin` files first.
 *
 * @param protectedFilename - Optional filename just saved that must not be evicted.
 * @param maxFiles - Maximum retained `.bin` file count.
 * @param maxBytes - Maximum total bytes across all `.bin` files.
 * @returns Number of evicted cache files.
 */
export async function evictOldSlotCacheFiles(
  protectedFilename?: string,
  maxFiles: number = MAX_SLOT_CACHE_FILES,
  maxBytes: number = MAX_SLOT_CACHE_BYTES,
): Promise<number> {
  const cacheDir = getSlotCacheDir();
  const entries = await fs.readdir(cacheDir).catch(() => null);
  if (!entries) return 0;

  const slotNames = entries.filter((name) => name.startsWith("slot-") && name.endsWith(".bin"));
  const statResults = await Promise.all(
    slotNames.map(async (name) => {
      const fullPath = path.join(cacheDir, name);
      try {
        const stat = await Bun.file(fullPath).stat();
        if (!stat.isFile()) return null;
        return { name, fullPath, size: stat.size, mtimeMs: stat.mtimeMs };
      } catch {
        // Ignore files deleted concurrently.
        return null;
      }
    }),
  );
  const files = statResults.filter(
    (entry): entry is { name: string; fullPath: string; size: number; mtimeMs: number } =>
      entry !== null,
  );

  // Sort oldest-first so eviction removes least-recently-used entries.
  files.sort((a, b) => a.mtimeMs - b.mtimeMs);

  let totalBytes = files.reduce((sum, entry) => sum + entry.size, 0);
  let remainingCount = files.length;
  let evicted = 0;

  for (const file of files) {
    if (remainingCount <= maxFiles && totalBytes <= maxBytes) break;
    if (protectedFilename && file.name === protectedFilename) continue;
    await Bun.file(file.fullPath)
      .delete()
      .catch(() => {});
    totalBytes -= file.size;
    remainingCount -= 1;
    evicted += 1;
  }

  if (evicted > 0) {
    logDebug("[slotCache] Evicted old slot cache files", { evicted, remainingCount, totalBytes });
  }
  return evicted;
}

/**
 * Saves llama-server slot 0 KV cache to disk after a chat turn finishes when
 * the prompt+response occupancy meets {@link MIN_SLOT_CACHE_TOKENS}.
 *
 * Runs through the serialized slot I/O queue so it never races with a subsequent
 * restore, and silently skips when slot 0 has already moved on to another chat.
 *
 * @param params - Finished chat, active server port, load config, and total token count.
 * @returns Promise resolving to `true` when saved, `false` when skipped or failed.
 */
export function saveSlotCacheForChat(params: SaveSlotCacheParams): Promise<boolean> {
  const { chatId, port, serverConfig, totalTokens } = params;
  if (
    serverConfig?.slotCacheEnabled !== true ||
    !Number.isFinite(totalTokens) ||
    totalTokens < MIN_SLOT_CACHE_TOKENS
  ) {
    return Promise.resolve(false);
  }

  const fingerprint = computeSlotCacheFingerprint(serverConfig);
  const filename = buildSlotCacheFilename(chatId, fingerprint);

  return enqueueSlotIo(async () => {
    if (
      activeSlotChatId !== null &&
      (activeSlotChatId !== chatId ||
        activeServerFingerprint !== fingerprint ||
        activeServerPort !== port)
    ) {
      return false;
    }

    const cacheDir = getSlotCacheDir();
    try {
      await fs.mkdir(cacheDir, { recursive: true });
      const res = await fetch(`http://127.0.0.1:${port}/slots/0?action=save`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename }),
        signal: AbortSignal.timeout(SLOT_IO_TIMEOUT_MS),
      });
      if (!res.ok) {
        logDebug("[slotCache] Slot save skipped by llama-server", {
          chatId,
          filename,
          status: res.status,
        });
        return false;
      }
      const body = (await res.json().catch(() => ({}))) as {
        n_saved?: number;
        n_written?: number;
        timings?: { save_ms?: number };
      };
      activeSlotChatId = chatId;
      activeServerFingerprint = fingerprint;
      activeServerPort = port;
      logDebug("[slotCache] Saved slot 0 KV cache to disk", {
        chatId,
        filename,
        nSaved: body.n_saved ?? 0,
        nWritten: body.n_written ?? 0,
        saveMs: body.timings?.save_ms ?? null,
      });
      await evictOldSlotCacheFiles(filename);
      return true;
    } catch (err: unknown) {
      logDebug("[slotCache] Slot save failed", {
        chatId,
        filename,
        error: err instanceof Error ? err.message : String(err),
      });
      return false;
    }
  });
}

/**
 * Deletes all disk-cached KV slot files belonging to a chat (for example when
 * the chat is deleted) and clears active-slot tracking if it held that chat.
 *
 * @param chatId - Chat session identifier whose cached slot files should be removed.
 * @returns Promise resolving once cleanup finishes.
 */
export async function deleteSlotCacheForChat(chatId: string): Promise<void> {
  cancelPendingSlotCacheSave(chatId);
  if (activeSlotChatId === chatId) {
    activeSlotChatId = null;
  }
  const cacheDir = getSlotCacheDir();
  const prefix = `slot-${sanitizeChatToken(chatId)}-`;
  const entries = await fs.readdir(cacheDir).catch(() => null);
  if (!entries) return;

  await Promise.all(
    entries
      .filter((name) => name.startsWith(prefix) && name.endsWith(".bin"))
      .map((name) =>
        Bun.file(path.join(cacheDir, name))
          .delete()
          .catch(() => {}),
      ),
  );
}
