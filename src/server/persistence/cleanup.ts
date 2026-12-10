/**
 * @packageDocumentation
 * Cleanup utility for purging orphaned attachment files from disk.
 */

import fs from "node:fs/promises";
import path from "node:path";
import { logError, logInfo } from "../logger";
import { getActiveGenerationChatIds } from "../streamProxy";
import { videoAudioSidecarOwnerStem } from "../videoAudio";
import { getAppDataDir, getDb } from "./db";

/**
 * Whether a disk file is a video soundtrack cache that still belongs to a
 * referenced video attachment, even if the sidecar has no `attachments` row.
 *
 * @param relPath - Path relative to the app data root, using `/` separators.
 * @param referencedSet - `file_path` values currently stored in `attachments`.
 * @returns `true` when the file must not be deleted as an orphan.
 */
/**
 * Indexes referenced file stems by their directory prefix.
 *
 * @param referencedSet - `file_path` values currently stored in `attachments`.
 * @returns Directory prefix to the set of file stems in that directory.
 */
export function buildReferencedStemIndex(
  referencedSet: ReadonlySet<string>,
): Map<string, Set<string>> {
  const index = new Map<string, Set<string>>();
  for (const referenced of referencedSet) {
    const parts = referenced.split("/");
    const fileName = parts.at(-1);
    if (!fileName || parts.length < 2) continue;
    const dirPrefix = `${parts.slice(0, -1).join("/")}/`;
    const dot = fileName.lastIndexOf(".");
    const stem = dot > 0 ? fileName.slice(0, dot) : fileName;
    const stems = index.get(dirPrefix) ?? new Set<string>();
    stems.add(stem);
    index.set(dirPrefix, stems);
  }
  return index;
}

/**
 * Whether a disk file is a video soundtrack cache that still belongs to a referenced video.
 *
 * @param relPath - Path relative to the app data root, using `/` separators.
 * @param referencedSet - `file_path` values currently stored in `attachments`.
 * @param stemIndex - Directory-to-stem index built once per cleanup pass.
 * @returns `true` when the file must not be deleted as an orphan.
 */
export function isProtectedVideoAudioSidecar(
  relPath: string,
  referencedSet: ReadonlySet<string>,
  stemIndex?: ReadonlyMap<string, ReadonlySet<string>>,
): boolean {
  const parts = relPath.split("/");
  const fileName = parts.at(-1);
  if (!fileName) return false;
  const stem = videoAudioSidecarOwnerStem(fileName);
  if (!stem) return false;
  const dirPrefix = `${parts.slice(0, -1).join("/")}/`;
  const index = stemIndex ?? buildReferencedStemIndex(referencedSet);
  return index.get(dirPrefix)?.has(stem) ?? false;
}

/** Ref-counted chat IDs currently undergoing attachment writes (e.g., chat import). */
const protectedChatOperations = new Map<string, number>();

/** Default grace period in non-test environments so recently written files are not raced. */
const DEFAULT_CLEANUP_MIN_AGE_MS = 60_000;

/**
 * Registers a chat ID as actively writing attachments so concurrent orphan cleanup
 * skips its folder until the returned release callback runs.
 *
 * @param chatId - Chat identifier to protect during import or upload.
 * @returns Release callback that decrements the protection counter.
 */
export function protectChatFromCleanup(chatId: string): () => void {
  protectedChatOperations.set(chatId, (protectedChatOperations.get(chatId) ?? 0) + 1);
  let released = false;
  return () => {
    if (released) return;
    released = true;
    const remaining = (protectedChatOperations.get(chatId) ?? 1) - 1;
    if (remaining <= 0) {
      protectedChatOperations.delete(chatId);
    } else {
      protectedChatOperations.set(chatId, remaining);
    }
  };
}

/**
 * Options for {@link cleanupOrphanedAttachments}.
 */
export interface CleanupOrphanedAttachmentsOptions {
  /** Minimum file age in milliseconds before an unreferenced file may be deleted. */
  minAgeMs?: number;
}

/** Maximum concurrent filesystem operations across all levels of orphan cleanup. */
const CLEANUP_CONCURRENCY_LIMIT = 16;

/**
 * Creates a counting semaphore bounding total concurrent async filesystem operations
 * across all nested directory levels so cleanup never triggers EMFILE bursts.
 *
 * @param limit - Maximum number of simultaneously executing operations.
 * @returns Helper running `fn` under a single shared permit pool.
 */
function createConcurrencyLimiter(limit: number): <T>(fn: () => Promise<T>) => Promise<T> {
  const maxPermits = Math.max(1, limit);
  let inFlight = 0;
  const waiters: Array<() => void> = [];

  const acquire = (): Promise<void> => {
    if (inFlight < maxPermits) {
      inFlight += 1;
      return Promise.resolve();
    }
    return new Promise<void>((resolve) => {
      waiters.push(() => {
        inFlight += 1;
        resolve();
      });
    });
  };

  const release = (): void => {
    inFlight -= 1;
    const next = waiters.shift();
    if (next) next();
  };

  return async <T>(fn: () => Promise<T>): Promise<T> => {
    await acquire();
    try {
      return await fn();
    } finally {
      release();
    }
  };
}

/**
 * Scans the attachments directory and deletes any files that are not referenced in the SQLite database.
 * Also removes empty chat-specific attachment directories.
 *
 * @param options - Optional cleanup parameters such as a minimum file-age grace period.
 * @returns A promise that resolves when the scan and cleanup are complete.
 * @example
 * ```typescript
 * await cleanupOrphanedAttachments();
 * ```
 */
export async function cleanupOrphanedAttachments(options: CleanupOrphanedAttachmentsOptions = {}) {
  const rootDir = path.join(getAppDataDir(), "attachments");
  const db = getDb();
  const minAgeMs =
    options.minAgeMs ?? (Bun.env.NODE_ENV === "test" ? 0 : DEFAULT_CLEANUP_MIN_AGE_MS);
  const cutoffMs = Date.now() - Math.max(0, minAgeMs);

  try {
    const chatDirs = await fs.readdir(rootDir, { withFileTypes: true });

    // Get all files referenced in the DB
    const referencedFiles = db
      .query<{ file_path: string }, []>("SELECT file_path FROM attachments")
      .all()
      .map((r) => r.file_path);

    const referencedSet = new Set(referencedFiles);
    const stemIndex = buildReferencedStemIndex(referencedSet);

    // M7 fix: skip cleanup for chats with active generations or in-flight imports
    const activeChatIds = getActiveGenerationChatIds();
    const limitIo = createConcurrencyLimiter(CLEANUP_CONCURRENCY_LIMIT);

    await Promise.all(
      chatDirs.map(async (chatDir) => {
        if (!chatDir.isDirectory()) return;
        if (activeChatIds.has(chatDir.name) || protectedChatOperations.has(chatDir.name)) return;
        const chatDirPath = path.join(rootDir, chatDir.name);

        const messageDirs = await limitIo(() =>
          fs.readdir(chatDirPath, { withFileTypes: true }).catch(() => null),
        );
        if (!messageDirs) return;

        let removedAnyMsgDir = false;
        await Promise.all(
          messageDirs.map(async (msgDir) => {
            if (!msgDir.isDirectory()) return;
            const msgDirPath = path.join(chatDirPath, msgDir.name);

            const files = await limitIo(() =>
              fs.readdir(msgDirPath, { withFileTypes: true }).catch(() => null),
            );
            if (!files) return;

            let deletedAnyFile = false;
            await Promise.all(
              files.map(async (file) => {
                if (!file.isFile()) return;
                if (protectedChatOperations.has(chatDir.name)) return;

                const relPath = ["attachments", chatDir.name, msgDir.name, file.name].join("/");
                if (
                  !referencedSet.has(relPath) &&
                  !isProtectedVideoAudioSidecar(relPath, referencedSet, stemIndex)
                ) {
                  const fullPath = path.join(msgDirPath, file.name);
                  await limitIo(async () => {
                    if (minAgeMs > 0) {
                      const stat = await Bun.file(fullPath)
                        .stat()
                        .catch(() => null);
                      if (stat && stat.mtimeMs > cutoffMs) {
                        return;
                      }
                    }
                    logInfo(`Cleaning up orphaned attachment: ${relPath}`);
                    try {
                      await Bun.file(fullPath).delete();
                      deletedAnyFile = true;
                    } catch (e) {
                      logError(`Failed to unlink orphaned file ${relPath}:`, e);
                    }
                  });
                }
              }),
            );

            // Skip the second readdir pass when the directory was non-empty and nothing was deleted.
            if (files.length === 0 || deletedAnyFile) {
              const remainingInMsg = await limitIo(() => fs.readdir(msgDirPath).catch(() => null));
              if (remainingInMsg !== null && remainingInMsg.length === 0) {
                await limitIo(async () => {
                  try {
                    await fs.rmdir(msgDirPath);
                    removedAnyMsgDir = true;
                  } catch (e) {
                    logError(`Failed to rmdir ${msgDirPath}:`, e);
                  }
                });
              }
            }
          }),
        );

        // Skip the second readdir pass when the chat folder was non-empty and no message folder was removed.
        if (messageDirs.length === 0 || removedAnyMsgDir) {
          const remainingInChat = await limitIo(() => fs.readdir(chatDirPath).catch(() => null));
          if (remainingInChat !== null && remainingInChat.length === 0) {
            await limitIo(() =>
              fs.rmdir(chatDirPath).catch((e) => logError(`Failed to rmdir ${chatDirPath}:`, e)),
            );
          }
        }
      }),
    );
  } catch (err: unknown) {
    if (err instanceof Error && "code" in err && err.code === "ENOENT") {
      // Expected if attachments dir doesn't exist yet
      return;
    }
    logError("Cleanup orphaned attachments failed:", err);
  }
}
