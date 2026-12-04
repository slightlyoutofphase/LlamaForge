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

/** Maximum concurrent filesystem tasks during orphan cleanup to avoid EMFILE bursts. */
const CLEANUP_CONCURRENCY_LIMIT = 16;

/**
 * Runs an async worker over `items` with bounded parallelism.
 *
 * @param items - Input items to process.
 * @param limit - Maximum number of in-flight workers.
 * @param worker - Async operation executed for each item.
 * @returns A promise that resolves once every item has finished.
 */
async function mapWithConcurrency<T>(
  items: readonly T[],
  limit: number,
  worker: (item: T) => Promise<void>,
): Promise<void> {
  if (items.length === 0) return;
  let nextIndex = 0;
  const workerCount = Math.min(Math.max(1, limit), items.length);
  await Promise.all(
    Array.from({ length: workerCount }, async () => {
      while (nextIndex < items.length) {
        const index = nextIndex;
        nextIndex += 1;
        const item = items[index];
        if (item !== undefined) {
          await worker(item);
        }
      }
    }),
  );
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
    await mapWithConcurrency(chatDirs, CLEANUP_CONCURRENCY_LIMIT, async (chatDir) => {
      if (!chatDir.isDirectory()) return;
      if (activeChatIds.has(chatDir.name) || protectedChatOperations.has(chatDir.name)) return;
      const chatDirPath = path.join(rootDir, chatDir.name);

      const messageDirs = await fs.readdir(chatDirPath, { withFileTypes: true }).catch(() => null);
      if (!messageDirs) return;

      await mapWithConcurrency(messageDirs, CLEANUP_CONCURRENCY_LIMIT, async (msgDir) => {
        if (!msgDir.isDirectory()) return;
        const msgDirPath = path.join(chatDirPath, msgDir.name);

        const files = await fs.readdir(msgDirPath, { withFileTypes: true }).catch(() => null);
        if (!files) return;

        await mapWithConcurrency(files, CLEANUP_CONCURRENCY_LIMIT, async (file) => {
          if (!file.isFile()) return;
          if (protectedChatOperations.has(chatDir.name)) return;

          const relPath = ["attachments", chatDir.name, msgDir.name, file.name].join("/");
          if (
            !referencedSet.has(relPath) &&
            !isProtectedVideoAudioSidecar(relPath, referencedSet, stemIndex)
          ) {
            const fullPath = path.join(msgDirPath, file.name);
            if (minAgeMs > 0) {
              const stat = await fs.stat(fullPath).catch(() => null);
              if (stat && stat.mtimeMs > cutoffMs) {
                return;
              }
            }
            logInfo(`Cleaning up orphaned attachment: ${relPath}`);
            await Bun.file(fullPath)
              .delete()
              .catch((e) => logError(`Failed to unlink orphaned file ${relPath}:`, e));
          }
        });

        // Clean up empty message directory only when readdir succeeded and confirmed empty
        const remainingInMsg = await fs.readdir(msgDirPath).catch(() => null);
        if (remainingInMsg !== null && remainingInMsg.length === 0) {
          await fs.rmdir(msgDirPath).catch((e) => logError(`Failed to rmdir ${msgDirPath}:`, e));
        }
      });

      // If chat directory is confirmed empty, remove it
      const remainingInChat = await fs.readdir(chatDirPath).catch(() => null);
      if (remainingInChat !== null && remainingInChat.length === 0) {
        await fs.rmdir(chatDirPath).catch((e) => logError(`Failed to rmdir ${chatDirPath}:`, e));
      }
    });
  } catch (err: unknown) {
    if (err instanceof Error && "code" in err && err.code === "ENOENT") {
      // Expected if attachments dir doesn't exist yet
      return;
    }
    logError("Cleanup orphaned attachments failed:", err);
  }
}
