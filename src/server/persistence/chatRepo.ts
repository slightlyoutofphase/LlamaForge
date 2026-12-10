/**
 * @packageDocumentation
 * Chat repository — CRUD operations for chat sessions and messages.
 */

import fs from "node:fs/promises";
import path from "node:path";
import {
  EXTRACTED_AUDIO_SUFFIX,
  isExtractedVideoAudioAttachment,
  videoAudioSidecarOwnerStem,
} from "../../shared/extractedAudio";
import { withToolCallingMetadata } from "../../shared/templateCapabilities";
import { sanitizeToolCallsJson } from "../../shared/toolCalls";
import type {
  Attachment,
  ChatMessage,
  ChatSession,
  GgufDisplayMetadata,
  MessageMetrics,
  MessageSwipe,
} from "../../shared/types";
import { invalidateChatContextUsage } from "../contextUsage";
import { logError, logWarn } from "../logger";
import { videoAudioSidecarCopyPlan } from "../videoAudio";
import { protectChatFromCleanup } from "./cleanup";
import { getAppDataDir, getDb, resolveAppDataPath } from "./db";

type ChatMessageRow = Omit<ChatMessage, "metrics" | "swipes" | "activeSwipeIndex"> & {
  metricsJson?: string | null;
  swipesJson?: string | null;
  activeSwipeIndex?: number | null;
};

/** SQL column list used for hydrating persisted message rows across queries. */
const MESSAGE_SELECT_COLUMNS =
  "id, chat_id as chatId, role, content, raw_content as rawContent, thinking_content as thinkingContent, position, created_at as createdAt, tool_call_id as toolCallId, tool_calls_json as toolCallsJson, metrics_json as metricsJson, swipes_json as swipesJson, active_swipe_index as activeSwipeIndex";

/** SQL column list used for prompt construction (omits unused swipe history). */
const PROMPT_MESSAGE_SELECT_COLUMNS =
  "id, chat_id as chatId, role, content, raw_content as rawContent, thinking_content as thinkingContent, position, created_at as createdAt, tool_call_id as toolCallId, tool_calls_json as toolCallsJson, metrics_json as metricsJson";

/** Allowed completion stop reasons persisted inside `MessageMetrics`. */
const VALID_STOP_REASONS = new Set<NonNullable<MessageMetrics["stopReason"]>>([
  "eos",
  "max_tokens",
  "stop_string",
  "error",
  "contextLengthReached",
  "tool_calls",
  "cancelled",
]);

/**
 * Normalizes persisted tool-call JSON before it is returned to callers or re-saved.
 *
 * @param toolCallsJson - Raw tool-call JSON payload from persistence.
 * @param context - Context string used for warning logs when invalid payloads are stripped.
 * @returns Sanitized tool-call JSON, or `undefined` when the payload is absent or invalid.
 */
function normalizeToolCallsJson(
  toolCallsJson: string | null | undefined,
  context: string,
): string | undefined {
  if (!toolCallsJson) return undefined;
  const sanitized = sanitizeToolCallsJson(toolCallsJson);
  if (!sanitized) {
    logWarn(`[chatRepo] Stripping invalid toolCallsJson in ${context}`);
  }
  return sanitized;
}

/**
 * Computes the next message position for a chat using `MAX(position) + 1`.
 *
 * @param chatId - Chat whose next message position should be calculated.
 * @returns Next available position for a message in the chat.
 */
export function getNextPosition(chatId: string): number {
  const db = getDb();
  const row = db
    .query<{ max_pos: number | null }, [string]>(
      "SELECT MAX(position) as max_pos FROM messages WHERE chat_id = ?",
    )
    .get(chatId);
  return (row?.max_pos ?? -1) + 1;
}

/**
 * Resolves a persisted attachment path back to an absolute path strictly inside
 * `{appDataDir}/attachments/`.
 *
 * Rejects absolute POSIX or Windows paths, drive-relative paths, parent
 * traversal, the bare attachments root itself, and paths pointing to sibling
 * files such as `llamaforge.db`.
 *
 * @param relativePath - Attachment path stored in the database (typically `attachments/<chatId>/<msgId>/<file>`).
 * @returns Absolute attachment path inside `attachments/`, or `null` when unsafe.
 */
export function resolveAttachmentPath(relativePath: string): string | null {
  if (!relativePath || typeof relativePath !== "string") return null;
  if (relativePath.includes("\0")) return null;
  if (
    path.isAbsolute(relativePath) ||
    path.posix.isAbsolute(relativePath) ||
    path.win32.isAbsolute(relativePath) ||
    /^[a-zA-Z]:/.test(relativePath)
  ) {
    return null;
  }

  const appRoot = path.resolve(getAppDataDir());
  const attachmentsRoot = path.resolve(appRoot, "attachments");
  const normalized = path.normalize(relativePath.replaceAll("\\", "/"));
  if (normalized.startsWith(`..${path.sep}`) || normalized === "..") return null;

  const absPath = path.resolve(appRoot, normalized);
  const relFromAttachments = path.relative(attachmentsRoot, absPath);
  if (
    !relFromAttachments ||
    relFromAttachments === "." ||
    relFromAttachments.startsWith("..") ||
    path.isAbsolute(relFromAttachments) ||
    path.win32.isAbsolute(relFromAttachments)
  ) {
    return null;
  }
  return absPath;
}

/**
 * Deletes an attachment file and any unpersisted sibling sidecars derived from it
 * (`.no-audio`, `.probe-failed`, `.extracted-audio.wav`, and `.frame-NNN.jpg`).
 *
 * @param filePath - Stored relative `attachments.file_path` value.
 * @returns A promise that resolves once best-effort cleanup finishes.
 */
async function deleteAttachmentAndSidecars(filePath: string): Promise<void> {
  const fullPath = resolveAttachmentPath(filePath);
  if (!fullPath) return;

  await Bun.file(fullPath)
    .delete()
    .catch(() => {});

  const dir = path.dirname(fullPath);
  const stem = path.parse(fullPath).name;
  if (!stem) return;

  const entries = await fs.readdir(dir).catch(() => null);
  if (!entries) return;

  const framePrefix = `${stem}.frame-`;
  const sidecars = entries.filter((entry) => {
    if (
      entry === `${stem}${EXTRACTED_AUDIO_SUFFIX}` ||
      entry === `${stem}.no-audio` ||
      entry === `${stem}.probe-failed`
    ) {
      return true;
    }
    if (entry.startsWith(framePrefix) && entry.endsWith(".jpg")) {
      const digits = entry.slice(framePrefix.length, -".jpg".length);
      return /^\d+$/.test(digits);
    }
    return false;
  });

  await Promise.all(
    sidecars.map((sidecar) =>
      Bun.file(path.join(dir, sidecar))
        .delete()
        .catch(() => {}),
    ),
  );
}

/**
 * Sanitizes an attachment filename for safe filesystem reuse during chat export and branching.
 *
 * @param fileName - Raw attachment filename.
 * @returns Basename-safe filename containing only portable characters.
 */
function sanitizeFileName(fileName: string): string {
  const base = path.basename(fileName || "");
  return base.replace(/[^a-zA-Z0-9._-]/g, "_");
}

/**
 * Returns the final path segment of a stored attachment path.
 *
 * @param filePath - Attachment path using `/` or `\` separators.
 * @returns Basename of the stored file.
 */
function attachmentBasename(filePath: string): string {
  const normalized = filePath.replaceAll("\\", "/");
  const slash = normalized.lastIndexOf("/");
  return slash === -1 ? normalized : normalized.slice(slash + 1);
}

/**
 * Pairs an extracted soundtrack with the video it belongs to after a copy.
 *
 * @param soundtrack - Soundtrack attachment being copied.
 * @param attachments - All attachments on the same message.
 * @param videoNewStemById - New UUID stems assigned to video attachments.
 * @returns New video stem, or `undefined` when the soundtrack cannot be paired.
 */
function findPairedVideoNewStem(
  soundtrack: { filePath: string; fileName: string },
  attachments: readonly { id: string; mimeType: string; filePath: string; fileName: string }[],
  videoNewStemById: Map<string, string>,
): string | undefined {
  const ownerFromPath = videoAudioSidecarOwnerStem(attachmentBasename(soundtrack.filePath));
  const ownerFromName = videoAudioSidecarOwnerStem(soundtrack.fileName);
  const videos = attachments.filter((attachment) => attachment.mimeType.startsWith("video/"));
  for (const video of videos) {
    const storedStem = path.parse(attachmentBasename(video.filePath)).name;
    const originalStem = path.parse(video.fileName).name;
    if (
      (ownerFromPath && ownerFromPath === storedStem) ||
      (ownerFromName && (ownerFromName === originalStem || ownerFromName === storedStem))
    ) {
      return videoNewStemById.get(video.id);
    }
  }
  const onlyVideo = videos[0];
  if (videos.length === 1 && onlyVideo) return videoNewStemById.get(onlyVideo.id);
  return undefined;
}

/**
 * Chooses on-disk basenames for copied or imported attachments.
 * Videos get a fresh UUID stem; extracted soundtracks keep `{videoStem}.extracted-audio.wav`.
 *
 * @param attachments - Attachments on a single message.
 * @returns Map of attachment id to destination basename.
 */
function allocateCopiedAttachmentNames(
  attachments: readonly { id: string; mimeType: string; filePath: string; fileName: string }[],
): Map<string, string> {
  const names = new Map<string, string>();
  const videoNewStemById = new Map<string, string>();
  for (const att of attachments) {
    if (!att.mimeType.startsWith("video/")) continue;
    const stem = Bun.randomUUIDv7();
    videoNewStemById.set(att.id, stem);
    const ext =
      path.extname(sanitizeFileName(att.fileName)) ||
      path.extname(attachmentBasename(att.filePath)) ||
      "";
    names.set(att.id, `${stem}${ext}`);
  }
  for (const att of attachments) {
    if (names.has(att.id)) continue;
    if (isExtractedVideoAudioAttachment(att)) {
      const pairedStem = findPairedVideoNewStem(att, attachments, videoNewStemById);
      if (pairedStem) {
        names.set(att.id, `${pairedStem}${EXTRACTED_AUDIO_SUFFIX}`);
        continue;
      }
    }
    const ext = path.extname(sanitizeFileName(att.fileName)) || "";
    names.set(att.id, `${Bun.randomUUIDv7()}${ext}`);
  }
  return names;
}

/**
 * Appends a branch copy operation unless the destination is already scheduled.
 *
 * @param operations - Accumulated copy plan.
 * @param seenNewPaths - Set of already scheduled destination paths for O(1) deduplication.
 * @param operation - Candidate copy.
 * @returns No return value.
 */
function pushUniqueCopy(
  operations: BranchAttachmentCopy[],
  seenNewPaths: Set<string>,
  operation: BranchAttachmentCopy,
): void {
  if (seenNewPaths.has(operation.newPath)) return;
  seenNewPaths.add(operation.newPath);
  operations.push(operation);
}

/**
 * Filesystem copy scheduled after a successful branch-chat transaction.
 */
interface BranchAttachmentCopy {
  /** Absolute source path of the original attachment or sidecar. */
  oldPath: string;
  /** Absolute destination path in the branch attachments directory. */
  newPath: string;
  /** When true, a missing source is skipped instead of failing the branch. */
  optional?: boolean | undefined;
}

/**
 * Encodes binary data as a base64 string using Bun's native ES2025 `Uint8Array.prototype.toBase64`.
 *
 * @param bytes - Raw bytes to encode.
 * @returns Base64 representation of `bytes`.
 */
function bytesToBase64(bytes: Uint8Array): string {
  if (bytes.byteLength === 0) return "";
  return bytes.toBase64();
}

/**
 * Decodes a base64 string into bytes using Bun's native ES2025 `Uint8Array.fromBase64`.
 *
 * @param value - Base64 payload.
 * @returns Decoded bytes.
 */
function base64ToBytes(value: string): Uint8Array {
  if (!value) return new Uint8Array(0);
  return Uint8Array.fromBase64(value);
}

/**
 * Checks whether a value is one of the valid persisted chat message roles.
 *
 * @param value - Unknown role candidate.
 * @returns `true` when the value matches a supported chat message role.
 */
function isValidMessageRole(value: unknown): value is "system" | "user" | "assistant" | "tool" {
  return value === "system" || value === "user" || value === "assistant" || value === "tool";
}

/**
 * Normalizes a non-negative finite number field from parsed metrics JSON.
 *
 * @param value - Candidate field value.
 * @returns Finite non-negative number, or `undefined`.
 */
function optionalNonNegativeNumber(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : undefined;
}

/**
 * Validates an already-parsed message metrics object without JSON round-tripping.
 *
 * @param raw - Parsed metrics object candidate.
 * @returns Validated {@link MessageMetrics}, or `undefined` when invalid.
 */
function validateMessageMetrics(raw: unknown): MessageMetrics | undefined {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return undefined;
  const parsed = raw as Partial<MessageMetrics>;
  if (
    typeof parsed.predictedTokens === "number" &&
    typeof parsed.tokensPerSecond === "number" &&
    typeof parsed.promptTokens === "number" &&
    typeof parsed.promptTokensPerSecond === "number" &&
    typeof parsed.cachedPromptTokens === "number" &&
    typeof parsed.evaluatedPromptTokens === "number"
  ) {
    const stopReason =
      typeof parsed.stopReason === "string" &&
      VALID_STOP_REASONS.has(parsed.stopReason as NonNullable<MessageMetrics["stopReason"]>)
        ? (parsed.stopReason as NonNullable<MessageMetrics["stopReason"]>)
        : undefined;
    const generationMs = optionalNonNegativeNumber(parsed.generationMs);
    const promptMs = optionalNonNegativeNumber(parsed.promptMs);
    const thinkingDurationMs = optionalNonNegativeNumber(parsed.thinkingDurationMs);
    const draftTokens = optionalNonNegativeNumber(parsed.draftTokens);
    const draftTokensAccepted = optionalNonNegativeNumber(parsed.draftTokensAccepted);
    const thinkingSource =
      parsed.thinkingSource === "native" || parsed.thinkingSource === "tags"
        ? parsed.thinkingSource
        : undefined;
    return {
      predictedTokens: parsed.predictedTokens,
      tokensPerSecond: parsed.tokensPerSecond,
      promptTokens: parsed.promptTokens,
      promptTokensPerSecond: parsed.promptTokensPerSecond,
      cachedPromptTokens: parsed.cachedPromptTokens,
      evaluatedPromptTokens: parsed.evaluatedPromptTokens,
      ...(generationMs !== undefined ? { generationMs } : {}),
      ...(promptMs !== undefined ? { promptMs } : {}),
      ...(thinkingDurationMs !== undefined ? { thinkingDurationMs } : {}),
      ...(stopReason ? { stopReason } : {}),
      ...(thinkingSource ? { thinkingSource } : {}),
      ...(draftTokens !== undefined ? { draftTokens } : {}),
      ...(draftTokensAccepted !== undefined ? { draftTokensAccepted } : {}),
    };
  }
  return undefined;
}

/**
 * Parses optional message metrics stored alongside an assistant message.
 *
 * @param metricsJson - JSON payload stored in the `metrics_json` column.
 * @returns Parsed message metrics, or `undefined` when the payload is absent or invalid.
 */
function parseMessageMetrics(metricsJson: string | null | undefined): MessageMetrics | undefined {
  if (!metricsJson) return undefined;

  try {
    return validateMessageMetrics(JSON.parse(metricsJson));
  } catch (err) {
    logWarn("[chatRepo] Failed to parse message metrics", err);
  }

  return undefined;
}

/**
 * Validates an already-parsed array of assistant swipe alternatives without JSON round-tripping.
 *
 * @param parsed - Parsed candidate array.
 * @returns Validated array of {@link MessageSwipe} entries, or `undefined` when absent/empty.
 */
function validateMessageSwipes(parsed: unknown): MessageSwipe[] | undefined {
  if (!Array.isArray(parsed) || parsed.length === 0) return undefined;
  const swipes: MessageSwipe[] = [];
  for (const entry of parsed) {
    if (!entry || typeof entry !== "object" || Array.isArray(entry)) continue;
    const rec = entry as Record<string, unknown>;
    if (typeof rec["content"] !== "string") continue;
    const rawContent = typeof rec["rawContent"] === "string" ? rec["rawContent"] : rec["content"];
    const thinkingContent =
      typeof rec["thinkingContent"] === "string" && rec["thinkingContent"].length > 0
        ? rec["thinkingContent"]
        : undefined;
    const metrics =
      rec["metrics"] && typeof rec["metrics"] === "object"
        ? validateMessageMetrics(rec["metrics"])
        : undefined;
    const createdAt =
      typeof rec["createdAt"] === "number" && Number.isFinite(rec["createdAt"])
        ? rec["createdAt"]
        : 0;
    swipes.push({
      content: rec["content"],
      rawContent,
      ...(thinkingContent !== undefined ? { thinkingContent } : {}),
      ...(metrics ? { metrics } : {}),
      createdAt,
    });
  }
  return swipes.length > 0 ? swipes : undefined;
}

/**
 * Parses and validates persisted assistant swipe alternatives from `swipes_json`.
 *
 * @param swipesJson - JSON array stored in `messages.swipes_json`.
 * @returns Validated array of {@link MessageSwipe} entries, or `undefined` when absent/empty.
 */
export function parseMessageSwipes(
  swipesJson: string | null | undefined,
): MessageSwipe[] | undefined {
  if (!swipesJson) return undefined;
  try {
    return validateMessageSwipes(JSON.parse(swipesJson));
  } catch (err) {
    logWarn("[chatRepo] Failed to parse message swipes", err);
    return undefined;
  }
}

/**
 * Hydrates a raw message row from SQLite into the public chat message shape.
 *
 * @param row - Raw message row returned from SQLite.
 * @returns Hydrated chat message with parsed metrics, swipes, and sanitized tool-call JSON.
 */
function hydrateChatMessage(row: ChatMessageRow): ChatMessage {
  const metrics = parseMessageMetrics(row.metricsJson);
  const swipes = parseMessageSwipes(row.swipesJson);
  const rawActiveIndex =
    typeof row.activeSwipeIndex === "number" && Number.isInteger(row.activeSwipeIndex)
      ? row.activeSwipeIndex
      : 0;
  const activeSwipeIndex =
    swipes && swipes.length > 0
      ? Math.max(0, Math.min(rawActiveIndex, swipes.length - 1))
      : undefined;
  const {
    metricsJson: _metricsJson,
    toolCallsJson: _toolCallsJson,
    swipesJson: _swipesJson,
    activeSwipeIndex: _activeSwipeIndex,
    ...message
  } = row;
  const toolCallsJson = normalizeToolCallsJson(row.toolCallsJson, "message hydration");

  return {
    ...message,
    ...(toolCallsJson ? { toolCallsJson } : {}),
    ...(metrics ? { metrics } : {}),
    ...(swipes ? { swipes, activeSwipeIndex } : {}),
  };
}

/**
 * Validates the outer structure of an imported chat payload before persistence.
 *
 * @param parsed - Parsed JSON payload supplied for chat import.
 * @returns No return value.
 * @throws {Error} If the payload or any message/attachment entry is invalid.
 */
function assertImportPayload(parsed: unknown): asserts parsed is {
  name?: string;
  modelPath?: string;
  systemPresetId?: string;
  inferencePresetId?: string;
  messages: ChatMessage[];
} {
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    logError("[chatRepo] Invalid imported chat payload: not an object", { parsed });
    throw new Error("Imported chat must be a JSON object.");
  }
  const record = parsed as Record<string, unknown>;
  if (!Array.isArray(record["messages"])) {
    logError("[chatRepo] Invalid imported chat payload: missing messages array", { parsed });
    throw new Error("Imported chat must include a messages array.");
  }

  const messages = record["messages"] as unknown[];
  for (const [index, rawMsg] of messages.entries()) {
    if (!rawMsg || typeof rawMsg !== "object") {
      throw new Error(`Message at index ${index} is invalid.`);
    }
    const msg = rawMsg as Record<string, unknown>;
    if (!isValidMessageRole(msg["role"])) {
      throw new Error(`Message at index ${index} has invalid role.`);
    }
    if (
      msg["role"] === "tool" &&
      (typeof msg["toolCallId"] !== "string" || msg["toolCallId"].length === 0)
    ) {
      throw new Error(`Tool message at index ${index} requires a valid toolCallId.`);
    }
    if (typeof msg["content"] !== "string") {
      throw new Error(`Message at index ${index} requires a content string.`);
    }
    if (msg["attachments"] !== undefined) {
      if (!Array.isArray(msg["attachments"])) {
        throw new Error(`Attachments for message at index ${index} must be an array.`);
      }
      for (const [attIndex, rawAtt] of msg["attachments"].entries()) {
        if (!rawAtt || typeof rawAtt !== "object") {
          logError("[chatRepo] Invalid attachment object in imported chat", {
            messageIndex: index,
            attachmentIndex: attIndex,
            att: rawAtt,
          });
          throw new Error(`Attachment at index ${attIndex} for message ${index} is invalid.`);
        }
        const att = rawAtt as Record<string, unknown>;
        if (typeof att["fileName"] !== "string" || att["fileName"].length === 0) {
          logError("[chatRepo] Imported attachment missing fileName", {
            messageIndex: index,
            attachmentIndex: attIndex,
            att,
          });
          throw new Error(
            `Attachment at index ${attIndex} for message ${index} requires a valid fileName.`,
          );
        }
        if (typeof att["mimeType"] !== "string" || att["mimeType"].length === 0) {
          throw new Error(
            `Attachment at index ${attIndex} for message ${index} requires a valid mimeType.`,
          );
        }
        if (typeof att["base64Data"] !== "string" || att["base64Data"].length === 0) {
          throw new Error(
            `Attachment at index ${attIndex} for message ${index} requires base64Data.`,
          );
        }
      }
    }
  }
}

/**
 * Creates a new chat session with default metadata.
 *
 * @param name - Initial display name for the chat. Defaults to `"New Chat"`.
 * @param modelPath - Absolute path to the model that will be used for this chat. (Optional)
 * @returns A promise that resolves to the newly created {@link ChatSession} object.
 * @throws {DatabaseError} If the database operation fails.
 */
export async function createChat(
  name: string = "New Chat",
  modelPath?: string,
): Promise<ChatSession> {
  const db = getDb();
  const id = Bun.randomUUIDv7();
  const now = Date.now();
  const stmt = db.query(
    "INSERT INTO chats (id, name, created_at, updated_at, model_path) VALUES (?, ?, ?, ?, ?)",
  );
  stmt.run(id, name, now, now, modelPath || null);

  return {
    id,
    name,
    createdAt: now,
    updatedAt: now,
    isBranch: false,
    modelPath,
  };
}

function escapeLikePattern(value: string): string {
  return value.replace(/\\/g, "\\\\").replace(/%/g, "\\%").replace(/_/g, "\\_");
}

/**
 * Converts a user search string into a safe SQLite FTS5 `MATCH` expression.
 *
 * Each whitespace-separated term is double-quoted with internal quotes escaped
 * and suffixed with `*` for prefix matching so punctuation, operators (`OR`, `NOT`),
 * and colons never trigger an FTS5 syntax error.
 *
 * @param rawQuery - Trimmed user search text.
 * @returns FTS5 `MATCH` query string, or `null` when no searchable tokens exist.
 */
export function buildFts5MatchQuery(rawQuery: string): string | null {
  const tokens = rawQuery
    .trim()
    .split(/\s+/)
    .map((token) => token.replace(/^"+|"+$/g, ""))
    .filter((token) => token.length > 0 && /[\p{L}\p{N}]/u.test(token));
  if (tokens.length === 0) return null;
  return tokens.map((token) => `"${token.replaceAll('"', '""')}"*`).join(" ");
}

/**
 * Retrieves a list of chat sessions, optionally filtered by chat title or
 * full-text message contents (via SQLite FTS5 with safe `LIKE` fallback).
 *
 * @param search - Optional query string to match against chat names and message bodies.
 * @param limit - Maximum number of chats to return.
 * @param offset - Number of chats to skip before returning results.
 * @returns A promise that resolves to an array of {@link ChatSession} basic metadata.
 */
export async function getChats(
  search?: string,
  limit: number = 300,
  offset: number = 0,
): Promise<ChatSession[]> {
  const db = getDb();
  const baseSelect =
    "SELECT id, name, created_at as createdAt, updated_at as updatedAt, parent_id as parentId, is_branch as isBranch, model_path as modelPath, system_preset_id as systemPresetId, inference_preset_id as inferencePresetId FROM chats";
  const trimmedSearch = search?.trim() ?? "";

  if (!trimmedSearch) {
    const rows = db
      .query<ChatSession, [number, number]>(
        `${baseSelect} ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?`,
      )
      .all(limit, offset);
    return rows.map((r) => ({ ...r, isBranch: Boolean(r.isBranch) }) as ChatSession);
  }

  const likePattern = `%${escapeLikePattern(trimmedSearch)}%`;
  const ftsQuery = buildFts5MatchQuery(trimmedSearch);

  if (ftsQuery) {
    try {
      const query = `${baseSelect} WHERE name LIKE ? ESCAPE '\\' OR id IN (SELECT chat_id FROM messages_fts WHERE messages_fts MATCH ?) ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?`;
      const rows = db
        .query<ChatSession, [string, string, number, number]>(query)
        .all(likePattern, ftsQuery, limit, offset);
      return rows.map((r) => ({ ...r, isBranch: Boolean(r.isBranch) }) as ChatSession);
    } catch (err) {
      logWarn("[chatRepo] FTS5 search failed; falling back to LIKE search", {
        search: trimmedSearch,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  const fallbackRows = db
    .query<ChatSession, [string, string, number, number]>(
      `${baseSelect} WHERE name LIKE ? ESCAPE '\\' OR id IN (SELECT chat_id FROM messages WHERE content LIKE ? ESCAPE '\\') ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?`,
    )
    .all(likePattern, likePattern, limit, offset);
  return fallbackRows.map((r) => ({ ...r, isBranch: Boolean(r.isBranch) }) as ChatSession);
}

/**
 * Retrieves a single chat session including its full message history and attachments.
 *
 * @param id - The unique UUID of the chat session.
 * @param messageLimit - Optional maximum number of messages to load.
 * @param messageOffset - Optional offset applied when paginating messages.
 * @returns A promise that resolves to the {@link ChatSession} or null if not found.
 */
export async function getChat(
  id: string,
  messageLimit?: number,
  messageOffset?: number,
  beforePosition?: number,
): Promise<ChatSession | null> {
  const db = getDb();
  const stmt = db.query<ChatSession, [string]>(
    "SELECT id, name, created_at as createdAt, updated_at as updatedAt, parent_id as parentId, is_branch as isBranch, model_path as modelPath, system_preset_id as systemPresetId, inference_preset_id as inferencePresetId FROM chats WHERE id = ?",
  );
  const chatRow = stmt.get(id);

  if (!chatRow) return null;

  const chat = {
    ...chatRow,
    isBranch: Boolean(chatRow.isBranch),
  } as ChatSession;

  // M10 fix: support optional pagination to avoid loading 10,000+ messages in a single response.
  // When messageLimit is provided, load only the last N messages (for the HTTP API).
  // When omitted, load all messages (for internal callers like streamProxy).
  if (messageLimit !== undefined && messageLimit > 0) {
    // Count total first so the client knows if there are more
    const countRow = db
      .query<{ cnt: number }, [string]>("SELECT COUNT(*) as cnt FROM messages WHERE chat_id = ?")
      .get(id);
    const totalMessages = countRow?.cnt ?? 0;
    chat.totalMessages = totalMessages;

    if (beforePosition !== undefined) {
      const msgStmt = db.query<ChatMessageRow, [string, number, number]>(
        `SELECT ${MESSAGE_SELECT_COLUMNS} FROM messages WHERE chat_id = ? AND position < ? ORDER BY position DESC LIMIT ?`,
      );
      chat.messages = msgStmt
        .all(id, beforePosition, messageLimit)
        .reverse()
        .map(hydrateChatMessage);
    } else {
      const offset = messageOffset ?? 0;
      const msgStmt = db.query<ChatMessageRow, [string, number, number]>(
        `SELECT ${MESSAGE_SELECT_COLUMNS} FROM messages WHERE chat_id = ? ORDER BY position DESC LIMIT ? OFFSET ?`,
      );
      chat.messages = msgStmt.all(id, messageLimit, offset).reverse().map(hydrateChatMessage);
    }
  } else {
    const msgStmt = db.query<ChatMessageRow, [string]>(
      `SELECT ${MESSAGE_SELECT_COLUMNS} FROM messages WHERE chat_id = ? ORDER BY position ASC`,
    );
    chat.messages = msgStmt.all(id).map(hydrateChatMessage);
  }

  if (chat.messages.length > 0) {
    const attMap = new Map<string, Attachment[]>();
    type AttachmentDbRow = {
      id: string;
      messageId: string;
      mimeType: string;
      filePath: string;
      fileName: string;
      virBudget: number | null;
      createdAt: number;
      textTruncated: number;
    };
    const isFullChatLoad =
      chat.totalMessages === undefined || chat.messages.length >= chat.totalMessages;
    const attachmentRows = isFullChatLoad
      ? db
          .query<AttachmentDbRow, [string]>(
            "SELECT a.id, a.message_id as messageId, a.mime_type as mimeType, a.file_path as filePath, a.file_name as fileName, a.vir_budget as virBudget, a.created_at as createdAt, a.text_truncated as textTruncated FROM attachments a JOIN messages m ON a.message_id = m.id WHERE m.chat_id = ?",
          )
          .all(id)
      : db
          .query<AttachmentDbRow, [string]>(
            "SELECT id, message_id as messageId, mime_type as mimeType, file_path as filePath, file_name as fileName, vir_budget as virBudget, created_at as createdAt, text_truncated as textTruncated FROM attachments WHERE message_id IN (SELECT value FROM json_each(?))",
          )
          .all(JSON.stringify(chat.messages.map((m) => m.id)));

    for (const att of attachmentRows) {
      let arr = attMap.get(att.messageId);
      if (!arr) {
        arr = [];
        attMap.set(att.messageId, arr);
      }
      arr.push({
        id: att.id,
        messageId: att.messageId,
        mimeType: att.mimeType,
        filePath: att.filePath,
        fileName: att.fileName,
        virBudget: att.virBudget ?? undefined,
        createdAt: att.createdAt,
        ...(att.textTruncated ? { textTruncated: true } : {}),
      });
    }
    for (const msg of chat.messages) {
      msg.attachments = attMap.get(msg.id) || [];
    }
  }

  // Summarize multimodal attachments across the entire chat (including turns
  // outside the loaded pagination window) so model-switch guards never miss
  // older image, video, or audio history. When every message in the chat is
  // already loaded in memory, derive the summary without an extra SQL JOIN.
  const allMessagesLoaded =
    chat.totalMessages === undefined || chat.messages.length >= chat.totalMessages;
  let hasVision = false;
  let hasAudio = false;
  if (allMessagesLoaded) {
    for (const msg of chat.messages) {
      for (const att of msg.attachments ?? []) {
        if (att.mimeType.startsWith("image/") || att.mimeType.startsWith("video/")) {
          hasVision = true;
        } else if (!isExtractedVideoAudioAttachment(att) && att.mimeType.startsWith("audio/")) {
          hasAudio = true;
        }
        if (hasVision && hasAudio) break;
      }
      if (hasVision && hasAudio) break;
    }
  } else {
    const mediaRows = db
      .query<{ mimeType: string; filePath: string; fileName: string }, [string]>(
        "SELECT a.mime_type as mimeType, a.file_path as filePath, a.file_name as fileName FROM attachments a JOIN messages m ON m.id = a.message_id WHERE m.chat_id = ?",
      )
      .all(id);
    for (const row of mediaRows) {
      if (row.mimeType.startsWith("image/") || row.mimeType.startsWith("video/")) {
        hasVision = true;
      } else if (!isExtractedVideoAudioAttachment(row) && row.mimeType.startsWith("audio/")) {
        hasAudio = true;
      }
      if (hasVision && hasAudio) break;
    }
  }
  chat.mediaSummary = { hasVision, hasAudio };

  return chat;
}

/**
 * Loads the chat fields the prompt builder reads.
 *
 * Attachment rows are loaded only for messages that actually have attachments.
 * Metrics stay on the row so context occupancy can be read without rebuilding a prompt.
 *
 * @param id - Chat session identifier.
 * @returns The chat and its prompt messages, or `null` when the chat does not exist.
 */
export async function getChatForPrompt(id: string): Promise<ChatSession | null> {
  const db = getDb();
  const chatRow = db
    .query<ChatSession, [string]>(
      "SELECT id, name, created_at as createdAt, updated_at as updatedAt, parent_id as parentId, is_branch as isBranch, model_path as modelPath, system_preset_id as systemPresetId, inference_preset_id as inferencePresetId FROM chats WHERE id = ?",
    )
    .get(id);
  if (!chatRow) return null;

  const chat = {
    ...chatRow,
    isBranch: Boolean(chatRow.isBranch),
  } as ChatSession;
  const messages = db
    .query<ChatMessageRow, [string]>(
      `SELECT ${PROMPT_MESSAGE_SELECT_COLUMNS} FROM messages WHERE chat_id = ? ORDER BY position ASC`,
    )
    .all(id)
    .map(hydrateChatMessage);
  chat.messages = messages;

  const attachmentRows = db
    .query<
      {
        id: string;
        messageId: string;
        mimeType: string;
        filePath: string;
        fileName: string;
        virBudget: number | null;
        virKey: string | null;
        createdAt: number;
        textTruncated: number;
      },
      [string]
    >(
      "SELECT a.id, a.message_id as messageId, a.mime_type as mimeType, a.file_path as filePath, a.file_name as fileName, a.vir_budget as virBudget, a.vir_key as virKey, a.created_at as createdAt, a.text_truncated as textTruncated FROM attachments a JOIN messages m ON a.message_id = m.id WHERE m.chat_id = ?",
    )
    .all(id);
  if (attachmentRows.length === 0) {
    for (const message of messages) message.attachments = [];
    return chat;
  }
  const attachmentsByMessage = new Map<string, Attachment[]>();
  for (const row of attachmentRows) {
    let list = attachmentsByMessage.get(row.messageId);
    if (!list) {
      list = [];
      attachmentsByMessage.set(row.messageId, list);
    }
    list.push({
      id: row.id,
      messageId: row.messageId,
      mimeType: row.mimeType,
      filePath: row.filePath,
      fileName: row.fileName,
      virBudget: row.virBudget ?? undefined,
      ...(row.virKey !== null ? { virKey: row.virKey } : {}),
      createdAt: row.createdAt,
      ...(row.textTruncated ? { textTruncated: true } : {}),
    });
  }
  for (const message of messages) {
    message.attachments = attachmentsByMessage.get(message.id) ?? [];
  }
  return chat;
}

/**
 * Lightweight metadata for one message row used by route guards and branch helpers
 * without hydrating full text, swipes, metrics, or attachments.
 */
export interface MessageMetaRow {
  /** Message UUID. */
  id: string;
  /** Message author role. */
  role: ChatMessage["role"];
  /** Monotonic message position within the chat. */
  position: number;
  /** Whether the assistant row carries tool calls. */
  hasToolCalls: boolean;
}

/**
 * Checks whether a chat row exists without loading its messages or attachments.
 *
 * @param id - Chat session UUID.
 * @returns `true` when the chat exists.
 */
export function chatExists(id: string): boolean {
  return Boolean(
    getDb().query<{ id: string }, [string]>("SELECT id FROM chats WHERE id = ?").get(id),
  );
}

/**
 * Reads the role of the latest message in a chat alongside chat existence.
 *
 * @param id - Chat session UUID.
 * @returns Chat existence flag and latest message role (`null` if empty).
 */
export function getLastMessageRole(id: string): {
  exists: boolean;
  role: ChatMessage["role"] | null;
} {
  if (!chatExists(id)) return { exists: false, role: null };
  const row = getDb()
    .query<{ role: ChatMessage["role"] }, [string]>(
      "SELECT role FROM messages WHERE chat_id = ? ORDER BY position DESC LIMIT 1",
    )
    .get(id);
  return { exists: true, role: row?.role ?? null };
}

/**
 * Loads only `(id, role, position, tool_calls_json IS NOT NULL)` for a chat's messages,
 * avoiding heavy content/metrics/swipes hydration and attachment queries.
 *
 * @param id - Chat session UUID.
 * @returns Ordered lightweight message metadata, or `null` when the chat does not exist.
 */
export function getChatMessageMeta(id: string): MessageMetaRow[] | null {
  if (!chatExists(id)) return null;
  const rows = getDb()
    .query<
      { id: string; role: ChatMessage["role"]; position: number; hasToolCalls: number },
      [string]
    >(
      "SELECT id, role, position, (tool_calls_json IS NOT NULL AND length(tool_calls_json) > 0) as hasToolCalls FROM messages WHERE chat_id = ? ORDER BY position ASC",
    )
    .all(id);
  return rows.map((row) => ({
    id: row.id,
    role: row.role,
    position: row.position,
    hasToolCalls: Boolean(row.hasToolCalls),
  }));
}

/**
 * Minimal first-turn snapshot needed by autonaming without loading the full transcript.
 */
export interface AutonameChatSnapshot {
  /** Current stored chat name. */
  name: string;
  /** Total message count in the chat. */
  messageCount: number;
  /** First user message text (first non-empty user message, or earliest user message), if any. */
  userContent: string | null;
  /** Attachment filenames on the selected user message when its text is empty. */
  userAttachmentNames: string[];
  /** First non-empty assistant message text, if any. */
  assistantContent: string | null;
}

/**
 * Reads only the chat title, message count, first user message, and first non-empty
 * assistant message needed for autonaming, avoiding full transcript hydration.
 *
 * @param chatId - Chat session UUID.
 * @returns Lightweight autoname snapshot, or `null` when the chat does not exist.
 */
export function getChatFirstTurnForAutoname(chatId: string): AutonameChatSnapshot | null {
  const db = getDb();
  const chatRow = db
    .query<{ name: string }, [string]>("SELECT name FROM chats WHERE id = ?")
    .get(chatId);
  if (!chatRow) return null;

  const countRow = db
    .query<{ cnt: number }, [string]>("SELECT COUNT(*) as cnt FROM messages WHERE chat_id = ?")
    .get(chatId);
  const messageCount = countRow?.cnt ?? 0;
  if (messageCount < 2) {
    return {
      name: chatRow.name,
      messageCount,
      userContent: null,
      userAttachmentNames: [],
      assistantContent: null,
    };
  }

  const nonEmptyUser = db
    .query<{ id: string; content: string }, [string]>(
      "SELECT id, content FROM messages WHERE chat_id = ? AND role = 'user' AND length(trim(content)) > 0 ORDER BY position ASC LIMIT 1",
    )
    .get(chatId);
  const userRow =
    nonEmptyUser ??
    db
      .query<{ id: string; content: string }, [string]>(
        "SELECT id, content FROM messages WHERE chat_id = ? AND role = 'user' ORDER BY position ASC LIMIT 1",
      )
      .get(chatId);

  const asstRow = db
    .query<{ content: string }, [string]>(
      "SELECT content FROM messages WHERE chat_id = ? AND role = 'assistant' AND length(trim(content)) > 0 ORDER BY position ASC LIMIT 1",
    )
    .get(chatId);

  let userAttachmentNames: string[] = [];
  if (userRow && userRow.content.trim().length === 0) {
    userAttachmentNames = db
      .query<{ file_name: string }, [string]>(
        "SELECT file_name FROM attachments WHERE message_id = ?",
      )
      .all(userRow.id)
      .map((row) => row.file_name);
  }

  return {
    name: chatRow.name,
    messageCount,
    userContent: userRow ? userRow.content : null,
    userAttachmentNames,
    assistantContent: asstRow ? asstRow.content : null,
  };
}

/**
 * Updates metadata for an existing chat session.
 *
 * @param id - The unique UUID of the chat session.
 * @param updates - Partial object containing fields to update.
 * @returns `true` when the chat row existed and was updated, `false` when no matching row exists.
 */
export async function updateChat(id: string, updates: Partial<ChatSession>): Promise<boolean> {
  const db = getDb();
  const setStatements: string[] = [];
  const values: (string | number)[] = [];

  if (updates.name !== undefined) {
    setStatements.push("name = ?");
    values.push(updates.name);
  }
  if (updates.modelPath !== undefined) {
    setStatements.push("model_path = ?");
    values.push(updates.modelPath);
  }
  if (updates.systemPresetId !== undefined) {
    setStatements.push("system_preset_id = ?");
    values.push(updates.systemPresetId);
  }
  if (updates.inferencePresetId !== undefined) {
    setStatements.push("inference_preset_id = ?");
    values.push(updates.inferencePresetId);
  }

  setStatements.push("updated_at = ?");
  values.push(Date.now());

  values.push(id);

  const query = `UPDATE chats SET ${setStatements.join(", ")} WHERE id = ?`;
  const result = db.query(query).run(...values);
  return result.changes > 0;
}

/**
 * Deletes a chat session and all its associated messages and attachments.
 *
 * @param id - The unique UUID of the chat session to delete.
 * @returns A promise that resolves once the chat row and any attachment files have been removed.
 */
export async function deleteChat(id: string): Promise<void> {
  const db = getDb();

  const attachRows = db.transaction(() => {
    const rows = db
      .query<{ file_path: string }, [string]>(
        `
      SELECT a.file_path 
      FROM attachments a
      JOIN messages m ON a.message_id = m.id
      WHERE m.chat_id = ?
    `,
      )
      .all(id);

    db.query("UPDATE chats SET parent_id = NULL WHERE parent_id = ?").run(id);
    db.query("DELETE FROM messages WHERE chat_id = ?").run(id);
    db.query("DELETE FROM chats WHERE id = ?").run(id);
    return rows;
  })();
  invalidateChatContextUsage(id);

  // M11 fix: evict prompt cache stats for the deleted chat
  try {
    const { evictPromptCacheStats } = await import("../promptCache");
    evictPromptCacheStats(id);
  } catch {
    // Non-critical — stats eviction failure shouldn't block chat deletion
  }
  try {
    const { deleteSlotCacheForChat } = await import("../slotCache");
    await deleteSlotCacheForChat(id);
  } catch {
    // Non-critical — disk slot cache cleanup failure shouldn't block chat deletion
  }

  for (const row of attachRows) {
    try {
      const fullPath = resolveAttachmentPath(row.file_path);
      if (fullPath) await Bun.file(fullPath).delete();
    } catch (e) {
      // S13 fix: log file deletion failures for debugging
      logWarn("[chatRepo] Failed to delete attachment file during chat cleanup", {
        chatId: id,
        filePath: row.file_path,
        error: e instanceof Error ? e.message : String(e),
      });
    }
  }

  // Also clean out the chat directory cleanly
  try {
    const chatDir = resolveAppDataPath("attachments", id);
    await fs.rm(chatDir, { recursive: true, force: true });
  } catch (e) {
    // S13 fix: log directory cleanup failures
    logWarn("[chatRepo] Failed to remove chat attachments directory", {
      chatId: id,
      error: e instanceof Error ? e.message : String(e),
    });
  }
}

/**
 * Appends a new message to a chat session.
 *
 * @param message - The {@link ChatMessage} object to persist.
 * @returns A promise that resolves once the message row and chat timestamp are written.
 */
export async function addMessage(message: ChatMessage): Promise<void> {
  const db = getDb();
  const insert = db.transaction((msg: ChatMessage) => {
    const position = getNextPosition(msg.chatId);
    msg.position = position;
    db.query(
      `
    INSERT INTO messages (id, chat_id, role, content, raw_content, thinking_content, position, created_at, tool_call_id, tool_calls_json, metrics_json, swipes_json, active_swipe_index)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `,
    ).run(
      msg.id,
      msg.chatId,
      msg.role,
      msg.content,
      msg.rawContent,
      msg.thinkingContent || null,
      position,
      msg.createdAt,
      msg.toolCallId || null,
      normalizeToolCallsJson(msg.toolCallsJson, "message save") || null,
      msg.metrics ? JSON.stringify(msg.metrics) : null,
      msg.swipes && msg.swipes.length > 0 ? JSON.stringify(msg.swipes) : null,
      msg.activeSwipeIndex ?? 0,
    );

    db.query("UPDATE chats SET updated_at = ? WHERE id = ?").run(Date.now(), msg.chatId);
  });
  insert(message);
  if (message.metrics) {
    invalidateChatContextUsage(message.chatId);
  }
}

/**
 * Updates an individual message's textual content.
 *
 * @param id - UUID of the message.
 * @param content - Parsed content (with thinking tags removed if applicable).
 * @param rawContent - Original raw output from the model.
 * @param thinkingContent - Optional extracted thinking trace content.
 * @param chatId - When provided, the message must belong to this chat.
 * @returns `true` when a matching row was updated.
 */
export async function updateMessage(
  id: string,
  content: string,
  rawContent: string,
  thinkingContent?: string,
  chatId?: string,
): Promise<boolean> {
  const db = getDb();
  const updatedOwner = db.transaction((): string | null => {
    const existing = chatId
      ? db
          .query<
            { chat_id: string; swipes_json: string | null; active_swipe_index: number },
            [string, string]
          >(
            "SELECT chat_id, swipes_json, active_swipe_index FROM messages WHERE id = ? AND chat_id = ?",
          )
          .get(id, chatId)
      : db
          .query<
            { chat_id: string; swipes_json: string | null; active_swipe_index: number },
            [string]
          >("SELECT chat_id, swipes_json, active_swipe_index FROM messages WHERE id = ?")
          .get(id);
    if (!existing) return null;

    let nextSwipesJson = existing.swipes_json;
    const swipes = parseMessageSwipes(existing.swipes_json);
    if (swipes && swipes.length > 0) {
      const idx = Math.max(0, Math.min(existing.active_swipe_index ?? 0, swipes.length - 1));
      const currentSwipe = swipes[idx];
      if (currentSwipe) {
        swipes[idx] = {
          ...currentSwipe,
          content,
          rawContent,
          ...(thinkingContent ? { thinkingContent } : {}),
        };
        if (!thinkingContent) {
          delete swipes[idx]?.thinkingContent;
        }
        nextSwipesJson = JSON.stringify(swipes);
      }
    }

    db.query(
      "UPDATE messages SET content = ?, raw_content = ?, thinking_content = ?, swipes_json = ? WHERE id = ?",
    ).run(content, rawContent, thinkingContent || null, nextSwipesJson, id);
    db.query("UPDATE chats SET updated_at = ? WHERE id = ?").run(Date.now(), existing.chat_id);
    return existing.chat_id;
  })();

  if (!updatedOwner) return false;
  invalidateChatContextUsage(updatedOwner);
  return true;
}

/**
 * Prepares an existing assistant message row for an in-place swipe regeneration
 * by snapshotting the current active variant into `swipes_json`, appending a
 * fresh empty swipe slot, and making that new slot active.
 *
 * @param chatId - Owning chat session identifier.
 * @param messageId - Assistant message identifier to regenerate in place.
 * @returns Updated hydrated message plus the previous active index for rollback, or `null` if missing.
 */
export function appendAssistantSwipeSlot(
  chatId: string,
  messageId: string,
): { message: ChatMessage; previousSwipeIndex: number } | null {
  const db = getDb();
  const result = db.transaction(() => {
    const row = db
      .query<ChatMessageRow, [string, string]>(
        `SELECT ${MESSAGE_SELECT_COLUMNS} FROM messages WHERE id = ? AND chat_id = ?`,
      )
      .get(messageId, chatId);
    if (row?.role !== "assistant") return null;

    const hydrated = hydrateChatMessage(row);
    const existingSwipes = hydrated.swipes ? [...hydrated.swipes] : [];
    const previousSwipeIndex =
      existingSwipes.length > 0
        ? Math.max(0, Math.min(hydrated.activeSwipeIndex ?? 0, existingSwipes.length - 1))
        : 0;

    const currentSnapshot: MessageSwipe = {
      content: hydrated.content,
      rawContent: hydrated.rawContent,
      ...(hydrated.thinkingContent ? { thinkingContent: hydrated.thinkingContent } : {}),
      ...(hydrated.metrics ? { metrics: hydrated.metrics } : {}),
      createdAt: existingSwipes[previousSwipeIndex]?.createdAt ?? hydrated.createdAt,
    };

    if (existingSwipes.length === 0) {
      existingSwipes.push(currentSnapshot);
    } else {
      existingSwipes[previousSwipeIndex] = currentSnapshot;
    }

    const newSwipe: MessageSwipe = {
      content: "",
      rawContent: "",
      createdAt: Date.now(),
    };
    existingSwipes.push(newSwipe);
    const nextIndex = existingSwipes.length - 1;

    db.query(
      "UPDATE messages SET content = '', raw_content = '', thinking_content = NULL, metrics_json = NULL, swipes_json = ?, active_swipe_index = ? WHERE id = ?",
    ).run(JSON.stringify(existingSwipes), nextIndex, messageId);
    db.query("UPDATE chats SET updated_at = ? WHERE id = ?").run(Date.now(), chatId);

    const updated: ChatMessage = {
      ...hydrated,
      content: "",
      rawContent: "",
      thinkingContent: undefined,
      metrics: undefined,
      swipes: existingSwipes,
      activeSwipeIndex: nextIndex,
      attachments: [],
    };
    return { message: updated, previousSwipeIndex };
  })();

  if (result) {
    invalidateChatContextUsage(chatId);
  }
  return result;
}

/**
 * Synchronizes the currently active swipe entry in `messages.swipes_json` when
 * a message row has stored swipes.
 *
 * @param messageId - Assistant message identifier.
 * @param payload - Updated active text, thinking content, and optional metrics.
 * @returns Updated `{ swipes, activeSwipeIndex }` when the message uses swipes, or `null`.
 */
export function syncMessageActiveSwipe(
  messageId: string,
  payload: {
    content: string;
    rawContent: string;
    thinkingContent?: string | undefined;
    metrics?: MessageMetrics | undefined;
  },
): { swipes: MessageSwipe[]; activeSwipeIndex: number } | null {
  const db = getDb();
  const row = db
    .query<{ swipes_json: string | null; active_swipe_index: number }, [string]>(
      "SELECT swipes_json, active_swipe_index FROM messages WHERE id = ?",
    )
    .get(messageId);
  if (!row?.swipes_json) return null;

  const swipes = parseMessageSwipes(row.swipes_json);
  if (!swipes || swipes.length === 0) return null;
  const idx = Math.max(0, Math.min(row.active_swipe_index ?? 0, swipes.length - 1));
  const prev = swipes[idx];
  swipes[idx] = {
    content: payload.content,
    rawContent: payload.rawContent,
    ...(payload.thinkingContent ? { thinkingContent: payload.thinkingContent } : {}),
    ...(payload.metrics
      ? { metrics: payload.metrics }
      : prev?.metrics
        ? { metrics: prev.metrics }
        : {}),
    createdAt: prev?.createdAt ?? Date.now(),
  };

  db.query("UPDATE messages SET swipes_json = ? WHERE id = ?").run(
    JSON.stringify(swipes),
    messageId,
  );
  return { swipes, activeSwipeIndex: idx };
}

/**
 * Rolls back a newly appended empty swipe slot when regeneration fails or is
 * cancelled before producing any output, restoring the user's previous swipe.
 *
 * @param messageId - Assistant message identifier.
 * @param previousSwipeIndex - Swipe index that was active before regeneration started.
 * @returns The restored {@link ChatMessage}, or `null` if no rollback applied.
 */
export function rollbackAssistantSwipeSlot(
  messageId: string,
  previousSwipeIndex: number,
): ChatMessage | null {
  const db = getDb();
  const restored = db.transaction(() => {
    const row = db
      .query<ChatMessageRow, [string]>(
        `SELECT ${MESSAGE_SELECT_COLUMNS} FROM messages WHERE id = ?`,
      )
      .get(messageId);
    if (!row) return null;
    const swipes = parseMessageSwipes(row.swipesJson);
    if (!swipes || swipes.length <= 1) return null;

    const trimmed = swipes.slice(0, -1);
    const restoreIdx = Math.max(0, Math.min(previousSwipeIndex, trimmed.length - 1));
    const target = trimmed[restoreIdx];
    if (!target) return null;

    const nextSwipesJson = trimmed.length > 1 ? JSON.stringify(trimmed) : null;
    const nextActiveIndex = trimmed.length > 1 ? restoreIdx : 0;

    db.query(
      "UPDATE messages SET content = ?, raw_content = ?, thinking_content = ?, metrics_json = ?, swipes_json = ?, active_swipe_index = ? WHERE id = ?",
    ).run(
      target.content,
      target.rawContent,
      target.thinkingContent || null,
      target.metrics ? JSON.stringify(target.metrics) : null,
      nextSwipesJson,
      nextActiveIndex,
      messageId,
    );
    db.query("UPDATE chats SET updated_at = ? WHERE id = ?").run(Date.now(), row.chatId);

    const updatedRow = db
      .query<ChatMessageRow, [string]>(
        `SELECT ${MESSAGE_SELECT_COLUMNS} FROM messages WHERE id = ?`,
      )
      .get(messageId);
    return updatedRow ? { ...hydrateChatMessage(updatedRow), attachments: [] } : null;
  })();

  if (restored) {
    invalidateChatContextUsage(restored.chatId);
  }
  return restored;
}

/**
 * Switches an assistant message's active swipe to a new index or relative offset.
 *
 * @param chatId - Owning chat session identifier.
 * @param messageId - Assistant message identifier.
 * @param target - Explicit zero-based `index` or relative `delta` (`-1` / `+1`).
 * @returns Updated {@link ChatMessage}, `"not_found"`, or `"out_of_range"`.
 */
export function switchMessageSwipe(
  chatId: string,
  messageId: string,
  target: { index?: number; delta?: number },
): ChatMessage | "not_found" | "out_of_range" {
  const db = getDb();
  const outcome = db.transaction((): ChatMessage | "not_found" | "out_of_range" => {
    const row = db
      .query<ChatMessageRow, [string, string]>(
        `SELECT ${MESSAGE_SELECT_COLUMNS} FROM messages WHERE id = ? AND chat_id = ?`,
      )
      .get(messageId, chatId);
    if (!row) return "not_found";

    const swipes = parseMessageSwipes(row.swipesJson);
    if (!swipes || swipes.length === 0) return "out_of_range";

    const currentIdx = Math.max(0, Math.min(row.activeSwipeIndex ?? 0, swipes.length - 1));
    const nextIdx =
      target.index !== undefined
        ? Math.trunc(target.index)
        : target.delta !== undefined
          ? currentIdx + Math.trunc(target.delta)
          : currentIdx;

    if (nextIdx < 0 || nextIdx >= swipes.length) {
      return "out_of_range";
    }

    const chosen = swipes[nextIdx];
    if (!chosen) return "out_of_range";

    db.query(
      "UPDATE messages SET content = ?, raw_content = ?, thinking_content = ?, metrics_json = ?, active_swipe_index = ? WHERE id = ?",
    ).run(
      chosen.content,
      chosen.rawContent,
      chosen.thinkingContent || null,
      chosen.metrics ? JSON.stringify(chosen.metrics) : null,
      nextIdx,
      messageId,
    );
    db.query("UPDATE chats SET updated_at = ? WHERE id = ?").run(Date.now(), chatId);

    const updatedRow = db
      .query<ChatMessageRow, [string]>(
        `SELECT ${MESSAGE_SELECT_COLUMNS} FROM messages WHERE id = ?`,
      )
      .get(messageId);
    return updatedRow ? { ...hydrateChatMessage(updatedRow), attachments: [] } : "not_found";
  })();

  if (typeof outcome !== "string") {
    invalidateChatContextUsage(chatId);
  }
  return outcome;
}

/**
 * Reads the id of the latest message in a chat transcript.
 *
 * @param chatId - Chat whose persisted head should be returned.
 * @returns The last message id, or `null` when the chat has no messages.
 */
export function getLastMessageId(chatId: string): string | null {
  const row = getDb()
    .query<{ id: string }, [string]>(
      "SELECT id FROM messages WHERE chat_id = ? ORDER BY position DESC LIMIT 1",
    )
    .get(chatId);
  return row?.id ?? null;
}

/**
 * Deletes all messages in a chat that appear after a specific position.
 *
 * @param chatId - UUID of the chat session.
 * @param position - The position index. Messages with position > this value will be removed.
 * @returns A promise that resolves once the target messages and attachment files are removed.
 */
export async function deleteMessagesAfter(chatId: string, position: number): Promise<void> {
  const db = getDb();

  const { deletedMessageIds, attachRows } = db.transaction(() => {
    const messageRows = db
      .query<{ id: string }, [string, number]>(
        "SELECT id FROM messages WHERE chat_id = ? AND position > ?",
      )
      .all(chatId, position);
    const attachments = db
      .query<{ file_path: string }, [string, number]>(
        `
      SELECT a.file_path 
      FROM attachments a
      JOIN messages m ON a.message_id = m.id
      WHERE m.chat_id = ? AND m.position > ?
    `,
      )
      .all(chatId, position);

    db.query("DELETE FROM messages WHERE chat_id = ? AND position > ?").run(chatId, position);
    db.query("UPDATE chats SET updated_at = ? WHERE id = ?").run(Date.now(), chatId);
    return {
      deletedMessageIds: messageRows.map((m) => m.id),
      attachRows: attachments,
    };
  })();
  invalidateChatContextUsage(chatId);

  if (attachRows.length > 0) {
    await Promise.all(attachRows.map((row) => deleteAttachmentAndSidecars(row.file_path)));
  }
  const chatAttachDir = resolveAppDataPath("attachments", chatId);
  const hasChatAttachDir = await fs
    .access(chatAttachDir)
    .then(() => true)
    .catch(() => false);
  if (hasChatAttachDir) {
    await Promise.all(
      deletedMessageIds.map((msgId) =>
        fs.rm(path.join(chatAttachDir, msgId), { recursive: true, force: true }).catch(() => {}),
      ),
    );
  }
}

/**
 * Deletes a specific message and all subsequent messages in that chat.
 *
 * @param chatId - UUID of the chat session.
 * @param messageId - UUID of the message to delete.
 * @returns `true` when the message existed and was deleted with its successors.
 */
export async function deleteMessageAndSubsequent(
  chatId: string,
  messageId: string,
): Promise<boolean> {
  const db = getDb();
  const result = db.transaction(() => {
    const row = db
      .query<{ position: number }, [string, string]>(
        "SELECT position FROM messages WHERE id = ? AND chat_id = ?",
      )
      .get(messageId, chatId);
    if (!row) return null;

    const messageRows = db
      .query<{ id: string }, [string, number]>(
        "SELECT id FROM messages WHERE chat_id = ? AND position >= ?",
      )
      .all(chatId, row.position);
    const attachRows = db
      .query<{ file_path: string }, [string, number]>(
        `
      SELECT a.file_path 
      FROM attachments a
      JOIN messages m ON a.message_id = m.id
      WHERE m.chat_id = ? AND m.position >= ?
    `,
      )
      .all(chatId, row.position);

    db.query("DELETE FROM messages WHERE chat_id = ? AND position >= ?").run(chatId, row.position);
    db.query("UPDATE chats SET updated_at = ? WHERE id = ?").run(Date.now(), chatId);
    return {
      deletedMessageIds: messageRows.map((m) => m.id),
      attachRows,
    };
  })();

  if (!result) return false;
  invalidateChatContextUsage(chatId);

  if (result.attachRows.length > 0) {
    await Promise.all(
      result.attachRows.map((attach) => deleteAttachmentAndSidecars(attach.file_path)),
    );
  }
  const chatAttachDir = resolveAppDataPath("attachments", chatId);
  const hasChatAttachDir = await fs
    .access(chatAttachDir)
    .then(() => true)
    .catch(() => false);
  if (hasChatAttachDir) {
    await Promise.all(
      result.deletedMessageIds.map((msgId) =>
        fs.rm(path.join(chatAttachDir, msgId), { recursive: true, force: true }).catch(() => {}),
      ),
    );
  }
  return true;
}

/**
 * Deletes only a single message in a chat while preserving all surrounding and
 * subsequent messages. Cleans up attachment files and sidecars for that message.
 *
 * @param chatId - UUID of the chat session.
 * @param messageId - UUID of the message to delete.
 * @returns `true` when the message existed and was deleted.
 */
export async function deleteSingleMessage(chatId: string, messageId: string): Promise<boolean> {
  const db = getDb();
  const attachRows = db.transaction(() => {
    const existing = db
      .query<{ id: string }, [string, string]>(
        "SELECT id FROM messages WHERE id = ? AND chat_id = ?",
      )
      .get(messageId, chatId);
    if (!existing) return null;

    const attachments = db
      .query<{ file_path: string }, [string]>(
        "SELECT file_path FROM attachments WHERE message_id = ?",
      )
      .all(messageId);

    db.query("DELETE FROM messages WHERE id = ? AND chat_id = ?").run(messageId, chatId);
    db.query("UPDATE chats SET updated_at = ? WHERE id = ?").run(Date.now(), chatId);
    return attachments;
  })();

  if (!attachRows) return false;
  invalidateChatContextUsage(chatId);

  if (attachRows.length > 0) {
    await Promise.all(attachRows.map((attach) => deleteAttachmentAndSidecars(attach.file_path)));
    await fs
      .rm(resolveAppDataPath("attachments", chatId, messageId), { recursive: true, force: true })
      .catch(() => {});
  }
  return true;
}

/**
 * Companion mmproj identity stored alongside a primary GGUF cache row so a
 * changed projector invalidates vision/audio encoder flags.
 */
export type GgufCacheCompanion = {
  /** Absolute path to the companion mmproj file, or empty when none. */
  mmprojPath?: string | null;
  /** mtime of the companion file in milliseconds, or 0 when none. */
  mmprojMtime?: number | null;
};

/**
 * Truncates a filesystem mtime to the integer milliseconds stored in `model_cache`.
 *
 * SQLite `INTEGER` columns drop the fractional part of `stat.mtimeMs`. Lookups must
 * use the same truncation or a rewrite in the same millisecond keeps stale encoder flags.
 *
 * @param mtimeMs - Filesystem modified time in milliseconds.
 * @returns A finite integer millisecond timestamp, or `0` when the input is not finite.
 */
function cacheMtime(mtimeMs: number): number {
  return Number.isFinite(mtimeMs) ? Math.trunc(mtimeMs) : 0;
}

/**
 * Full cached GGUF row including its companion mmproj cache key.
 */
export interface CachedGgufRow {
  /** Cached display metadata. */
  metadata: GgufDisplayMetadata;
  /** Companion mmproj path recorded when this row was written (empty string if none). */
  mmprojPath: string;
  /** Truncated millisecond mtime of the companion mmproj (`0` if none). */
  mmprojMtime: number;
}

/**
 * Retrieves the cached GGUF row together with its stored companion mmproj key
 * in a single SQLite lookup, allowing {@link scanModels} to check both primary
 * and companion freshness without issuing duplicate queries.
 *
 * @param filePath - Absolute path to the `.gguf` file.
 * @param mtime - Last modified timestamp of the file.
 * @returns Cached row with companion metadata, or `null` on miss.
 */
export async function getCachedGgufRow(
  filePath: string,
  mtime: number,
): Promise<CachedGgufRow | null> {
  const row = getDb()
    .query<{ metadata_json: string; mmproj_path: string; mmproj_mtime: number }, [string, number]>(
      "SELECT metadata_json, mmproj_path, mmproj_mtime FROM model_cache WHERE file_path = ? AND mtime = ?",
    )
    .get(filePath, cacheMtime(mtime));
  if (!row) return null;
  return {
    metadata: withToolCallingMetadata(JSON.parse(row.metadata_json) as GgufDisplayMetadata),
    mmprojPath: row.mmproj_path ?? "",
    mmprojMtime: row.mmproj_mtime ?? 0,
  };
}

/**
 * Retrieves cached GGUF metadata for a specific file version.
 *
 * When `companion` is provided, the mmproj path and mtime must also match so a
 * replaced projector is not served from a stale cache row.
 *
 * @param filePath - Absolute path to the .gguf file.
 * @param mtime - Last modified timestamp of the file.
 * @param companion - Optional mmproj identity that must match the cache row.
 * @returns The cached metadata or null if not found.
 */
export async function cachedGgufMetadata(
  filePath: string,
  mtime: number,
  companion?: GgufCacheCompanion,
): Promise<GgufDisplayMetadata | null> {
  if (companion !== undefined) {
    const mmprojPath = companion.mmprojPath ?? "";
    const mmprojMtime = cacheMtime(companion.mmprojMtime ?? 0);
    const row = getDb()
      .query<{ metadata_json: string }, [string, number, string, number]>(
        "SELECT metadata_json FROM model_cache WHERE file_path = ? AND mtime = ? AND mmproj_path = ? AND mmproj_mtime = ?",
      )
      .get(filePath, cacheMtime(mtime), mmprojPath, mmprojMtime);
    return row
      ? withToolCallingMetadata(JSON.parse(row.metadata_json) as GgufDisplayMetadata)
      : null;
  }

  const row = getDb()
    .query<{ metadata_json: string }, [string, number]>(
      "SELECT metadata_json FROM model_cache WHERE file_path = ? AND mtime = ?",
    )
    .get(filePath, cacheMtime(mtime));
  return row ? withToolCallingMetadata(JSON.parse(row.metadata_json) as GgufDisplayMetadata) : null;
}

/**
 * Looks for cached display metadata for a specific model path.
 *
 * @param filePath - The full absolute path to the local GGUF file.
 * @returns A promise resolving to the metadata config or null if not found.
 */
export async function getMetadataForPath(filePath: string): Promise<GgufDisplayMetadata | null> {
  const row = getDb()
    .query<{ metadata_json: string }, [string]>(
      "SELECT metadata_json FROM model_cache WHERE file_path = ? ORDER BY mtime DESC LIMIT 1",
    )
    .get(filePath);
  return row ? withToolCallingMetadata(JSON.parse(row.metadata_json) as GgufDisplayMetadata) : null;
}

/**
 * Persist cached display metadata for a specific model path to avoid re-parsing massive binaries.
 *
 * @param filePath - The full absolute path to the local GGUF file.
 * @param mtime - The current modified time of the GGUF file (to invalidate cache appropriately).
 * @param metadata - The loaded and processed metadata variables mapping to standard properties.
 * @param companion - Optional mmproj identity included in the cache key.
 * @returns A promise that resolves once the cache row has been written.
 */
export async function setCachedGgufMetadata(
  filePath: string,
  mtime: number,
  metadata: GgufDisplayMetadata,
  companion?: GgufCacheCompanion,
): Promise<void> {
  const mmprojPath = companion?.mmprojPath ?? "";
  const mmprojMtime = cacheMtime(companion?.mmprojMtime ?? 0);
  const db = getDb();
  const writeCache = db.transaction(() => {
    db.query("DELETE FROM model_cache WHERE file_path = ?").run(filePath);
    db.query(
      "INSERT OR REPLACE INTO model_cache (file_path, mtime, mmproj_path, mmproj_mtime, metadata_json) VALUES (?, ?, ?, ?, ?)",
    ).run(filePath, cacheMtime(mtime), mmprojPath, mmprojMtime, JSON.stringify(metadata));
  });
  writeCache();
}

/**
 * Updates cached GGUF metadata for a file while preserving any previously stored
 * companion mmproj path and mtime so on-demand enrichment (e.g. split-GGUF shard
 * tensor breakdowns) persists across subsequent optimization requests without
 * invalidating companion encoder cache keys.
 *
 * @param filePath - Absolute path to the primary GGUF file.
 * @param mtime - Last modified timestamp of the primary GGUF file.
 * @param metadata - Enriched display metadata to persist.
 * @returns A promise that resolves once the cache row is updated.
 */
export async function updateCachedGgufMetadataPreservingMmproj(
  filePath: string,
  mtime: number,
  metadata: GgufDisplayMetadata,
): Promise<void> {
  const db = getDb();
  const writeCache = db.transaction(() => {
    const existing = db
      .query<{ mmproj_path: string; mmproj_mtime: number }, [string]>(
        "SELECT mmproj_path, mmproj_mtime FROM model_cache WHERE file_path = ? ORDER BY mtime DESC LIMIT 1",
      )
      .get(filePath);
    const mmprojPath = existing?.mmproj_path ?? "";
    const mmprojMtime = existing?.mmproj_mtime ?? 0;
    db.query("DELETE FROM model_cache WHERE file_path = ?").run(filePath);
    db.query(
      "INSERT OR REPLACE INTO model_cache (file_path, mtime, mmproj_path, mmproj_mtime, metadata_json) VALUES (?, ?, ?, ?, ?)",
    ).run(filePath, cacheMtime(mtime), mmprojPath, mmprojMtime, JSON.stringify(metadata));
  });
  writeCache();
}

/**
 * Creates a new chat branch starting from a specific message.
 *
 * @param chatId - The original chat ID.
 * @param messageId - The message ID to serve as the branch point (inclusive).
 * @returns The ID of the newly created branch chat.
 */
/**
 * Result returned by {@link createBranchDetailed}, exposing both the new chat ID
 * and the copied head message ID so callers do not need to reload the branch.
 */
export interface CreatedBranchResult {
  /** Newly created branch chat UUID. */
  id: string;
  /** UUID of the final copied message in the new branch. */
  lastMessageId: string;
}

/**
 * Creates a new chat branch up through `messageId` and returns both the new
 * branch chat ID and its copied tail message ID.
 *
 * Reads only messages at `position <= targetPosition` directly from SQLite so
 * branching early in a long transcript avoids loading/hydrating later rows.
 *
 * @param chatId - The original chat ID.
 * @param messageId - Inclusive branch-point message ID.
 * @returns The new branch chat ID and its copied final message ID.
 */
export async function createBranchDetailed(
  chatId: string,
  messageId: string,
): Promise<CreatedBranchResult> {
  const db = getDb();
  const chatRow = db
    .query<
      {
        name: string;
        modelPath: string | null;
        systemPresetId: string | null;
        inferencePresetId: string | null;
      },
      [string]
    >(
      "SELECT name, model_path as modelPath, system_preset_id as systemPresetId, inference_preset_id as inferencePresetId FROM chats WHERE id = ?",
    )
    .get(chatId);
  if (!chatRow) throw new Error("Chat not found");

  const targetRow = db
    .query<{ position: number }, [string, string]>(
      "SELECT position FROM messages WHERE id = ? AND chat_id = ?",
    )
    .get(messageId, chatId);
  if (!targetRow) throw new Error("Message not found in chat");

  const messagesToCopy = db
    .query<ChatMessageRow, [string, number]>(
      `SELECT ${MESSAGE_SELECT_COLUMNS} FROM messages WHERE chat_id = ? AND position <= ? ORDER BY position ASC`,
    )
    .all(chatId, targetRow.position);

  const attachmentRows = db
    .query<
      {
        id: string;
        messageId: string;
        mimeType: string;
        filePath: string;
        fileName: string;
        virBudget: number | null;
        createdAt: number;
        textTruncated: number;
      },
      [string, number]
    >(
      "SELECT a.id, a.message_id as messageId, a.mime_type as mimeType, a.file_path as filePath, a.file_name as fileName, a.vir_budget as virBudget, a.created_at as createdAt, a.text_truncated as textTruncated FROM attachments a JOIN messages m ON a.message_id = m.id WHERE m.chat_id = ? AND m.position <= ?",
    )
    .all(chatId, targetRow.position);

  const attachmentsByMessage = new Map<string, Attachment[]>();
  for (const row of attachmentRows) {
    let list = attachmentsByMessage.get(row.messageId);
    if (!list) {
      list = [];
      attachmentsByMessage.set(row.messageId, list);
    }
    list.push({
      id: row.id,
      messageId: row.messageId,
      mimeType: row.mimeType,
      filePath: row.filePath,
      fileName: row.fileName,
      virBudget: row.virBudget ?? undefined,
      createdAt: row.createdAt,
      ...(row.textTruncated ? { textTruncated: true } : {}),
    });
  }

  const newChatId = Bun.randomUUIDv7();
  const now = Date.now();
  const appDataDir = getAppDataDir();

  const insertChat = db.query(
    "INSERT INTO chats (id, name, created_at, updated_at, parent_id, is_branch, model_path, system_preset_id, inference_preset_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
  );

  const insertMsg = db.query(
    `INSERT INTO messages (id, chat_id, role, content, raw_content, thinking_content, position, created_at, tool_call_id, tool_calls_json, metrics_json, swipes_json, active_swipe_index)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
  );

  const insertAttachment = db.query(
    "INSERT INTO attachments (id, message_id, mime_type, file_path, file_name, vir_budget, created_at, text_truncated) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
  );

  const fileOperations: BranchAttachmentCopy[] = [];
  const seenNewPaths = new Set<string>();
  let lastNewMsgId = "";

  const runTransaction = db.transaction(() => {
    insertChat.run(
      newChatId,
      `Branch: ${chatRow.name}`,
      now,
      now,
      chatId,
      1,
      chatRow.modelPath || null,
      chatRow.systemPresetId || null,
      chatRow.inferencePresetId || null,
    );

    for (const msg of messagesToCopy) {
      const newMsgId = Bun.randomUUIDv7();
      lastNewMsgId = newMsgId;
      insertMsg.run(
        newMsgId,
        newChatId,
        msg.role,
        msg.content,
        msg.rawContent,
        msg.thinkingContent || null,
        msg.position,
        msg.createdAt,
        msg.toolCallId || null,
        normalizeToolCallsJson(msg.toolCallsJson, "branch copy") || null,
        msg.metricsJson ?? null,
        msg.swipesJson ?? null,
        msg.activeSwipeIndex ?? 0,
      );

      const attachments = attachmentsByMessage.get(msg.id);
      if (!attachments || attachments.length === 0) continue;
      const copiedNames = allocateCopiedAttachmentNames(attachments);

      for (const att of attachments) {
        const safeName =
          copiedNames.get(att.id) ||
          `${Bun.randomUUIDv7()}${path.extname(sanitizeFileName(att.fileName))}`;
        const newAppDir = path.join(appDataDir, "attachments", newChatId, newMsgId);
        const newFilePath = path.join(newAppDir, safeName);
        const oldFilePath = resolveAttachmentPath(att.filePath);
        if (!oldFilePath) {
          logError("[chatRepo] Invalid attachment path for branch copy", {
            chatId,
            messageId: msg.id,
            attachmentPath: att.filePath,
          });
          throw new Error(`Invalid attachment path for branch copy: ${att.filePath}`);
        }
        pushUniqueCopy(fileOperations, seenNewPaths, {
          oldPath: oldFilePath,
          newPath: newFilePath,
        });
        if (att.mimeType.startsWith("video/")) {
          for (const sidecar of videoAudioSidecarCopyPlan(oldFilePath, newFilePath)) {
            pushUniqueCopy(fileOperations, seenNewPaths, { ...sidecar, optional: true });
          }
        }

        const relPath = path.relative(appDataDir, newFilePath).split(path.sep).join("/");

        insertAttachment.run(
          Bun.randomUUIDv7(),
          newMsgId,
          att.mimeType,
          relPath,
          att.fileName,
          att.virBudget || null,
          att.createdAt,
          att.textTruncated ? 1 : 0,
        );
      }
    }
  });

  runTransaction();

  try {
    const createdDirs = new Set<string>();
    for (const op of fileOperations) {
      const dir = path.dirname(op.newPath);
      if (!createdDirs.has(dir)) {
        await fs.mkdir(dir, { recursive: true });
        createdDirs.add(dir);
      }
      if (op.optional) {
        try {
          if (!(await Bun.file(op.oldPath).exists())) continue;
        } catch {
          continue;
        }
      }
      try {
        try {
          await fs.link(op.oldPath, op.newPath);
        } catch (_e) {
          await fs.copyFile(op.oldPath, op.newPath);
        }
      } catch (copyErr) {
        if (op.optional) {
          logWarn("[chatRepo] Failed to copy optional video audio sidecar during branch", {
            oldPath: op.oldPath,
            newPath: op.newPath,
            error: copyErr instanceof Error ? copyErr.message : String(copyErr),
          });
          continue;
        }
        throw copyErr;
      }
    }
  } catch (err) {
    try {
      await deleteChat(newChatId);
    } catch (cleanupErr) {
      logError("Failed to clean up partially created branch after attachment failure:", cleanupErr);
    }
    throw new Error(
      `Branch creation failed while copying attachments: ${err instanceof Error ? err.message : String(err)}`,
    );
  }

  return { id: newChatId, lastMessageId: lastNewMsgId };
}

/**
 * Creates a new chat branch starting from a specific message.
 *
 * @param chatId - The original chat ID.
 * @param messageId - Inclusive branch-point message ID.
 * @returns The ID of the newly created branch chat.
 */
export async function createBranch(chatId: string, messageId: string): Promise<string> {
  const { id } = await createBranchDetailed(chatId, messageId);
  return id;
}

/**
 * Exports a chat session to a portable format.
 *
 * @param chatId - The chat ID to export.
 * @param format - Export format: "json" (full object) or "markdown" (formatted text).
 * @returns The stringified representation of the chat.
 */
/**
 * Opens a JSON export that encodes one attachment at a time.
 *
 * @param chatId - Chat to export.
 * @returns A UTF-8 stream of pretty-printed chat JSON, or `null` when the chat is missing.
 */
export async function openChatJsonExport(
  chatId: string,
): Promise<ReadableStream<Uint8Array> | null> {
  const chat = await getChat(chatId);
  if (!chat) return null;
  const messages = chat.messages ?? [];
  const shell = { ...chat, messages: [] as ChatMessage[] };
  const skeleton = JSON.stringify(shell, null, 2);
  const token = '  "messages": []';
  const tokenAt = skeleton.lastIndexOf(token);
  const encoder = new TextEncoder();
  let phase: "header" | "messages" | "done" = "header";
  let messageIndex = 0;
  let emittedMessages = 0;
  return new ReadableStream({
    async pull(controller) {
      if (phase === "done") {
        controller.close();
        return;
      }
      if (tokenAt < 0) {
        phase = "done";
        controller.enqueue(encoder.encode(JSON.stringify(chat, null, 2)));
        controller.close();
        return;
      }
      if (phase === "header") {
        phase = "messages";
        controller.enqueue(encoder.encode(`${skeleton.slice(0, tokenAt)}  "messages": [`));
        return;
      }
      while (messageIndex < messages.length) {
        const message = messages[messageIndex];
        messageIndex += 1;
        if (!message) continue;
        const exported = await messageForExport(message);
        const block = JSON.stringify(exported, null, 2)
          .split("\n")
          .map((line) => (line.length === 0 ? line : `    ${line}`))
          .join("\n");
        const prefix = emittedMessages === 0 ? "\n" : ",\n";
        emittedMessages += 1;
        controller.enqueue(encoder.encode(`${prefix}${block}`));
        return;
      }
      phase = "done";
      controller.enqueue(encoder.encode(`\n  ]${skeleton.slice(tokenAt + token.length)}`));
      controller.close();
    },
  });
}

/** Observes each attachment file read during export. Tests use this to prove reads do not overlap. */
let exportAttachmentReadObserver: {
  enter: (filePath: string) => void;
  leave: (filePath: string) => void;
} | null = null;

/**
 * Records when an export reads an attachment file.
 *
 * @param observer - Enter and leave callbacks around the file read, or `null` to stop recording.
 * @returns No return value.
 * @internal
 */
export function __setExportAttachmentReadObserver(
  observer: { enter: (filePath: string) => void; leave: (filePath: string) => void } | null,
): void {
  exportAttachmentReadObserver = observer;
}

/**
 * Copies one message and base64-encodes its attachments one file at a time.
 *
 * @param message - Stored message whose files should be embedded.
 * @returns A message object safe to JSON-encode and then discard.
 */
async function messageForExport(message: ChatMessage): Promise<ChatMessage> {
  const attachments = message.attachments ?? [];
  if (attachments.length === 0) return message;
  const encoded = [];
  for (const att of attachments) {
    const fp = resolveAttachmentPath(att.filePath);
    if (!fp) continue;
    let base64Data = "";
    exportAttachmentReadObserver?.enter(fp);
    try {
      base64Data = bytesToBase64(await Bun.file(fp).bytes());
    } catch (error) {
      logWarn("[chatRepo] Missing attachment file during export, omitting from archive", {
        filePath: att.filePath,
        messageId: message.id,
        attachmentId: att.id,
        error: error instanceof Error ? error.message : String(error),
      });
      continue;
    } finally {
      exportAttachmentReadObserver?.leave(fp);
    }
    if (!base64Data) {
      logWarn("[chatRepo] Empty attachment file during export, omitting from archive", {
        filePath: att.filePath,
        messageId: message.id,
        attachmentId: att.id,
      });
      continue;
    }
    encoded.push({
      id: att.id,
      messageId: message.id,
      fileName: att.fileName,
      mimeType: att.mimeType,
      filePath: att.filePath,
      createdAt: att.createdAt,
      virBudget: att.virBudget ?? undefined,
      ...(att.textTruncated ? { textTruncated: true as const } : {}),
      base64Data,
    });
  }
  return { ...message, attachments: encoded };
}

/**
 * Exports one chat as a single string in the requested format.
 *
 * JSON comes from the same streaming writer the router serves, collected into one string.
 * Markdown writes the chat name, then each message under its role heading, with any thinking
 * content quoted above the reply.
 *
 * @param chatId - Chat to export.
 * @param format - `"json"` for the import-compatible document, or `"markdown"` for a readable transcript.
 * @returns The exported document text.
 * @throws {Error} If the chat does not exist.
 */
export async function exportChat(chatId: string, format: "json" | "markdown"): Promise<string> {
  if (format === "json") {
    const stream = await openChatJsonExport(chatId);
    if (!stream) throw new Error("Chat not found");
    return await new Response(stream).text();
  }

  const chat = await getChat(chatId);
  if (!chat) throw new Error("Chat not found");

  // markdown
  let md = `# ${chat.name}\n\n`;
  if (chat.messages) {
    for (const m of chat.messages) {
      md += `### ${m.role.toUpperCase()}\n\n`;

      if (m.thinkingContent) {
        md += `> **Thinking**\n> \n> ${m.thinkingContent.split("\n").join("\n> ")}\n\n`;
      }

      md += `${m.content}\n\n`;

      if (m.attachments && m.attachments.length > 0) {
        md += `*Attachments:* ${m.attachments.map((a) => `\`${a.fileName}\``).join(", ")}\n\n`;
      }

      if (m.toolCallsJson) {
        md += `*Tool Calls:*\n\n\`\`\`json\n${m.toolCallsJson}\n\`\`\`\n\n`;
      }

      md += `---\n\n`;
    }
  }
  return md;
}

/**
 * Imports a chat session from a JSON string.
 *
 * @param jsonContent - The stringified JSON chat data.
 * @returns The ID of the newly created chat.
 */
export async function importChat(jsonContent: string): Promise<string> {
  const MAX_IMPORT_JSON_CHARS = 50 * 1024 * 1024;
  const MAX_ATTACHMENT_SIZE_BYTES = 10 * 1024 * 1024;
  if (jsonContent.length > MAX_IMPORT_JSON_CHARS) {
    throw new Error("Import payload exceeds 50MB.");
  }

  const db = getDb();
  let parsed: unknown;
  try {
    parsed = JSON.parse(jsonContent);
  } catch (err) {
    logError("[chatRepo] Failed to parse imported chat JSON", {
      error: err instanceof Error ? err.message : String(err),
      snippet: jsonContent.slice(0, 160),
    });
    throw new Error("Invalid JSON file");
  }

  assertImportPayload(parsed);

  const newChatId = Bun.randomUUIDv7();
  const now = Date.now();

  const insertChat = db.query(
    "INSERT INTO chats (id, name, created_at, updated_at, model_path, system_preset_id, inference_preset_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
  );
  const insertMsg = db.query(
    `INSERT INTO messages (id, chat_id, role, content, raw_content, thinking_content, position, created_at, tool_call_id, tool_calls_json, metrics_json, swipes_json, active_swipe_index)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
  );
  const insertAttachment = db.query(
    "INSERT INTO attachments (id, message_id, mime_type, file_path, file_name, vir_budget, created_at, text_truncated) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
  );

  // Pre-decode and validate all attachments BEFORE opening the SQLite write transaction.
  const preparedMessages: {
    newMsgId: string;
    role: string;
    content: string;
    rawContent: string;
    thinkingContent: string | null;
    position: number;
    createdAt: number;
    toolCallId: string | null;
    toolCallsJson: string | null;
    metricsJson: string | null;
    swipesJson: string | null;
    activeSwipeIndex: number;
  }[] = [];
  const fileWrites: {
    filePath: string;
    bytes: Uint8Array;
    attId: string;
    newMsgId: string;
    mimeType: string;
    relPath: string;
    fileName: string;
    virBudget: number | null;
    textTruncated: boolean;
  }[] = [];

  if (Array.isArray(parsed.messages)) {
    for (let i = 0; i < parsed.messages.length; i++) {
      const msg = parsed.messages[i];
      if (!msg) continue;
      const newMsgId = Bun.randomUUIDv7();
      const validSwipes = Array.isArray(msg.swipes) ? validateMessageSwipes(msg.swipes) : undefined;
      const validActiveIndex =
        validSwipes &&
        typeof msg.activeSwipeIndex === "number" &&
        Number.isInteger(msg.activeSwipeIndex)
          ? Math.max(0, Math.min(msg.activeSwipeIndex, validSwipes.length - 1))
          : 0;
      preparedMessages.push({
        newMsgId,
        role: msg.role,
        content: msg.content,
        rawContent: msg.rawContent || msg.content,
        thinkingContent: msg.thinkingContent || null,
        position: i,
        createdAt: msg.createdAt || now,
        toolCallId: msg.toolCallId || null,
        toolCallsJson: normalizeToolCallsJson(msg.toolCallsJson, "chat import") || null,
        metricsJson: msg.metrics ? JSON.stringify(msg.metrics) : null,
        swipesJson: validSwipes ? JSON.stringify(validSwipes) : null,
        activeSwipeIndex: validActiveIndex,
      });

      if (Array.isArray(msg.attachments)) {
        const importable = msg.attachments
          .filter((att) => att.base64Data)
          .map((att) => ({
            id: att.id || Bun.randomUUIDv7(),
            mimeType: att.mimeType,
            filePath: att.filePath || att.fileName || "file",
            fileName: att.fileName || "file",
            base64Data: att.base64Data as string,
            virBudget: att.virBudget,
            textTruncated: att.textTruncated === true,
          }));
        const copiedNames = allocateCopiedAttachmentNames(importable);
        for (const att of importable) {
          const decoded = base64ToBytes(att.base64Data);
          if (
            decoded.byteLength > MAX_ATTACHMENT_SIZE_BYTES &&
            !isExtractedVideoAudioAttachment(att)
          ) {
            throw new Error(
              `Imported attachment ${att.fileName || "unnamed"} exceeds the 10MB limit.`,
            );
          }
          const attId = Bun.randomUUIDv7();
          const safeName =
            copiedNames.get(att.id) ||
            `${Bun.randomUUIDv7()}${path.extname(sanitizeFileName(att.fileName))}`;
          const appData = resolveAppDataPath("attachments", newChatId, newMsgId);

          const filePath = path.join(appData, safeName);
          const relPath = path.relative(getAppDataDir(), filePath).split(path.sep).join("/");

          fileWrites.push({
            filePath,
            bytes: decoded,
            attId,
            newMsgId,
            mimeType: att.mimeType,
            relPath,
            fileName: att.fileName,
            virBudget: att.virBudget || null,
            textTruncated: att.textTruncated,
          });
        }
      }
    }
  }

  const runTransaction = db.transaction(() => {
    insertChat.run(
      newChatId,
      `Imported: ${parsed.name || "Chat"}`,
      now,
      now,
      parsed.modelPath || null,
      parsed.systemPresetId || null,
      parsed.inferencePresetId || null,
    );

    for (const msg of preparedMessages) {
      insertMsg.run(
        msg.newMsgId,
        newChatId,
        msg.role,
        msg.content,
        msg.rawContent,
        msg.thinkingContent,
        msg.position,
        msg.createdAt,
        msg.toolCallId,
        msg.toolCallsJson,
        msg.metricsJson,
        msg.swipesJson,
        msg.activeSwipeIndex,
      );
    }
  });

  const releaseCleanupGuard = protectChatFromCleanup(newChatId);
  try {
    runTransaction();

    // M3 fix: Execute file writes outside transaction, then batch-insert attachment records
    // only for files that were successfully written. Log failures instead of swallowing.
    const writtenAttachments: typeof fileWrites = [];
    for (const fw of fileWrites) {
      try {
        await Bun.write(fw.filePath, fw.bytes);
        writtenAttachments.push(fw);
      } catch (err) {
        logWarn("[chatRepo] Failed to write imported attachment file, skipping DB record", {
          filePath: fw.filePath,
          fileName: fw.fileName,
          error: err instanceof Error ? err.message : String(err),
        });
      }
    }
    if (writtenAttachments.length > 0) {
      db.transaction(() => {
        for (const fw of writtenAttachments) {
          insertAttachment.run(
            fw.attId,
            fw.newMsgId,
            fw.mimeType,
            fw.relPath,
            fw.fileName,
            fw.virBudget,
            now,
            fw.textTruncated ? 1 : 0,
          );
        }
      })();
    }
  } finally {
    releaseCleanupGuard();
  }

  return newChatId;
}
