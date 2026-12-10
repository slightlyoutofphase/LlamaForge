/**
 * @packageDocumentation
 * Exact multimodal token counting via llama-server's `POST /v1/chat/completions/input_tokens`,
 * with per-attachment SQLite caching (`vir_budget` / `vir_key`).
 *
 * Asking llama-server directly eliminates architecture-specific GGUF header guessing and
 * `ffprobe` budget approximations across Gemma 4, Qwen-VL, LFM3, and all other `libmtmd`
 * projectors. Caching each attachment's exact media-token delta lets overflow binary search
 * stay fast (~1 ms text-only `/input_tokens` calls) without re-decoding videos every turn.
 */

import { clampVideoFps, DEFAULT_VIDEO_FPS } from "../shared/defaults";
import { isExtractedVideoAudioAttachment } from "../shared/extractedAudio";
import {
  DEFAULT_IMAGE_MAX_TOKENS,
  DEFAULT_IMAGE_MIN_TOKENS,
  resolveImageMinTokens,
} from "../shared/imageTokens";
import type { Attachment, ChatMessage, ModelLoadConfig } from "../shared/types";
import { logDebug } from "./logger";
import { buildAttachmentMediaParts, type ChatContentPart } from "./multimodal";
import { getDb } from "./persistence/db";
import type {
  ChatCompletionMessage,
  PromptResponseFormat,
  PromptThinkingConfig,
  PromptTool,
} from "./promptPayload";

/** Cache key version prefix so legacy formula-estimated `vir_budget` rows re-measure cleanly. */
const VIR_CACHE_VERSION = "input_tokens_v1";

/** Default HTTP timeout for lightweight text-only `/v1/chat/completions/input_tokens` calls. */
const DEFAULT_INPUT_TOKENS_TIMEOUT_MS = 15_000;

/** Longer HTTP timeout for first-time video decoding inside `/v1/chat/completions/input_tokens`. */
const MEDIA_INPUT_TOKENS_TIMEOUT_MS = 120_000;

/**
 * Model and sampling parameters that govern how many encoder tokens llama-server
 * assigns to an outgoing media attachment.
 */
export interface MediaBudgetFactors {
  /** Running llama-server port used to query `/v1/chat/completions/input_tokens`. */
  port: number;
  /** Absolute primary GGUF path, or an empty string when unavailable. */
  modelPath: string;
  /** Millisecond mtime of the primary GGUF file, or `0` when unavailable. */
  modelMtime: number;
  /** Absolute mmproj path, or an empty string when no projector is loaded. */
  mmprojPath: string;
  /** Millisecond mtime of that projector file, or `0` when there is none. */
  mmprojMtime: number;
  /** Running `--image-min-tokens`. */
  imageMinTokens: number;
  /** Running `--image-max-tokens`. */
  imageMaxTokens: number;
  /** Running `--video-fps`. */
  videoFps: number;
  /** Loaded GGUF `general.architecture`, compared case-insensitively. */
  architecture: string | undefined;
  /** Whether the loaded model accepts image or video input. */
  hasVisionEncoder: boolean;
  /** Whether the loaded model accepts audio input. */
  hasAudioEncoder: boolean;
  /** Whether extracted video soundtracks are enabled for this request. Defaults to `true`. */
  includeVideoAudio?: boolean | undefined;
  /** Thinking template kwargs matching the active completion request. */
  chatTemplateKwargs?: PromptThinkingConfig["chat_template_kwargs"] | undefined;
}

/**
 * Outcome of querying llama-server's `POST /v1/chat/completions/input_tokens`.
 */
export type ChatInputTokenCountResult =
  | {
      /** Indicates llama-server implements `/v1/chat/completions/input_tokens`. */
      supported: true;
      /** Exact token count reported by llama-server. */
      tokens: number;
    }
  | {
      /** Indicates the server returned 404/405/501 and callers should use the fallback path. */
      supported: false;
    };

/**
 * Thrown when a media budget cannot be measured for an attachment that will be sent.
 */
export class MediaBudgetError extends Error {
  /**
   * @param message - Why the budget could not be computed.
   */
  constructor(message: string) {
    super(message);
    this.name = "MediaBudgetError";
  }
}

/**
 * Cached single-turn baseline count (`[{ role: "user", content: [{ type: "text", text: "x" }] }]`)
 * keyed by port and chat-template kwargs so measuring attachments only calls `/input_tokens` once
 * per uncached attachment.
 */
const baselineTokenCache = new Map<string, number>();

/**
 * Clears cached single-turn baseline token counts (called when tokenizer epoch resets).
 *
 * @returns No return value.
 */
export function resetMediaBaselineCache(): void {
  baselineTokenCache.clear();
}

/**
 * Combines an optional caller abort signal with a wall-clock timeout signal.
 *
 * @param timeoutMs - Maximum wait time in milliseconds.
 * @param abortSignal - Optional external cancellation signal.
 * @returns Combined {@link AbortSignal}.
 */
function buildRequestSignal(timeoutMs: number, abortSignal?: AbortSignal): AbortSignal {
  const timeoutSignal = AbortSignal.timeout(timeoutMs);
  return abortSignal ? AbortSignal.any([abortSignal, timeoutSignal]) : timeoutSignal;
}

/**
 * Calls llama-server's native `POST /v1/chat/completions/input_tokens` endpoint to obtain
 * an exact token count (including multimodal `libmtmd` tokens when media parts are present).
 *
 * Returns `{ supported: false }` when an older server responds with HTTP 404, 405, or 501 so
 * callers can gracefully fall back without breaking compatibility.
 *
 * @param args - Target port, chat messages, optional tools/schema/kwargs, timeout, and abort signal.
 * @returns Exact token count or `{ supported: false }`.
 * @throws {MediaBudgetError} When llama-server fails with a non-404/405/501 error or invalid payload.
 */
export async function countChatInputTokens(args: {
  port: number;
  messages: readonly ChatCompletionMessage[];
  tools?: PromptTool[] | undefined;
  responseFormat?: PromptResponseFormat | undefined;
  chatTemplateKwargs?: PromptThinkingConfig["chat_template_kwargs"] | undefined;
  /** Optional pre-serialized JSON payload matching `{ messages, tools, response_format, chat_template_kwargs }`. */
  serializedBody?: string | undefined;
  timeoutMs?: number | undefined;
  abortSignal?: AbortSignal | undefined;
}): Promise<ChatInputTokenCountResult> {
  if (!Number.isInteger(args.port) || args.port <= 0) {
    throw new MediaBudgetError("Cannot count input tokens without a loaded model.");
  }

  const serializedBody =
    args.serializedBody ??
    JSON.stringify({
      messages: args.messages,
      ...(args.tools && args.tools.length > 0 ? { tools: args.tools } : {}),
      ...(args.responseFormat ? { response_format: args.responseFormat } : {}),
      ...(args.chatTemplateKwargs ? { chat_template_kwargs: args.chatTemplateKwargs } : {}),
    });

  let res: Response;
  try {
    res = await fetch(`http://127.0.0.1:${args.port}/v1/chat/completions/input_tokens`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: buildRequestSignal(
        args.timeoutMs ?? DEFAULT_INPUT_TOKENS_TIMEOUT_MS,
        args.abortSignal,
      ),
      body: serializedBody,
    });
  } catch (err: unknown) {
    if (err instanceof Error && err.name === "AbortError") {
      throw err;
    }
    throw new MediaBudgetError(err instanceof Error ? err.message : "input_tokens request failed.");
  }

  if (res.status === 404 || res.status === 405 || res.status === 501) {
    return { supported: false };
  }

  if (!res.ok) {
    const errText = await res.text().catch(() => "");
    throw new MediaBudgetError(
      `input_tokens failed with HTTP ${res.status}${errText ? `: ${errText}` : ""}.`,
    );
  }

  let parsed: unknown;
  try {
    parsed = await res.json();
  } catch {
    throw new MediaBudgetError("input_tokens returned invalid JSON.");
  }

  const inputTokens =
    parsed && typeof parsed === "object"
      ? (parsed as { input_tokens?: unknown }).input_tokens
      : undefined;
  if (typeof inputTokens !== "number" || !Number.isFinite(inputTokens) || inputTokens < 0) {
    throw new MediaBudgetError("input_tokens did not return a valid input_tokens count.");
  }

  return { supported: true, tokens: Math.floor(inputTokens) };
}

/**
 * Builds the cache key stored beside `virBudget` in SQLite.
 *
 * A later send reuses the cached exact integer only when model, projector,
 * sampling flags, architecture, and video-delivery mode are all unchanged.
 *
 * @param factors - Running model, projector, and media sampling configuration.
 * @returns Stable cache key text.
 */
export function virBudgetCacheKey(factors: MediaBudgetFactors): string {
  return [
    VIR_CACHE_VERSION,
    factors.modelPath,
    String(factors.modelMtime),
    factors.mmprojPath,
    String(factors.mmprojMtime),
    String(factors.imageMinTokens),
    String(factors.imageMaxTokens),
    String(factors.videoFps),
    (factors.architecture ?? "").toLowerCase(),
    "native-video",
  ].join("\0");
}

/**
 * Reads a file's truncated millisecond mtime using Bun's native file API, returning `0` on error.
 *
 * @param filePath - Absolute file path, or empty string.
 * @returns Integer mtime in milliseconds, or `0`.
 */
async function readFileMtimeMs(filePath: string): Promise<number> {
  if (!filePath) return 0;
  try {
    const stat = await Bun.file(filePath).stat();
    return Math.trunc(stat.mtimeMs);
  } catch {
    return 0;
  }
}

/**
 * Builds the budget factors for the model that is currently running on `port`.
 *
 * @param port - Active llama-server HTTP port.
 * @param config - Running load configuration.
 * @param architecture - GGUF architecture of the text model.
 * @param capabilities - Encoder flags, extracted-audio toggle, and thinking kwargs.
 * @returns Factors used to measure and cache `virBudget`.
 */
export async function budgetFactorsForLoadedModel(
  port: number,
  config: ModelLoadConfig | null | undefined,
  architecture: string | undefined,
  capabilities: {
    hasVisionEncoder?: boolean | undefined;
    hasAudioEncoder?: boolean | undefined;
    includeVideoAudio?: boolean | undefined;
    chatTemplateKwargs?: PromptThinkingConfig["chat_template_kwargs"] | undefined;
  },
): Promise<MediaBudgetFactors> {
  const modelPath = config?.modelPath ?? "";
  const mmprojPath = config?.mmProjPath ?? "";
  const [modelMtime, mmprojMtime] = await Promise.all([
    readFileMtimeMs(modelPath),
    readFileMtimeMs(mmprojPath),
  ]);
  const imageMaxTokens =
    config?.imageMaxTokens !== undefined ? config.imageMaxTokens : DEFAULT_IMAGE_MAX_TOKENS;
  const imageMinTokens =
    config?.imageMaxTokens !== undefined
      ? resolveImageMinTokens(config.imageMaxTokens, config.imageMinTokens)
      : Math.max(1, Math.min(DEFAULT_IMAGE_MIN_TOKENS, Math.ceil(imageMaxTokens)));

  return {
    port,
    modelPath,
    modelMtime,
    mmprojPath,
    mmprojMtime,
    imageMinTokens,
    imageMaxTokens: Math.max(imageMinTokens, Math.ceil(imageMaxTokens)),
    videoFps: clampVideoFps(config?.videoFps ?? DEFAULT_VIDEO_FPS),
    architecture,
    hasVisionEncoder: capabilities.hasVisionEncoder !== false,
    hasAudioEncoder: capabilities.hasAudioEncoder !== false,
    includeVideoAudio: capabilities.includeVideoAudio,
    ...(capabilities.chatTemplateKwargs
      ? { chatTemplateKwargs: capabilities.chatTemplateKwargs }
      : {}),
  };
}

/**
 * Reports whether this attachment will be placed in the outgoing completion body.
 *
 * @param attachment - Attachment on the outgoing message.
 * @param factors - Encoder flags for the loaded model.
 * @returns `true` when the attachment contributes a `virBudget`.
 */
function attachmentWillBeSent(attachment: Attachment, factors: MediaBudgetFactors): boolean {
  if (isExtractedVideoAudioAttachment(attachment)) {
    return factors.hasAudioEncoder && factors.includeVideoAudio !== false;
  }
  if (attachment.mimeType.startsWith("image/")) return factors.hasVisionEncoder;
  if (attachment.mimeType.startsWith("video/")) return factors.hasVisionEncoder;
  if (attachment.mimeType.startsWith("audio/")) return factors.hasAudioEncoder;
  return false;
}

/**
 * Conservative fallback token estimate used only when talking to an older llama-server
 * build that does not implement `POST /v1/chat/completions/input_tokens` (HTTP 404/405/501).
 *
 * @param attachment - Media attachment being sent.
 * @param factors - Loaded model image-token bounds.
 * @returns Conservative positive integer estimate.
 */
function legacyFallbackMediaBudget(attachment: Attachment, factors: MediaBudgetFactors): number {
  if (attachment.mimeType.startsWith("image/")) return factors.imageMaxTokens;
  if (attachment.mimeType.startsWith("audio/")) return 512;
  if (attachment.mimeType.startsWith("video/")) return factors.imageMaxTokens * 4;
  return 0;
}

/**
 * Measures the exact token delta contributed by one media attachment (media wrapper tokens
 * plus `libmtmd` encoder tokens) by querying `POST /v1/chat/completions/input_tokens`.
 *
 * Uses a single non-empty placeholder text part `"x"` in both the baseline and media calls so
 * strict Jinja templates that forbid empty user turns render cleanly and both calls traverse
 * the exact same array-content branch.
 *
 * @param attachment - Image, audio, or video attachment that will be sent.
 * @param factors - Running server port, capabilities, and cache factors.
 * @param abortSignal - Optional cancellation signal.
 * @returns Exact integer `virBudget` for this attachment.
 */
async function measureAttachmentBudget(
  attachment: Attachment,
  factors: MediaBudgetFactors,
  abortSignal?: AbortSignal,
): Promise<number> {
  const mediaParts: ChatContentPart[] = await buildAttachmentMediaParts(attachment, {
    hasVisionEncoder: factors.hasVisionEncoder,
    hasAudioEncoder: factors.hasAudioEncoder,
    includeVideoAudio: factors.includeVideoAudio,
  });
  if (mediaParts.length === 0) return 0;

  const placeholderText: ChatContentPart = { type: "text", text: "x" };
  const baselineKey = `${factors.port}\0${JSON.stringify(factors.chatTemplateKwargs ?? null)}`;
  let baseline = baselineTokenCache.get(baselineKey);

  if (baseline === undefined) {
    const baseResult = await countChatInputTokens({
      port: factors.port,
      messages: [{ role: "user", content: [placeholderText] }],
      chatTemplateKwargs: factors.chatTemplateKwargs,
      timeoutMs: DEFAULT_INPUT_TOKENS_TIMEOUT_MS,
      abortSignal,
    });
    if (!baseResult.supported) {
      logDebug(
        "llama-server does not support /v1/chat/completions/input_tokens; using fallback media budget",
      );
      return legacyFallbackMediaBudget(attachment, factors);
    }
    baseline = baseResult.tokens;
    baselineTokenCache.set(baselineKey, baseline);
  }

  const withMediaResult = await countChatInputTokens({
    port: factors.port,
    messages: [{ role: "user", content: [...mediaParts, placeholderText] }],
    chatTemplateKwargs: factors.chatTemplateKwargs,
    timeoutMs: MEDIA_INPUT_TOKENS_TIMEOUT_MS,
    abortSignal,
  });
  if (!withMediaResult.supported) {
    return legacyFallbackMediaBudget(attachment, factors);
  }
  return Math.max(0, withMediaResult.tokens - baseline);
}

/**
 * Reads a stored budget when the model, projector, and media flags are unchanged.
 *
 * @param attachmentId - Attachment row id.
 * @param cacheKey - Key from {@link virBudgetCacheKey}.
 * @returns The stored integer, or `null` when it must be recomputed.
 */
function readCachedVirBudget(attachmentId: string, cacheKey: string): number | null {
  try {
    const row = getDb()
      .query<{ vir_budget: number | null; vir_key: string | null }, [string]>(
        "SELECT vir_budget, vir_key FROM attachments WHERE id = ?",
      )
      .get(attachmentId);
    if (!row || row.vir_key !== cacheKey || !Number.isInteger(row.vir_budget)) return null;
    return row.vir_budget;
  } catch {
    return null;
  }
}

/**
 * Writes a measured budget and cache key onto the attachment row when the row exists.
 *
 * @param attachmentId - Attachment row id.
 * @param budget - Exact integer token delta.
 * @param cacheKey - Key that produced `budget`.
 * @returns No return value.
 */
function writeVirBudget(attachmentId: string, budget: number, cacheKey: string): void {
  try {
    getDb()
      .query("UPDATE attachments SET vir_budget = ?, vir_key = ? WHERE id = ?")
      .run(budget, cacheKey, attachmentId);
  } catch (err: unknown) {
    logDebug("Could not persist attachment virBudget", {
      attachmentId,
      message: err instanceof Error ? err.message : String(err),
    });
  }
}

/**
 * Assigns exact `virBudget` token counts on every outgoing image, audio, and video attachment.
 *
 * Unsent attachments are zeroed so stale budgets never inflate prompt counts. Cached rows
 * whose {@link virBudgetCacheKey} matches are reused immediately; uncached attachments are
 * measured once via llama-server's `/v1/chat/completions/input_tokens` and persisted.
 *
 * @param messages - Transcript that is about to be serialized.
 * @param factors - Running model, projector, and sampling configuration.
 * @param abortSignal - Optional cancellation signal checked before each measurement.
 * @returns No return value.
 */
export async function assignOutgoingVirBudgets(
  messages: readonly ChatMessage[],
  factors: MediaBudgetFactors,
  abortSignal?: AbortSignal,
): Promise<void> {
  const cacheKey = virBudgetCacheKey(factors);
  for (const message of messages) {
    for (const attachment of message.attachments ?? []) {
      if (abortSignal?.aborted) return;
      if (!attachmentWillBeSent(attachment, factors)) {
        attachment.virBudget = 0;
        continue;
      }
      if (attachment.virKey === cacheKey && Number.isInteger(attachment.virBudget)) {
        continue;
      }
      const cached = readCachedVirBudget(attachment.id, cacheKey);
      if (cached !== null) {
        attachment.virBudget = cached;
        attachment.virKey = cacheKey;
        continue;
      }
      const budget = await measureAttachmentBudget(attachment, factors, abortSignal);
      attachment.virBudget = budget;
      attachment.virKey = cacheKey;
      writeVirBudget(attachment.id, budget, cacheKey);
    }
  }
}

/**
 * Sums stored media token deltas for one outgoing message.
 *
 * @param message - Message whose sent attachments already have `virBudget`.
 * @returns Non-negative integer.
 */
export function sumMessageVirBudget(message: ChatMessage): number {
  let total = 0;
  for (const attachment of message.attachments ?? []) {
    if (Number.isInteger(attachment.virBudget) && (attachment.virBudget ?? 0) > 0) {
      total += attachment.virBudget ?? 0;
    }
  }
  return total;
}
