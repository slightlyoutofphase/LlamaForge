/**
 * @packageDocumentation
 * Strategies for handling context window overflow by truncating or sliding message history.
 */

import type { ChatMessage } from "../shared/types";
import { parseToolCallsJson } from "../shared/toolCalls";
import type {
  ChatCompletionMessage,
  PromptResponseFormat,
  PromptThinkingConfig,
  PromptTool,
} from "./promptPayload";
import {
  countChatInputTokens,
  MediaBudgetError,
  resetMediaBaselineCache,
  sumMessageVirBudget,
} from "./mediaBudget";

const tokenCountCache = new Map<string, number>();
/** Increments whenever the loaded tokenizer may have changed. */
let tokenizerEpoch = 0;

/**
 * Returns the current tokenizer generation.
 *
 * The count increases when a model finishes loading and when llama-server exits,
 * so cached token counts from a previous model are not reused.
 *
 * @returns Monotonic epoch for the active tokenizer.
 */
export function getTokenizerEpoch(): number {
  return tokenizerEpoch;
}

/**
 * Drops cached token counts and advances {@link getTokenizerEpoch}.
 *
 * Call this after a model becomes ready and after llama-server exits. The port
 * stays in each cache key; this reset is what makes a reused port safe.
 *
 * @returns No return value.
 */
export function resetTokenCountCache(): void {
  tokenCountCache.clear();
  resetMediaBaselineCache();
  tokenizerEpoch += 1;
}

const DEFAULT_CTX_SIZE = 4096;
const DEFAULT_RESERVED_TOKENS = 512;
const MIN_RESERVED_TOKENS = 128;

/**
 * Already-built completion fields used to count tokens without rebuilding media.
 */
export interface TokenEstimationOptions {
  /** API messages aligned with the chat messages being counted. */
  apiMessages?: readonly ChatCompletionMessage[] | undefined;
  /** Encoder tokens aligned with `apiMessages`, one sum per message. */
  mediaTokens?: readonly number[] | undefined;
  /** Tool definitions included in the completion body. */
  tools?: PromptTool[] | undefined;
  /** Structured-output schema included in the completion body. */
  responseFormat?: PromptResponseFormat | undefined;
  /** Thinking kwargs included in the completion body. */
  chatTemplateKwargs?: PromptThinkingConfig["chat_template_kwargs"] | undefined;
  /** Optional abort signal propagated into prompt token counting requests. */
  abortSignal?: AbortSignal | undefined;
  /**
   * Optional callback invoked by {@link truncateMessages} / {@link truncateMessagesWithCount}
   * with the exact final prompt token count for the returned message list so callers
   * avoid recounting the same prompt.
   */
  onPromptTokensCounted?: ((tokens: number) => void) | undefined;
}

/**
 * Thrown when `/apply-template` or `/tokenize` cannot produce a prompt count.
 */
export class PromptTokenCountError extends Error {
  /**
   * @param message - Why the count failed.
   */
  constructor(message: string) {
    super(message);
    this.name = "PromptTokenCountError";
  }
}

/**
 * Normalizes a context-window size to a positive integer fallback value.
 *
 * @param ctxSize - Requested context window size.
 * @returns A valid context size suitable for overflow calculations.
 */
function normalizeCtxSize(ctxSize: number): number {
  return Number.isFinite(ctxSize) && ctxSize > 0 ? Math.floor(ctxSize) : DEFAULT_CTX_SIZE;
}

/**
 * Normalizes a requested max-token budget to a positive integer fallback value.
 *
 * @param maxTokens - Requested generation token budget.
 * @returns A normalized reserved-token count.
 */
function normalizeMaxTokens(maxTokens: number): number {
  return Number.isFinite(maxTokens) && maxTokens > 0
    ? Math.floor(maxTokens)
    : DEFAULT_RESERVED_TOKENS;
}

/**
 * Strips multimodal media parts (`image_url`, `input_audio`, `input_video`) from API messages
 * when their exact encoder + wrapper token counts are already accounted for in `mediaTokens`.
 *
 * This lets text-only `/v1/chat/completions/input_tokens` run in ~1 ms during overflow binary
 * search without re-decoding videos on disk or double-counting media tokens.
 *
 * @param messages - OpenAI-style API messages.
 * @returns Messages with media content parts removed and remaining text joined cleanly.
 */
export function stripMediaPartsForTextCount(
  messages: readonly ChatCompletionMessage[],
): ChatCompletionMessage[] {
  let hasMultipart = false;
  for (let i = 0; i < messages.length; i++) {
    if (Array.isArray(messages[i]?.content)) {
      hasMultipart = true;
      break;
    }
  }
  if (!hasMultipart) {
    return messages as ChatCompletionMessage[];
  }
  return messages.map((message) => {
    if (!Array.isArray(message.content)) return message;
    const textParts: string[] = [];
    for (const part of message.content) {
      if (
        part &&
        typeof part === "object" &&
        "type" in part &&
        part.type === "text" &&
        "text" in part &&
        typeof part.text === "string"
      ) {
        textParts.push(part.text);
      }
    }
    return {
      ...message,
      content: textParts.join("\n"),
    };
  });
}

/**
 * Counts templated prompt tokens using llama-server's native `POST /v1/chat/completions/input_tokens`,
 * falling back to `/apply-template` + `/tokenize` only on older servers that return HTTP 404/405/501.
 *
 * When `stripMediaParts` is true (or `mediaTokens > 0`), media parts are stripped before calling
 * `/input_tokens` so pre-measured cached attachment budgets (`virBudget`) are added once without
 * re-decoding videos during overflow binary search.
 *
 * @param args - Port, API messages, completion extras, media token sum, and optional abort signal.
 * @returns Exact text tokens plus media tokens.
 */
export async function countTemplatedPromptTokens(args: {
  port: number;
  messages: readonly ChatCompletionMessage[];
  tools?: PromptTool[] | undefined;
  responseFormat?: PromptResponseFormat | undefined;
  chatTemplateKwargs?: PromptThinkingConfig["chat_template_kwargs"] | undefined;
  mediaTokens: number;
  stripMediaParts?: boolean | undefined;
  abortSignal?: AbortSignal | undefined;
}): Promise<number> {
  if (!Number.isInteger(args.port) || args.port <= 0) {
    throw new PromptTokenCountError("Cannot count prompt tokens without a loaded model.");
  }
  const shouldStripMedia = args.stripMediaParts === true || args.mediaTokens > 0;
  const messagesForCount = shouldStripMedia
    ? stripMediaPartsForTextCount(args.messages)
    : args.messages;
  const applyBody = {
    messages: messagesForCount,
    ...(args.tools && args.tools.length > 0 ? { tools: args.tools } : {}),
    ...(args.responseFormat ? { response_format: args.responseFormat } : {}),
    ...(args.chatTemplateKwargs ? { chat_template_kwargs: args.chatTemplateKwargs } : {}),
  };
  const serializedApplyBody = JSON.stringify(applyBody);
  const cacheMaterial = `${tokenizerEpoch}|${args.port}|${args.mediaTokens}|${serializedApplyBody}`;
  const cacheKey = `templated:${String(Bun.hash(cacheMaterial))}`;
  const cached = tokenCountCache.get(cacheKey);
  if (cached !== undefined) return cached;

  let textTokens: number | null = null;
  try {
    const nativeCount = await countChatInputTokens({
      port: args.port,
      messages: messagesForCount,
      tools: args.tools,
      responseFormat: args.responseFormat,
      chatTemplateKwargs: args.chatTemplateKwargs,
      serializedBody: serializedApplyBody,
      abortSignal: args.abortSignal,
    });
    if (nativeCount.supported) {
      textTokens = nativeCount.tokens;
    }
  } catch (err: unknown) {
    if (err instanceof Error && err.name === "AbortError") throw err;
    if (err instanceof MediaBudgetError) {
      throw new PromptTokenCountError(err.message);
    }
    throw new PromptTokenCountError(
      err instanceof Error ? err.message : "input_tokens request failed.",
    );
  }

  if (textTokens === null) {
    // Compatibility fallback for older llama-server binaries without /v1/chat/completions/input_tokens.
    const serializedFallbackBody =
      messagesForCount === args.messages
        ? serializedApplyBody
        : JSON.stringify({
            messages: args.messages,
            ...(args.tools && args.tools.length > 0 ? { tools: args.tools } : {}),
            ...(args.responseFormat ? { response_format: args.responseFormat } : {}),
            ...(args.chatTemplateKwargs ? { chat_template_kwargs: args.chatTemplateKwargs } : {}),
          });
    const fallbackSignal = args.abortSignal
      ? AbortSignal.any([args.abortSignal, AbortSignal.timeout(15000)])
      : AbortSignal.timeout(15000);
    let prompt: string;
    try {
      const applied = await fetch(`http://127.0.0.1:${args.port}/apply-template`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: fallbackSignal,
        body: serializedFallbackBody,
      });
      if (!applied.ok) {
        throw new PromptTokenCountError(`apply-template failed with HTTP ${applied.status}.`);
      }
      const appliedBody: unknown = await applied.json();
      if (
        !appliedBody ||
        typeof appliedBody !== "object" ||
        typeof (appliedBody as { prompt?: unknown }).prompt !== "string"
      ) {
        throw new PromptTokenCountError("apply-template did not return a prompt string.");
      }
      prompt = (appliedBody as { prompt: string }).prompt;
    } catch (err: unknown) {
      if (err instanceof PromptTokenCountError) throw err;
      throw new PromptTokenCountError(
        err instanceof Error ? err.message : "apply-template failed.",
      );
    }

    try {
      const tokenized = await fetch(`http://127.0.0.1:${args.port}/tokenize`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: fallbackSignal,
        body: JSON.stringify({ content: prompt, add_special: false, parse_special: true }),
      });
      if (!tokenized.ok) {
        throw new PromptTokenCountError(`tokenize failed with HTTP ${tokenized.status}.`);
      }
      const tokenBody: unknown = await tokenized.json();
      if (
        !tokenBody ||
        typeof tokenBody !== "object" ||
        !Array.isArray((tokenBody as { tokens?: unknown }).tokens)
      ) {
        throw new PromptTokenCountError("tokenize did not return a token array.");
      }
      textTokens = (tokenBody as { tokens: unknown[] }).tokens.length;
    } catch (err: unknown) {
      if (err instanceof PromptTokenCountError) throw err;
      throw new PromptTokenCountError(err instanceof Error ? err.message : "tokenize failed.");
    }
  }

  const total = textTokens + Math.max(0, args.mediaTokens);
  tokenCountCache.set(cacheKey, total);
  if (tokenCountCache.size > 500) {
    const evictCount = Math.floor(tokenCountCache.size * 0.25);
    let removed = 0;
    for (const key of tokenCountCache.keys()) {
      if (removed >= evictCount) break;
      tokenCountCache.delete(key);
      removed++;
    }
  }
  return total;
}

/**
 * Builds a minimal API message list from chat rows when the caller has not
 * already rendered one. Production sends pass the rendered array instead.
 *
 * @param messages - Chat rows to mirror.
 * @returns One API message per row, using the stored text content.
 */
function apiMessagesFromChat(messages: readonly ChatMessage[]): ChatCompletionMessage[] {
  return messages.map((message) => ({
    role: message.role,
    content: message.content,
    ...(message.toolCallId ? { tool_call_id: message.toolCallId } : {}),
  }));
}

/**
 * Calculates current token usage for a list of messages.
 *
 * @param msgs - Prompt messages to estimate.
 * @param port - Optional llama-server port used for exact tokenization.
 * @param options - Optional prompt serialization override matching the real request body.
 * @returns Total estimated prompt tokens including attachment overhead.
 */
export async function getTokens(
  msgs: ChatMessage[],
  port?: number,
  options?: TokenEstimationOptions,
): Promise<number> {
  if (!port) {
    throw new PromptTokenCountError("Cannot count prompt tokens without a loaded model.");
  }
  const apiMessages =
    options?.apiMessages && options.apiMessages.length === msgs.length
      ? options.apiMessages
      : apiMessagesFromChat(msgs);
  const mediaTokens =
    options?.mediaTokens && options.mediaTokens.length === msgs.length
      ? options.mediaTokens.reduce((sum, value) => sum + value, 0)
      : msgs.reduce((sum, message) => sum + sumMessageVirBudget(message), 0);
  return countTemplatedPromptTokens({
    port,
    messages: apiMessages,
    tools: options?.tools,
    responseFormat: options?.responseFormat,
    chatTemplateKwargs: options?.chatTemplateKwargs,
    mediaTokens,
    stripMediaParts: Boolean(options?.mediaTokens),
    abortSignal: options?.abortSignal,
  });
}

/**
 * Counts one slice of an already-built API message list.
 *
 * @param messages - Chat rows in the slice. Used only for length checks.
 * @param port - llama-server port.
 * @param options - Prepared API messages and completion extras for the full list.
 * @param indexes - Positions in the original prepared arrays.
 * @returns Templated text tokens plus the slice's `virBudget` sum.
 */
async function getPromptTokens(
  messages: ChatMessage[],
  port: number | undefined,
  options: TokenEstimationOptions | undefined,
  indexes?: readonly number[],
): Promise<number> {
  if (!port) {
    throw new PromptTokenCountError("Cannot count prompt tokens without a loaded model.");
  }
  if (
    options?.apiMessages &&
    options.mediaTokens &&
    indexes &&
    options.apiMessages.length === options.mediaTokens.length
  ) {
    const apiMessages = indexes
      .map((index) => options.apiMessages?.[index])
      .filter((message): message is ChatCompletionMessage => message !== undefined);
    const mediaTokens = indexes.reduce(
      (sum, index) => sum + (options.mediaTokens?.[index] ?? 0),
      0,
    );
    return countTemplatedPromptTokens({
      port,
      messages: apiMessages,
      tools: options.tools,
      responseFormat: options.responseFormat,
      chatTemplateKwargs: options.chatTemplateKwargs,
      mediaTokens,
      stripMediaParts: true,
      abortSignal: options.abortSignal,
    });
  }
  return getTokens(messages, port, options);
}

/**
 * Clones a chat message shallowly so overflow truncation can mutate a safe copy.
 *
 * @param message - Source message to clone.
 * @returns A shallow clone of the message and its attachment list.
 */
function cloneMessage(message: ChatMessage): ChatMessage {
  return { ...message, attachments: message.attachments ? [...message.attachments] : undefined };
}

/**
 * Computes the reserved completion-token budget that must remain free in the context window.
 *
 * Clamps smoothly at 50% of `ctxSize` so increasing `maxTokens` is monotonic
 * and never leaves an unusable single-token prompt budget or drops off a cliff
 * when `maxTokens` reaches `ctxSize`.
 *
 * @param maxTokens - Requested generation token budget.
 * @param ctxSize - Normalized context window size.
 * @returns Monotonic reserved completion budget bounded by `floor(ctxSize * 0.5)`.
 */
function getReservedTokens(maxTokens: number, ctxSize: number): number {
  const requested = Math.max(MIN_RESERVED_TOKENS, normalizeMaxTokens(maxTokens));
  const cap = Math.max(0, Math.floor(ctxSize * 0.5));
  return Math.min(requested, cap);
}

/**
 * Formats an overflow policy identifier for user-facing error messages.
 *
 * @param policy - Active context overflow policy.
 * @returns Human-readable policy label.
 */
function formatOverflowPolicyLabel(
  policy: "StopAtLimit" | "TruncateMiddle" | "RollingWindow",
): string {
  switch (policy) {
    case "TruncateMiddle":
      return "Truncate Middle";
    case "RollingWindow":
      return "Rolling Window";
    default:
      return "Stop At Limit";
  }
}

/**
 * Groups chat messages into atomic conversational turns so truncation always
 * preserves `user`/`assistant` role alternation and keeps tool calls paired
 * with their tool results and triggering user turn.
 *
 * - Each `system` message forms its own `[system]` group.
 * - Each `user` message starts a turn group `[user, ...assistant/tool]` that
 *   includes every following non-`user`, non-`system` reply in that turn.
 * - Any orphaned leading `assistant` (with its following `tool` responses) or
 *   stray `tool` message before the first `user` turn forms its own group so
 *   truncation can drop it without breaking later turns.
 *
 * @param messages - Chat messages in prompt order.
 * @returns Atomic turn groups.
 */
function groupMessagesAtomically(messages: ChatMessage[]): ChatMessage[][] {
  const groups: ChatMessage[][] = [];
  let index = 0;
  while (index < messages.length) {
    const message = messages[index];
    if (!message) break;
    if (message.role === "system") {
      groups.push([message]);
      index += 1;
      continue;
    }
    if (message.role === "user") {
      const turn: ChatMessage[] = [message];
      index += 1;
      while (index < messages.length) {
        const next = messages[index];
        if (!next || next.role === "user" || next.role === "system") break;
        turn.push(next);
        index += 1;
      }
      groups.push(turn);
      continue;
    }
    // Orphaned leading assistant/tool message before any user turn.
    const orphan: ChatMessage[] = [message];
    index += 1;
    if (message.role === "assistant" && parseToolCallsJson(message.toolCallsJson)) {
      while (index < messages.length && messages[index]?.role === "tool") {
        const toolMessage = messages[index];
        if (toolMessage) orphan.push(toolMessage);
        index += 1;
      }
    }
    groups.push(orphan);
  }
  return groups;
}

/**
 * Maps a message-index prefix length onto the group that starts at or after it.
 *
 * If the index lands inside a tool-call group, the whole group is preserved.
 *
 * @param groups - Atomic message groups.
 * @param messageIndex - Number of leading messages that must be kept.
 * @returns Group index from which truncation may delete.
 */
function preservedGroupCount(groups: ChatMessage[][], messageIndex: number): number {
  let counted = 0;
  for (let groupIndex = 0; groupIndex < groups.length; groupIndex++) {
    const group = groups[groupIndex];
    if (!group) continue;
    if (messageIndex <= counted) return groupIndex;
    counted += group.length;
    if (messageIndex < counted) return groupIndex + 1;
  }
  return groups.length;
}

/**
 * Determines how many leading messages must be preserved during overflow truncation.
 *
 * @param messages - Prompt messages currently under consideration.
 * @param roleSystemPrompt - Whether the first system message must be protected.
 * @returns Number of prefix messages that truncation must preserve.
 */
function getProtectedPrefixLength(messages: ChatMessage[], roleSystemPrompt: boolean): number {
  let protectedCount = 0;
  if (roleSystemPrompt && messages[0]?.role === "system") {
    protectedCount = 1;
  }
  return protectedCount;
}

export class ContextOverflowError extends Error {
  constructor(message = "Conversation exceeds the context window (Stop At Limit).") {
    super(message);
    this.name = "ContextOverflowError";
  }
}

/**
 * Outcome of {@link truncateMessagesWithCount}, returning both the kept messages
 * and their exact final prompt token count so callers avoid a second count pass.
 */
export interface TruncateMessagesResult {
  /** Truncated message list that fits within the prompt token budget. */
  messages: ChatMessage[];
  /** Exact templated prompt token count (text + media tokens) for `messages`. */
  promptTokensCount: number;
}

/**
 * Truncates message history according to the configured context overflow policy
 * and returns both the kept messages and their exact prompt token count.
 *
 * Pre-strips multimodal parts once when prepared `apiMessages`/`mediaTokens` are
 * provided and avoids cloning messages when the history already fits.
 *
 * @param rawMessages - Full message history before overflow handling.
 * @param overflowPolicy - Strategy used to drop or preserve messages.
 * @param ctxSize - Active model context size.
 * @param maxTokens - Reserved completion token budget.
 * @param port - Optional llama-server port used for exact tokenization.
 * @param roleSystemPrompt - Whether the leading system prompt must always be preserved.
 * @param tokenOptions - Optional serializer matching the real inference request payload.
 * @returns Kept messages together with their exact prompt token count.
 */
export async function truncateMessagesWithCount(
  rawMessages: ChatMessage[],
  overflowPolicy: "StopAtLimit" | "TruncateMiddle" | "RollingWindow",
  ctxSize: number,
  maxTokens: number,
  port?: number,
  roleSystemPrompt: boolean = true,
  tokenOptions?: TokenEstimationOptions,
): Promise<TruncateMessagesResult> {
  const indexById = new Map<string, number>();
  for (let index = 0; index < rawMessages.length; index++) {
    const message = rawMessages[index];
    if (message?.id) indexById.set(message.id, index);
  }

  const effectiveTokenOptions: TokenEstimationOptions | undefined =
    tokenOptions?.apiMessages &&
    tokenOptions.mediaTokens &&
    tokenOptions.apiMessages.length === tokenOptions.mediaTokens.length
      ? {
          ...tokenOptions,
          apiMessages: stripMediaPartsForTextCount(tokenOptions.apiMessages),
        }
      : tokenOptions;

  const countSubset = (subset: readonly ChatMessage[]): Promise<number> => {
    const indexes: number[] = [];
    for (let i = 0; i < subset.length; i++) {
      const msg = subset[i];
      if (!msg) continue;
      const idx = indexById.get(msg.id);
      if (idx !== undefined) indexes.push(idx);
    }
    return getPromptTokens([...subset], port, effectiveTokenOptions, indexes);
  };

  const normalizedCtxSize = normalizeCtxSize(ctxSize);
  const reservedTokens = getReservedTokens(maxTokens, normalizedCtxSize);
  const maxPromptTokens = Math.max(1, normalizedCtxSize - reservedTokens);

  let currentTokens = await countSubset(rawMessages);
  if (overflowPolicy === "StopAtLimit") {
    if (currentTokens > maxPromptTokens) {
      throw new ContextOverflowError(
        `Conversation exceeds the context window (Stop At Limit). Counted ${currentTokens} tokens against a ${maxPromptTokens} token prompt budget.`,
      );
    }
    tokenOptions?.onPromptTokensCounted?.(currentTokens);
    return { messages: rawMessages, promptTokensCount: currentTokens };
  }

  if (currentTokens <= maxPromptTokens) {
    tokenOptions?.onPromptTokensCounted?.(currentTokens);
    return { messages: rawMessages, promptTokensCount: currentTokens };
  }

  const messages = rawMessages.map(cloneMessage);

  const protectedPrefix = getProtectedPrefixLength(messages, roleSystemPrompt);
  const keepLastCount = 1;
  const groups = groupMessagesAtomically(messages);

  const removeGroupsUntilFit = async (
    startGroupIndex: number,
    minRemainingGroups: number,
  ): Promise<void> => {
    if (currentTokens <= maxPromptTokens) return;
    if (startGroupIndex < 0 || startGroupIndex >= groups.length) return;
    const lastRemovableIndex =
      keepLastCount > 0 ? Math.max(startGroupIndex, groups.length - 1) - 1 : groups.length - 1;
    const maxK = Math.min(
      Math.max(0, groups.length - minRemainingGroups),
      Math.max(0, lastRemovableIndex - startGroupIndex + 1),
    );
    if (maxK <= 0) return;

    const subsetAfterRemoving = (count: number): ChatMessage[] => [
      ...groups.slice(0, startGroupIndex).flat(),
      ...groups.slice(startGroupIndex + count).flat(),
    ];

    let low = 1;
    let high = maxK;
    let bestCount: number | null = null;
    let bestTokens = currentTokens;
    let tokensAtMaxK: number | null = null;

    while (low <= high) {
      const mid = Math.floor((low + high) / 2);
      const tokens = await countSubset(subsetAfterRemoving(mid));
      if (mid === maxK) {
        tokensAtMaxK = tokens;
      }
      if (tokens <= maxPromptTokens) {
        bestCount = mid;
        bestTokens = tokens;
        high = mid - 1;
      } else {
        low = mid + 1;
      }
    }

    if (bestCount !== null) {
      groups.splice(startGroupIndex, bestCount);
      currentTokens = bestTokens;
      return;
    }

    groups.splice(startGroupIndex, maxK);
    currentTokens = tokensAtMaxK ?? (await countSubset(groups.flat()));
  };

  const hardProtectedGroups = preservedGroupCount(groups, protectedPrefix);
  if (overflowPolicy === "TruncateMiddle") {
    // Drop orphaned leading non-user/non-system groups first so post-system
    // history begins with a user turn as required by strict Jinja templates.
    const firstUserGroupIdx = groups.findIndex(
      (group, idx) => idx >= hardProtectedGroups && group[0]?.role === "user",
    );
    if (firstUserGroupIdx > hardProtectedGroups) {
      const onlyNonSystemOrphans = groups
        .slice(hardProtectedGroups, firstUserGroupIdx)
        .every((group) => group[0]?.role !== "system");
      if (onlyNonSystemOrphans) {
        groups.splice(hardProtectedGroups, firstUserGroupIdx - hardProtectedGroups);
        currentTokens = await countSubset(groups.flat());
      }
    }

    if (currentTokens > maxPromptTokens) {
      const activeFirstUserIdx = groups.findIndex(
        (group, idx) => idx >= hardProtectedGroups && group[0]?.role === "user",
      );
      const firstUserGroup = activeFirstUserIdx !== -1 ? groups[activeFirstUserIdx] : undefined;
      // Only protect the first user turn when it is closed (ends in assistant/tool)
      // so splicing middle turns cannot join two consecutive user messages.
      const firstTurnIsClosed =
        firstUserGroup !== undefined && firstUserGroup[firstUserGroup.length - 1]?.role !== "user";
      const preserveGroups = firstTurnIsClosed
        ? Math.max(activeFirstUserIdx + 1, hardProtectedGroups)
        : hardProtectedGroups;
      await removeGroupsUntilFit(preserveGroups, preserveGroups + keepLastCount);
    }
  } else {
    await removeGroupsUntilFit(hardProtectedGroups, hardProtectedGroups + keepLastCount);
  }

  await removeGroupsUntilFit(hardProtectedGroups, hardProtectedGroups + keepLastCount);

  messages.length = 0;
  messages.push(...groups.flat());

  if (currentTokens > maxPromptTokens) {
    throw new ContextOverflowError(
      `Conversation exceeds the context window (${formatOverflowPolicyLabel(overflowPolicy)}). Counted ${currentTokens} tokens against a ${maxPromptTokens} token prompt budget.`,
    );
  }

  tokenOptions?.onPromptTokensCounted?.(currentTokens);
  return { messages, promptTokensCount: currentTokens };
}

/**
 * Truncates message history according to the configured context overflow policy.
 *
 * @param rawMessages - Full message history before overflow handling.
 * @param overflowPolicy - Strategy used to drop or preserve messages.
 * @param ctxSize - Active model context size.
 * @param maxTokens - Reserved completion token budget.
 * @param port - Optional llama-server port used for exact tokenization.
 * @param roleSystemPrompt - Whether the leading system prompt must always be preserved.
 * @param tokenOptions - Optional serializer matching the real inference request payload.
 * @returns A truncated message list that fits within the prompt token budget.
 */
export async function truncateMessages(
  rawMessages: ChatMessage[],
  overflowPolicy: "StopAtLimit" | "TruncateMiddle" | "RollingWindow",
  ctxSize: number,
  maxTokens: number,
  port?: number,
  roleSystemPrompt: boolean = true,
  tokenOptions?: TokenEstimationOptions,
): Promise<ChatMessage[]> {
  const { messages } = await truncateMessagesWithCount(
    rawMessages,
    overflowPolicy,
    ctxSize,
    maxTokens,
    port,
    roleSystemPrompt,
    tokenOptions,
  );
  return messages;
}
