/**
 * @packageDocumentation
 * Idempotent generation finalizer that owns SQLite persistence, metrics/cache
 * bookkeeping, empty placeholder cleanup, and WebSocket terminal frames across
 * normal stops, tool-call turns, stream interruptions, and aborts.
 */

import { buildMessageMetrics, contextOccupancyTokens } from "../../shared/generationMetrics";
import type {
  ChatMessage,
  LlamaTimings,
  MessageSwipe,
  ThinkingTagConfig,
  WsStopFrame,
} from "../../shared/types";
import { triggerAutoname } from "../autoname";
import { type AssistantStreamState, finalizeAssistantStreamState } from "../chatTemplateEngine";
import { recordChatOccupancy } from "../contextUsage";
import type { GenerationAbortReason } from "../generationRegistry";
import { getProc, getRecentServerLogs, getServerStatus } from "../llamaServer";
import { logError, logWarn } from "../logger";
import {
  rollbackAssistantSwipeSlot,
  syncMessageActiveSwipe,
  updateChat,
} from "../persistence/chatRepo";
import { getDb } from "../persistence/db";
import { updatePromptCacheStats } from "../promptCache";
import { broadcast } from "../wsHub";
import type { AccumulatedToolCall } from "./sseParser";

/** Zeroed timings structure used when llama-server does not report timings. */
export const EMPTY_TIMINGS: LlamaTimings = {
  predicted_ms: 0,
  predicted_n: 0,
  predicted_per_second: 0,
  predicted_per_token_ms: 0,
  prompt_ms: 0,
  prompt_n: 0,
  prompt_per_second: 0,
  prompt_per_token_ms: 0,
  tokens_cached: 0,
  tokens_evaluated: 0,
};

/**
 * Logs a structured stream-proxy failure with optional contextual metadata.
 *
 * @param context - High-level stage where the error occurred.
 * @param err - Underlying error or failure payload.
 * @param details - Optional structured metadata describing the failed operation.
 * @returns No return value.
 */
export function logStreamProxyError(
  context: string,
  err: unknown,
  details?: Record<string, unknown>,
): void {
  logError(
    "[streamProxy] Error in",
    context,
    details ? JSON.stringify(details) : undefined,
    err instanceof Error ? err.stack || err.message : err,
  );
}

/**
 * Captures the current llama-server process state so transport failures can be tied to
 * an exited process or the latest server-side stderr/stdout lines.
 *
 * @returns Structured diagnostics describing the active model process at failure time.
 */
export function getModelFailureContext(): {
  serverStatus: ReturnType<typeof getServerStatus>["status"];
  serverPort: number | null;
  modelPath: string | null;
  processExitCode: number | null;
  recentServerLogs: string[];
} {
  const server = getServerStatus();
  const proc = getProc();

  return {
    serverStatus: server.status,
    serverPort: server.port ?? null,
    modelPath: server.config?.modelPath ?? null,
    processExitCode: proc?.exitCode ?? null,
    recentServerLogs: getRecentServerLogs(20),
  };
}

/**
 * Formats a user-visible transport failure message with model-process context when available.
 *
 * @param err - Underlying transport error.
 * @param failureContext - Captured llama-server process diagnostics.
 * @returns Concise error text suitable for the websocket error frame.
 */
export function formatTransportErrorMessage(
  err: unknown,
  failureContext: ReturnType<typeof getModelFailureContext>,
): string {
  const parts = [String(err)];

  if (failureContext.processExitCode !== null) {
    parts.push(`llama-server exited with code ${failureContext.processExitCode}.`);
  } else if (failureContext.serverStatus !== "running") {
    parts.push(`llama-server status is ${failureContext.serverStatus}.`);
  }

  const lastServerLog = failureContext.recentServerLogs.at(-1);
  if (lastServerLog) {
    parts.push(`Last server log: ${lastServerLog}`);
  }

  return parts.join(" ");
}

/**
 * Broadcasts an abort terminal frame (`error` for inactivity timeouts,
 * `stop` with `stopReason: "cancelled"` for deliberate stops).
 *
 * @param params - Identifiers and any partial text already produced.
 * @returns No return value.
 */
export function broadcastAbortedGeneration(params: {
  chatId: string;
  messageId: string;
  generationId: string;
  reason: GenerationAbortReason;
  fullContent?: string | undefined;
  fullRawContent?: string | undefined;
  fullThinking?: string | undefined;
  promptTokens?: number | undefined;
  contextSize?: number | undefined;
  thinkingDurationMs?: number | undefined;
  swipes?: MessageSwipe[] | undefined;
  activeSwipeIndex?: number | undefined;
}): void {
  if (params.reason === "timeout") {
    broadcast({
      type: "error",
      chatId: params.chatId,
      messageId: params.messageId,
      generationId: params.generationId,
      message: "Generation cancelled or timed out.",
    });
    return;
  }
  broadcast({
    type: "stop",
    chatId: params.chatId,
    messageId: params.messageId,
    generationId: params.generationId,
    stopReason: "cancelled",
    timings: EMPTY_TIMINGS,
    ...(params.promptTokens !== undefined ? { promptTokens: params.promptTokens } : {}),
    ...(params.contextSize !== undefined ? { contextSize: params.contextSize } : {}),
    ...(params.fullContent !== undefined ? { fullContent: params.fullContent } : {}),
    ...(params.fullRawContent !== undefined ? { fullRawContent: params.fullRawContent } : {}),
    ...(params.fullThinking !== undefined ? { fullThinking: params.fullThinking } : {}),
    ...(params.thinkingDurationMs !== undefined
      ? { thinkingDurationMs: params.thinkingDurationMs }
      : {}),
    ...(params.swipes !== undefined ? { swipes: params.swipes } : {}),
    ...(params.activeSwipeIndex !== undefined ? { activeSwipeIndex: params.activeSwipeIndex } : {}),
  });
}

/**
 * Configuration for constructing a {@link GenerationFinalizer}.
 */
export interface GenerationFinalizerOptions {
  /** Owning chat ID. */
  chatId: string;
  /** Assistant message row ID being streamed into. */
  assistantMessageId: string;
  /** Unique generation session ID. */
  generationId: string;
  /** Active context window size in tokens. */
  ctxSize: number;
  /** Whether the assistant row already existed before this generation (`isContinue` or swipe regen). */
  reuseAssistantRow: boolean;
  /** Prior active swipe index when generating a new swipe slot, enabling rollback on empty cancel/failure. */
  previousSwipeIndex?: number | undefined;
  /** Active thinking open/close delimiter config. */
  thinkingConfig: Pick<ThinkingTagConfig, "openTag" | "closeTag">;
  /** Mutable stream state tracking visible/raw/thinking text. */
  streamState: AssistantStreamState;
}

/**
 * Single idempotent owner of DB persistence, metrics/cache updates, empty row
 * cleanup, and terminal WebSocket frame emission for one generation turn.
 */
export class GenerationFinalizer {
  private readonly chatId: string;
  private readonly assistantMessageId: string;
  private readonly generationId: string;
  private readonly ctxSize: number;
  private readonly reuseAssistantRow: boolean;
  private readonly previousSwipeIndex: number | undefined;
  private readonly thinkingConfig: Pick<ThinkingTagConfig, "openTag" | "closeTag">;
  private readonly streamState: AssistantStreamState;
  private promptTokensCount = 0;
  private thinkingStartedAt: number | null = null;
  private thinkingEndedAt: number | null = null;
  private terminal = false;
  private lastFlushedContent: string;
  private lastFlushedRawContent: string;
  private lastFlushedThinking: string;

  /**
   * @param options - Identifiers, stream state, and thinking delimiters for this turn.
   */
  constructor(options: GenerationFinalizerOptions) {
    this.chatId = options.chatId;
    this.assistantMessageId = options.assistantMessageId;
    this.generationId = options.generationId;
    this.ctxSize = options.ctxSize;
    this.reuseAssistantRow = options.reuseAssistantRow;
    this.previousSwipeIndex = options.previousSwipeIndex;
    this.thinkingConfig = options.thinkingConfig;
    this.streamState = options.streamState;
    this.lastFlushedContent = options.streamState.prevContent;
    this.lastFlushedRawContent = options.streamState.fullRawContent;
    this.lastFlushedThinking = options.streamState.prevThinking;
  }

  /**
   * Whether a terminal event (`stop` or terminal `error`) has already been finalized.
   *
   * @returns `true` once the generation has reached a terminal state.
   */
  isTerminal(): boolean {
    return this.terminal;
  }

  /**
   * Records the counted prompt token size once prompt preparation finishes.
   *
   * @param promptTokensCount - Exact counted prompt tokens.
   * @returns No return value.
   */
  setPromptTokensCount(promptTokensCount: number): void {
    this.promptTokensCount = promptTokensCount;
  }

  /**
   * Updates wall-clock thinking start/end timestamps as deltas stream in.
   *
   * @param thinkingDelta - Newly emitted thinking text from the latest delta.
   * @param isThinking - Whether a thinking block is currently open.
   * @returns Closed thinking duration in ms when finished, otherwise `undefined`.
   */
  recordThinkingProgress(thinkingDelta: string, isThinking: boolean): number | undefined {
    if (thinkingDelta.trim().length > 0 && this.thinkingStartedAt === null) {
      this.thinkingStartedAt = Date.now();
    }
    if (this.thinkingStartedAt !== null && !isThinking && this.thinkingEndedAt === null) {
      this.thinkingEndedAt = Date.now();
    }
    if (this.thinkingStartedAt !== null && this.thinkingEndedAt !== null) {
      return Math.max(0, this.thinkingEndedAt - this.thinkingStartedAt);
    }
    return undefined;
  }

  /**
   * Flushes current partial text to SQLite during streaming without touching metrics.
   *
   * Skips redundant writes when nothing changed, omits updating `content` while only
   * thinking text is streaming (avoiding unnecessary FTS5 maintenance), and defers
   * `swipes_json` synchronization until terminal finalization.
   *
   * @returns No return value.
   */
  flushPartialToDb(): void {
    if (this.terminal) return;
    const { prevContent, fullRawContent, prevThinking } = this.streamState;
    const contentChanged = prevContent !== this.lastFlushedContent;
    const rawChanged = fullRawContent !== this.lastFlushedRawContent;
    const thinkingChanged = prevThinking !== this.lastFlushedThinking;
    if (!contentChanged && !rawChanged && !thinkingChanged) return;

    if (contentChanged) {
      getDb()
        .query(
          "UPDATE messages SET content = ?, raw_content = ?, thinking_content = ? WHERE id = ?",
        )
        .run(prevContent, fullRawContent, prevThinking || null, this.assistantMessageId);
    } else {
      getDb()
        .query("UPDATE messages SET raw_content = ?, thinking_content = ? WHERE id = ?")
        .run(fullRawContent, prevThinking || null, this.assistantMessageId);
    }
    this.lastFlushedContent = prevContent;
    this.lastFlushedRawContent = fullRawContent;
    this.lastFlushedThinking = prevThinking;
  }

  /**
   * Removes the placeholder assistant row when generation fails before any content is written,
   * or rolls back a freshly opened empty swipe slot to the user's previous response.
   * Reasoning traces and tool-call metadata are substantive and must not be discarded.
   *
   * @returns Restored {@link ChatMessage} when an empty swipe slot was rolled back, otherwise `null`.
   */
  cleanupEmptyAssistantMessage(): ChatMessage | null {
    try {
      const db = getDb();
      const row = db
        .query<
          { content: string; thinking_content: string | null; tool_calls_json: string | null },
          [string]
        >("SELECT content, thinking_content, tool_calls_json FROM messages WHERE id = ?")
        .get(this.assistantMessageId);
      const hasContent = Boolean(row?.content);
      const hasThinking = Boolean(row?.thinking_content?.trim());
      const hasToolCalls = Boolean(row?.tool_calls_json);
      if (row && !hasContent && !hasThinking && !hasToolCalls) {
        if (this.previousSwipeIndex !== undefined) {
          const restored = rollbackAssistantSwipeSlot(
            this.assistantMessageId,
            this.previousSwipeIndex,
          );
          if (restored) {
            broadcast({ type: "message", chatId: this.chatId, message: restored });
            return restored;
          }
          return null;
        }
        if (!this.reuseAssistantRow) {
          db.query("DELETE FROM messages WHERE id = ?").run(this.assistantMessageId);
        }
      }
    } catch (cleanupErr) {
      logError("[streamProxy] Failed to clean up orphaned assistant message", cleanupErr);
    }
    return null;
  }

  /**
   * Persists a tool-call assistant turn BEFORE awaiting user approval, including
   * full `metrics_json` (with `thinkingSource`), context occupancy, prompt-cache
   * stats, and `chats.updated_at`.
   *
   * Does not mark the generation terminal yet because tool approvals and execution
   * still follow before the turn emits its `stop` frame.
   *
   * @param toolCalls - Accumulated tool calls emitted by the model.
   * @param timings - Completion timings reported by llama-server (or empty fallback).
   * @returns Computed thinking duration in milliseconds, when applicable.
   */
  async persistToolCallTurn(
    toolCalls: readonly AccumulatedToolCall[],
    timings: LlamaTimings,
  ): Promise<number | undefined> {
    finalizeAssistantStreamState(
      this.streamState,
      this.thinkingConfig.openTag,
      this.thinkingConfig.closeTag,
    );
    const thinkingDurationMs = this.resolveFinalThinkingDurationMs(timings);
    const metrics = this.buildMetrics(timings, "tool_calls", thinkingDurationMs);

    recordChatOccupancy(this.chatId, contextOccupancyTokens(timings));
    updatePromptCacheStats(this.chatId, timings);

    try {
      await updateChat(this.chatId, { updatedAt: Date.now() });
      getDb()
        .query(
          "UPDATE messages SET content = ?, raw_content = ?, thinking_content = ?, tool_calls_json = ?, metrics_json = ? WHERE id = ?",
        )
        .run(
          this.streamState.prevContent,
          this.streamState.fullRawContent,
          this.streamState.prevThinking || null,
          JSON.stringify(toolCalls),
          JSON.stringify(metrics),
          this.assistantMessageId,
        );
    } catch (persistErr: unknown) {
      logStreamProxyError("tool-turn-persist", persistErr, {
        chatId: this.chatId,
        assistantMessageId: this.assistantMessageId,
        generationId: this.generationId,
      });
    }

    return thinkingDurationMs;
  }

  /**
   * Updates `tool_calls_json` in SQLite when the user edits tool arguments during approval.
   *
   * @param toolCalls - Updated tool-call list reflecting edited arguments.
   * @returns No return value.
   */
  updatePersistedToolCalls(toolCalls: readonly AccumulatedToolCall[]): void {
    try {
      getDb()
        .query("UPDATE messages SET tool_calls_json = ? WHERE id = ?")
        .run(JSON.stringify(toolCalls), this.assistantMessageId);
    } catch (persistErr: unknown) {
      logStreamProxyError("tool-calls-edit-persist", persistErr, {
        chatId: this.chatId,
        assistantMessageId: this.assistantMessageId,
        generationId: this.generationId,
      });
    }
  }

  /**
   * Finalizes a tool-call turn once approval/execution concludes (either proceeding
   * to recursion or terminating due to rejection, abort, or recursion limit).
   *
   * @param options - Terminal stop reason, timings, and optional error message.
   * @returns No return value.
   */
  finalizeToolLoopTerminal(options: {
    stopReason: "tool_calls" | "error" | "cancelled";
    timings: LlamaTimings;
    thinkingDurationMs?: number | undefined;
    errorMessage?: string | undefined;
  }): void {
    if (this.terminal) return;
    this.terminal = true;

    const thinkingDurationMs =
      options.thinkingDurationMs ?? this.resolveFinalThinkingDurationMs(options.timings);

    // If the tool loop terminated abnormally (rejected/cancelled/recursion limit),
    // update persisted metrics_json stopReason while keeping thinkingSource & timings.
    if (options.stopReason !== "tool_calls") {
      try {
        const metrics = this.buildMetrics(options.timings, options.stopReason, thinkingDurationMs);
        getDb()
          .query("UPDATE messages SET metrics_json = ? WHERE id = ?")
          .run(JSON.stringify(metrics), this.assistantMessageId);
      } catch (persistErr: unknown) {
        logStreamProxyError("tool-loop-terminal-persist", persistErr, {
          chatId: this.chatId,
          assistantMessageId: this.assistantMessageId,
          generationId: this.generationId,
        });
      }
    }

    if (options.errorMessage) {
      broadcast({
        type: "error",
        chatId: this.chatId,
        messageId: this.assistantMessageId,
        generationId: this.generationId,
        message: options.errorMessage,
      });
    }

    broadcast({
      type: "stop",
      chatId: this.chatId,
      messageId: this.assistantMessageId,
      generationId: this.generationId,
      stopReason: options.stopReason,
      timings: options.timings,
      promptTokens: this.promptTokensCount,
      contextSize: this.ctxSize,
      fullContent: this.streamState.prevContent,
      fullRawContent: this.streamState.fullRawContent,
      fullThinking: this.streamState.prevThinking,
      ...(thinkingDurationMs !== undefined ? { thinkingDurationMs } : {}),
    });
  }

  /**
   * Finalizes a normal completion stop (`eos`, `max_tokens`, `contextLengthReached`,
   * or non-loop `tool_calls`), persisting message text, metrics, occupancy, and cache stats.
   *
   * @param options - Stop reason, timings, and autoname toggle.
   * @returns No return value.
   */
  async finalizeNormalStop(options: {
    stopReason: WsStopFrame["stopReason"];
    timings: LlamaTimings;
    autonameEnabled: boolean;
  }): Promise<void> {
    if (this.terminal) return;
    this.terminal = true;

    finalizeAssistantStreamState(
      this.streamState,
      this.thinkingConfig.openTag,
      this.thinkingConfig.closeTag,
    );
    const thinkingDurationMs = this.resolveFinalThinkingDurationMs(options.timings);
    const messageMetrics = this.buildMetrics(
      options.timings,
      options.stopReason,
      thinkingDurationMs,
    );

    recordChatOccupancy(this.chatId, contextOccupancyTokens(options.timings));
    updatePromptCacheStats(this.chatId, options.timings);

    let syncedSwipes: { swipes: MessageSwipe[]; activeSwipeIndex: number } | null = null;
    try {
      await updateChat(this.chatId, { updatedAt: Date.now() });
      getDb()
        .query(
          "UPDATE messages SET content = ?, raw_content = ?, thinking_content = ?, metrics_json = ? WHERE id = ?",
        )
        .run(
          this.streamState.prevContent,
          this.streamState.fullRawContent,
          this.streamState.prevThinking || null,
          JSON.stringify(messageMetrics),
          this.assistantMessageId,
        );
      syncedSwipes = syncMessageActiveSwipe(this.assistantMessageId, {
        content: this.streamState.prevContent,
        rawContent: this.streamState.fullRawContent,
        thinkingContent: this.streamState.prevThinking || undefined,
        metrics: messageMetrics,
      });
    } catch (persistErr: unknown) {
      logStreamProxyError("final-persist", persistErr, {
        chatId: this.chatId,
        assistantMessageId: this.assistantMessageId,
        generationId: this.generationId,
      });
    }

    broadcast({
      type: "stop",
      chatId: this.chatId,
      messageId: this.assistantMessageId,
      generationId: this.generationId,
      stopReason: options.stopReason,
      timings: options.timings,
      promptTokens: this.promptTokensCount,
      contextSize: this.ctxSize,
      fullContent: this.streamState.prevContent,
      fullRawContent: this.streamState.fullRawContent,
      fullThinking: this.streamState.prevThinking,
      ...(thinkingDurationMs !== undefined ? { thinkingDurationMs } : {}),
      ...(syncedSwipes
        ? { swipes: syncedSwipes.swipes, activeSwipeIndex: syncedSwipes.activeSwipeIndex }
        : {}),
    });

    if (options.autonameEnabled) {
      void triggerAutoname(this.chatId);
    }
  }

  /**
   * Saves partial text and emits `error` + `stop` when the SSE stream drops
   * before emitting a finish reason or encounters a stream read error.
   *
   * @param message - Error text shown for the interrupted turn.
   * @returns No return value.
   */
  finalizeInterrupted(message: string): void {
    if (this.terminal) return;
    this.terminal = true;

    finalizeAssistantStreamState(
      this.streamState,
      this.thinkingConfig.openTag,
      this.thinkingConfig.closeTag,
    );
    if (this.thinkingStartedAt !== null && this.thinkingEndedAt === null) {
      this.thinkingEndedAt = Date.now();
    }
    const thinkingDurationMs =
      this.thinkingStartedAt !== null
        ? Math.max(0, (this.thinkingEndedAt ?? Date.now()) - this.thinkingStartedAt)
        : undefined;
    const metrics = this.buildMetrics(EMPTY_TIMINGS, "error", thinkingDurationMs);

    let syncedSwipes: { swipes: MessageSwipe[]; activeSwipeIndex: number } | null = null;
    try {
      getDb()
        .query(
          "UPDATE messages SET content = ?, raw_content = ?, thinking_content = ?, metrics_json = ? WHERE id = ?",
        )
        .run(
          this.streamState.prevContent,
          this.streamState.fullRawContent,
          this.streamState.prevThinking || null,
          JSON.stringify(metrics),
          this.assistantMessageId,
        );
      syncedSwipes = syncMessageActiveSwipe(this.assistantMessageId, {
        content: this.streamState.prevContent,
        rawContent: this.streamState.fullRawContent,
        thinkingContent: this.streamState.prevThinking || undefined,
        metrics,
      });
    } catch (persistErr: unknown) {
      logStreamProxyError("interrupt-flush", persistErr, {
        chatId: this.chatId,
        assistantMessageId: this.assistantMessageId,
        generationId: this.generationId,
      });
    }

    const restoredSwipe = this.cleanupEmptyAssistantMessage();
    broadcast({
      type: "error",
      chatId: this.chatId,
      messageId: this.assistantMessageId,
      generationId: this.generationId,
      message,
    });
    broadcast({
      type: "stop",
      chatId: this.chatId,
      messageId: this.assistantMessageId,
      generationId: this.generationId,
      stopReason: "error",
      timings: EMPTY_TIMINGS,
      promptTokens: this.promptTokensCount,
      contextSize: this.ctxSize,
      fullContent: restoredSwipe ? restoredSwipe.content : this.streamState.prevContent,
      fullRawContent: restoredSwipe ? restoredSwipe.rawContent : this.streamState.fullRawContent,
      fullThinking: restoredSwipe
        ? (restoredSwipe.thinkingContent ?? "")
        : this.streamState.prevThinking,
      ...(thinkingDurationMs !== undefined ? { thinkingDurationMs } : {}),
      ...(restoredSwipe
        ? {
            swipes: restoredSwipe.swipes ?? [],
            activeSwipeIndex: restoredSwipe.activeSwipeIndex ?? 0,
          }
        : syncedSwipes
          ? { swipes: syncedSwipes.swipes, activeSwipeIndex: syncedSwipes.activeSwipeIndex }
          : {}),
    });
  }

  /**
   * Persists partial content/thinking/metrics and emits the abort terminal frame
   * ONLY if this generation has not already finalized a terminal event.
   *
   * Guarding the DB write on `!this.terminal` guarantees a late abort cannot
   * overwrite finalized completion timings with zeroed `EMPTY_TIMINGS`.
   *
   * @param reason - Recorded generation abort reason.
   * @returns No return value.
   */
  finalizeAbortedStream(reason: GenerationAbortReason): void {
    if (this.terminal) return;
    this.terminal = true;

    finalizeAssistantStreamState(
      this.streamState,
      this.thinkingConfig.openTag,
      this.thinkingConfig.closeTag,
    );
    if (this.thinkingStartedAt !== null && this.thinkingEndedAt === null) {
      this.thinkingEndedAt = Date.now();
    }
    const stopReason = reason === "timeout" ? "error" : "cancelled";
    const thinkingDurationMs =
      this.thinkingStartedAt !== null
        ? Math.max(0, (this.thinkingEndedAt ?? Date.now()) - this.thinkingStartedAt)
        : undefined;
    const metrics = this.buildMetrics(EMPTY_TIMINGS, stopReason, thinkingDurationMs);

    let syncedSwipes: { swipes: MessageSwipe[]; activeSwipeIndex: number } | null = null;
    try {
      getDb()
        .query(
          "UPDATE messages SET content = ?, raw_content = ?, thinking_content = ?, metrics_json = ? WHERE id = ?",
        )
        .run(
          this.streamState.prevContent,
          this.streamState.fullRawContent,
          this.streamState.prevThinking || null,
          JSON.stringify(metrics),
          this.assistantMessageId,
        );
      syncedSwipes = syncMessageActiveSwipe(this.assistantMessageId, {
        content: this.streamState.prevContent,
        rawContent: this.streamState.fullRawContent,
        thinkingContent: this.streamState.prevThinking || undefined,
        metrics,
      });
    } catch (persistErr: unknown) {
      logStreamProxyError("abort-persist", persistErr, {
        chatId: this.chatId,
        assistantMessageId: this.assistantMessageId,
        generationId: this.generationId,
      });
    }

    const restoredSwipe = this.cleanupEmptyAssistantMessage();
    logWarn("[streamProxy] Generation aborted by user or timeout", {
      chatId: this.chatId,
      assistantMessageId: this.assistantMessageId,
      generationId: this.generationId,
      reason,
    });
    broadcastAbortedGeneration({
      chatId: this.chatId,
      messageId: this.assistantMessageId,
      generationId: this.generationId,
      reason,
      fullContent: restoredSwipe ? restoredSwipe.content : this.streamState.prevContent,
      fullRawContent: restoredSwipe ? restoredSwipe.rawContent : this.streamState.fullRawContent,
      fullThinking: restoredSwipe
        ? (restoredSwipe.thinkingContent ?? "")
        : this.streamState.prevThinking,
      promptTokens: this.promptTokensCount,
      contextSize: this.ctxSize,
      thinkingDurationMs,
      ...(restoredSwipe
        ? {
            swipes: restoredSwipe.swipes ?? [],
            activeSwipeIndex: restoredSwipe.activeSwipeIndex ?? 0,
          }
        : syncedSwipes
          ? { swipes: syncedSwipes.swipes, activeSwipeIndex: syncedSwipes.activeSwipeIndex }
          : {}),
    });
  }

  /**
   * Finalizes an abort that occurred before any SSE response body began streaming.
   *
   * @param reason - Recorded generation abort reason.
   * @param promptTokens - Optional counted prompt tokens when available.
   * @returns No return value.
   */
  finalizePreStreamAbort(reason: GenerationAbortReason, promptTokens?: number): void {
    if (this.terminal) return;
    this.terminal = true;
    const restoredSwipe = this.cleanupEmptyAssistantMessage();
    broadcastAbortedGeneration({
      chatId: this.chatId,
      messageId: this.assistantMessageId,
      generationId: this.generationId,
      reason,
      promptTokens: promptTokens ?? (this.promptTokensCount || undefined),
      contextSize: this.ctxSize,
      ...(restoredSwipe
        ? {
            fullContent: restoredSwipe.content,
            fullRawContent: restoredSwipe.rawContent,
            fullThinking: restoredSwipe.thinkingContent ?? "",
            swipes: restoredSwipe.swipes ?? [],
            activeSwipeIndex: restoredSwipe.activeSwipeIndex ?? 0,
          }
        : {}),
    });
  }

  /**
   * Finalizes a pre-stream failure (overflow error, HTTP non-2xx, or transport error).
   *
   * @param message - Human-readable error message for the client banner.
   * @returns No return value.
   */
  finalizePreStreamError(message: string): void {
    if (this.terminal) return;
    this.terminal = true;
    this.cleanupEmptyAssistantMessage();
    broadcast({
      type: "error",
      chatId: this.chatId,
      messageId: this.assistantMessageId,
      generationId: this.generationId,
      message,
    });
  }

  /**
   * Computes final thinking duration in ms, closing an open wall-clock timer
   * or falling back to `timings.predicted_ms` when thinking arrived in one chunk.
   *
   * @param timings - Completion timings reported by llama-server.
   * @returns Duration in milliseconds, or `undefined` when no thinking occurred.
   */
  private resolveFinalThinkingDurationMs(timings: LlamaTimings): number | undefined {
    if (this.thinkingStartedAt !== null && this.thinkingEndedAt === null) {
      this.thinkingEndedAt = Date.now();
    }
    if (this.thinkingStartedAt !== null) {
      return Math.max(0, (this.thinkingEndedAt ?? Date.now()) - this.thinkingStartedAt);
    }
    if (this.streamState.prevThinking) {
      return Math.max(0, timings.predicted_ms || 0);
    }
    return undefined;
  }

  /**
   * Builds the persisted `MessageMetrics` record including `thinkingSource`.
   *
   * @param timings - Completion timings.
   * @param stopReason - Terminal or tool-call stop reason.
   * @param thinkingDurationMs - Optional wall-clock thinking duration.
   * @returns Normalized `MessageMetrics`.
   */
  private buildMetrics(
    timings: LlamaTimings,
    stopReason: WsStopFrame["stopReason"],
    thinkingDurationMs: number | undefined,
  ) {
    return buildMessageMetrics(timings, this.promptTokensCount, {
      ...(thinkingDurationMs !== undefined ? { thinkingDurationMs } : {}),
      stopReason,
      ...(this.streamState.prevThinking
        ? {
            thinkingSource: this.streamState.usedNativeReasoning
              ? ("native" as const)
              : ("tags" as const),
          }
        : {}),
    });
  }
}
