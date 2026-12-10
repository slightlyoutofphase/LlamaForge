/**
 * @packageDocumentation
 * Per-store mutable runtime handles and pure transcript/frame reduction helpers
 * shared across the Zustand slices.
 */

import { buildMessageMetrics, readPromptCacheCounts } from "../../shared/generationMetrics";
import type {
  ChatMessage,
  LlamaServerStatus,
  WsFrame,
  WsPromptProgressFrame,
  WsTokenFrame,
} from "../../shared/types";
import {
  appendLogLinesWithTrimCount,
  appendLogLineWithTrimCount,
  enqueueLogLine as enqueueLogLineToStore,
  flushQueuedLogLines as flushQueuedLogLinesToStore,
  MAX_LOG_LINES,
} from "../logStore";
import type { AppState, GenerationStats, StoreGet, StoreSet } from "./types";

export { appendLogLinesWithTrimCount, appendLogLineWithTrimCount, MAX_LOG_LINES };

/** Maximum number of buffered WebSocket frames stored per non-active chat. */
const MAX_PENDING_CHAT_FRAMES = 64;
/** Maximum number of distinct non-active chats retained in `pendingChatFrames`. */
const MAX_BUFFERED_CHATS = 16;
/** Time-to-live (10 minutes) before unvisited background chat frame buffers expire. */
const PENDING_CHAT_FRAMES_TTL_MS = 10 * 60_000;

/**
 * Adds `chatId` to `unreadChatIds` only when not already present, preserving
 * array referential identity so sidebar subscribers skip redundant re-renders.
 *
 * @param unreadChatIds - Current unread chat ID array.
 * @param chatId - Chat ID that received background activity.
 * @returns Same array when already present, or a new array with `chatId` appended.
 */
export function addUnreadChatId(unreadChatIds: string[], chatId: string | undefined): string[] {
  if (!chatId || unreadChatIds.includes(chatId)) return unreadChatIds;
  return [...unreadChatIds, chatId];
}

/**
 * Removes `chatId` from `unreadChatIds` only when present, preserving array
 * referential identity when already absent.
 *
 * @param unreadChatIds - Current unread chat ID array.
 * @param chatId - Chat ID to mark as read.
 * @returns Same array when absent, or a filtered array without `chatId`.
 */
export function removeUnreadChatId(unreadChatIds: string[], chatId: string | undefined): string[] {
  if (!chatId || !unreadChatIds.includes(chatId)) return unreadChatIds;
  return unreadChatIds.filter((id) => id !== chatId);
}

/**
 * Finds the index of a message by `id`, scanning from the tail backward so
 * lookups targeting the active streaming assistant message complete in O(1).
 *
 * @param messages - Message list to scan.
 * @param messageId - Target message identifier.
 * @returns Matching index, or `-1` when not found.
 */
export function findMessageIndexFromTail(
  messages: readonly Pick<ChatMessage, "id">[],
  messageId: string,
): number {
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i]?.id === messageId) return i;
  }
  return -1;
}

/**
 * Selects the stable historical message list, returning `state.historicalMessages`
 * by reference while the tail assistant message is streaming and falling back to
 * `state.messages` otherwise (including direct `setState({ messages })` updates).
 *
 * @param state - Current Zustand application state.
 * @returns Stable prefix messages excluding an active streaming tail, or full `messages`.
 */
export function selectHistoricalMessages(state: AppState): readonly ChatMessage[] {
  const tail = state.streamingTailMessage;
  if (
    tail !== null &&
    state.messages.length > 0 &&
    state.messages[state.messages.length - 1] === tail &&
    state.historicalMessages.length === state.messages.length - 1
  ) {
    return state.historicalMessages;
  }
  return state.messages;
}

/**
 * Selects the active streaming tail message when paired with {@link selectHistoricalMessages}.
 *
 * @param state - Current Zustand application state.
 * @returns Active streaming assistant message at the tail of `messages`, or `null`.
 */
export function selectStreamingTailMessage(state: AppState): ChatMessage | null {
  const tail = state.streamingTailMessage;
  if (
    tail !== null &&
    state.messages.length > 0 &&
    state.messages[state.messages.length - 1] === tail &&
    state.historicalMessages.length === state.messages.length - 1
  ) {
    return tail;
  }
  return null;
}

/**
 * Computes the next monotonic message `position` for a client-synthesized message
 * so paginated windows on chats with >500 messages never assign a position smaller
 * than the oldest loaded position.
 *
 * @param messages - Currently loaded transcript window.
 * @param totalMessages - Total message count reported by the server.
 * @returns A position guaranteed to exceed every loaded message's position.
 */
export function nextMessagePosition(
  messages: readonly Pick<ChatMessage, "position">[],
  totalMessages: number,
): number {
  let maxPosition = -1;
  for (const message of messages) {
    if (Number.isFinite(message.position) && message.position > maxPosition) {
      maxPosition = message.position;
    }
  }
  return Math.max(messages.length, totalMessages, maxPosition + 1);
}

/**
 * Last non-optimistic message id in the loaded transcript window.
 *
 * Used so a send is rejected when the UI has diverged from the server history,
 * for example after an optimistic delete that never landed in the database.
 *
 * @param messages - Currently displayed transcript, oldest to newest.
 * @returns Persisted head id, or `null` when the client believes the chat is empty.
 */
export function persistedTranscriptHeadId(
  messages: readonly Pick<ChatMessage, "id">[],
): string | null {
  for (let i = messages.length - 1; i >= 0; i--) {
    const id = messages[i]?.id;
    if (id && !id.startsWith("temp-")) return id;
  }
  return null;
}

/**
 * Merges two adjacent token frames for the same message into a single compact frame.
 *
 * @param existing - Previously buffered token frame.
 * @param incoming - Newly arrived token frame for the same message.
 * @returns Compacted token frame preserving earliest offsets.
 */
export function compactTokenFrame(existing: WsTokenFrame, incoming: WsTokenFrame): WsTokenFrame {
  const hasExistingContent = existing.delta.length > 0;
  const hasExistingThinking = (existing.thinkingDelta?.length ?? 0) > 0;
  const tokensCached = incoming.tokensCached ?? existing.tokensCached;
  const promptTokens = incoming.promptTokens ?? existing.promptTokens;
  const contextSize = incoming.contextSize ?? existing.contextSize;
  const predictedTokens = incoming.predictedTokens ?? existing.predictedTokens;
  const tokensPerSecond = incoming.tokensPerSecond ?? existing.tokensPerSecond;
  const thinkingDurationMs = incoming.thinkingDurationMs ?? existing.thinkingDurationMs;
  return {
    ...incoming,
    delta: existing.delta + incoming.delta,
    thinkingDelta:
      incoming.thinkingDelta !== undefined || existing.thinkingDelta !== undefined
        ? (existing.thinkingDelta || "") + (incoming.thinkingDelta || "")
        : undefined,
    contentOffset: hasExistingContent ? existing.contentOffset : incoming.contentOffset,
    thinkingOffset: hasExistingThinking ? existing.thinkingOffset : incoming.thinkingOffset,
    ...(tokensCached !== undefined ? { tokensCached } : {}),
    ...(promptTokens !== undefined ? { promptTokens } : {}),
    ...(contextSize !== undefined ? { contextSize } : {}),
    ...(predictedTokens !== undefined ? { predictedTokens } : {}),
    ...(tokensPerSecond !== undefined ? { tokensPerSecond } : {}),
    ...(thinkingDurationMs !== undefined ? { thinkingDurationMs } : {}),
  };
}

/**
 * Checks whether an incoming WebSocket frame includes a concrete chat identifier.
 *
 * @param frame - Incoming WebSocket frame from the backend.
 * @returns `true` when the frame contains a non-empty `chatId` field.
 */
export function frameHasChatId(frame: WsFrame): frame is WsFrame & { chatId: string } {
  const chatIdValue = (frame as { chatId?: string }).chatId;
  return typeof chatIdValue === "string" && chatIdValue.length > 0;
}

/**
 * Joins buffered stream text onto a message loaded from persistence using exact
 * server-supplied character offsets so already-persisted prefixes are skipped
 * without corrupting coincidental repeated substrings (e.g. `"100"` + `"000"`).
 *
 * @param existing - Text already stored on the loaded message.
 * @param addition - Buffered delta for that field.
 * @param offset - Character offset where `addition` begins in the full stream, if provided.
 * @returns The message text with only the unseen tail appended.
 */
export function mergeBufferedText(existing: string, addition: string, offset?: number): string {
  if (!addition) return existing;
  if (!existing) return addition;
  if (typeof offset === "number" && Number.isInteger(offset) && offset >= 0) {
    if (offset <= existing.length) {
      const overlap = existing.length - offset;
      if (overlap >= addition.length) return existing;
      return existing + addition.slice(overlap);
    }
    return existing + addition;
  }
  if (addition.startsWith(existing)) return addition;
  return existing + addition;
}

/**
 * Result of replaying buffered WebSocket frames onto a freshly fetched chat snapshot.
 */
export interface AppliedPendingChatFramesResult {
  /** Reconciled message array with buffered deltas/messages/stops applied. */
  messages: ChatMessage[];
  /** Whether generation is still active after replaying the buffered frames. */
  stillGenerating: boolean;
  /** Whether generation is paused awaiting tool approval. */
  waitingForToolApproval: boolean;
  /** Active tool call ID awaiting user approval, if any. */
  pendingToolCallId: string | null;
  /** Net change in message count caused by buffered message/token/stop frames. */
  addedMessages: number;
  /** Restored generation ID when generation or tool approval is active. */
  generationId: string | null;
  /** Restored generation stats from buffered frames, if any arrived. */
  generationStats: GenerationStats | null;
}

/**
 * Mutable per-store runtime state shared across all slices of one Zustand store instance.
 * Encapsulating this in a factory ensures each store instance (including cache-busted test imports)
 * is completely isolated.
 */
export interface StoreRuntime {
  /** Active WebSocket connection, if any. */
  ws: WebSocket | null;
  /** Current exponential backoff delay in milliseconds. */
  currentReconnectDelay: number;
  /** Pending reconnect timeout handle, if scheduled. */
  reconnectTimer: number | null;
  /** Buffered chat-scoped WS frames awaiting chat load or reload completion. */
  pendingChatFrames: Map<string, WsFrame[]>;
  /** Guards against duplicate concurrent sendMessage requests. */
  sendInProgress: boolean;
  /** Monotonic token for chat load requests. */
  activeChatLoadRequestId: number;
  /** Chat ID currently performing an in-place same-chat HTTP reload, if any. */
  activeChatReloadingId: string | null;
  /** Request ID owning `activeChatReloadingId`. */
  activeChatReloadingRequestId: number | null;
  /** Most recently requested chat ID (used to ignore stale chat-load responses). */
  latestRequestedChatId: string | null;
  /** AbortController for the in-flight chat load request. */
  activeChatLoadController: AbortController | null;
  /** Monotonic token for model load requests. */
  activeLoadModelRequestId: number;
  /** AbortController for the active `/api/server/load` request or its dropped-request poll. */
  activeLoadModelController: AbortController | null;
  /** Monotonic token for "load older messages" pagination requests. */
  olderPageRequestId: number;
  /** True while one older-page request is waiting on the server. */
  olderPageInFlight: boolean;
  /** Chat id for the context-usage refresh coalesced into the current turn. */
  pendingContextUsageChatId: string | null | undefined;
  /** In-flight coalesced context-usage refresh, shared by callers in the same turn. */
  pendingContextUsage: Promise<void> | null;
  /** AbortController for the currently in-flight context-usage fetch. */
  activeContextUsageController: AbortController | null;
  /** Monotonic request counter guarding `/api/server/status` responses against stale overwrites. */
  activeServerStatusRequestId: number;
  /** Expected server status for the currently coalesced `/api/server/status` refresh. */
  pendingServerStatusHint: LlamaServerStatus | null;
  /** In-flight coalesced `/api/server/status` refresh promise. */
  pendingServerStatus: Promise<void> | null;
  /** In-flight coalesced `/api/runtime/usage` refresh promise. */
  pendingProcessUsage: Promise<void> | null;
  /** Whether a WebSocket connection has already opened at least once in this session. */
  hasConnectedOnce: boolean;
  /** Queued UI log lines awaiting animation-frame batch flush. */
  queuedLogLines: string[];
  /** Animation-frame handle for log batching. */
  liveLogFrameHandle: number | null;
  /** Timestamp of the latest buffered frame per chat ID for TTL eviction. */
  pendingChatFramesUpdatedAt: Map<string, number>;
  /** Queued live prompt-progress frames coalesced per animation frame. */
  queuedLivePromptProgressFrames: WsPromptProgressFrame[];
  /** Queued live token frames awaiting animation-frame batch flush. */
  queuedLiveTokenFrames: WsTokenFrame[];
  /** Animation-frame handle for token and prompt-progress batching. */
  liveTokenFrameHandle: number | null;
  /** Monotonic connection counter to ignore events from superseded sockets. */
  socketSerial: number;
  /** Epoch counter incremented whenever inbound generation frames are suppressed. */
  dropTokenEpoch: number;
  /** Epoch counter matching `dropTokenEpoch` when inbound generation frames are accepted. */
  acceptedTokenEpoch: number;
  /** Last timestamp any WebSocket frame arrived. */
  lastInboundAt: number;
  /** Client heartbeat timer ID. */
  heartbeatTimer: number | null;
  /** Dead-stream watchdog timer ID. */
  watchdogTimer: number | null;
  /** Bound Zustand `set` bound once store creation starts. */
  setState: StoreSet | null;
  /** Bound Zustand `get` bound once store creation starts. */
  getState: StoreGet | null;

  /** Returns whether inbound live token/tool frames are currently suppressed. */
  inboundGenerationSuppressed: () => boolean;
  /** Suppresses subsequent live token/tool frames until {@link releaseInboundGeneration}. */
  suppressInboundGeneration: () => void;
  /** Re-enables live token/tool frames. */
  releaseInboundGeneration: () => void;
  /** Returns whether a parsed WS frame should be dropped by the suppression fence. */
  shouldDropLiveFrame: (frame: WsFrame) => boolean;
  /** Stops heartbeat and watchdog socket timers. */
  clearSocketTimers: () => void;
  /** Buffers a chat-scoped frame for replay when that chat finishes loading. */
  bufferChatFrame: (frame: WsFrame) => void;
  /** Deletes any buffered WS frames and TTL metadata for `chatId`. */
  deletePendingChatFrames: (chatId: string) => void;
  /** Checks whether an async chat load still matches the latest requested chat. */
  isCurrentChatLoadRequest: (requestId: number, chatId: string) => boolean;
  /** Enqueues a formatted log line for batched store write. */
  enqueueLogLine: (line: string) => void;
  /** Flushes queued log lines immediately. */
  flushQueuedLogLines: () => void;
  /** Enqueues a live token frame for batched store write. */
  enqueueLiveTokenFrame: (frame: WsTokenFrame) => void;
  /** Enqueues a live prompt-progress frame for animation-frame coalesced store write. */
  enqueueLivePromptProgressFrame: (frame: WsPromptProgressFrame) => void;
  /** Flushes queued live token and prompt-progress frames immediately. */
  flushQueuedLiveTokenFrames: () => void;
  /** Discards all queued live token and prompt-progress frames without applying them. */
  clearQueuedLiveTokenFrames: () => void;
  /**
   * Cancels pending rAF token flushing and moves queued frames into `pendingChatFrames`
   * instead of dropping them when switching or reloading chats.
   *
   * @param discardChatId - Optional chat ID whose queued frames should be discarded rather than buffered.
   */
  drainQueuedLiveTokenFramesToBuffer: (discardChatId?: string | null) => void;
  /** Replays and clears buffered WS frames for `chatId` onto a freshly fetched snapshot. */
  applyPendingChatFrames: (
    chatId: string,
    messages: ChatMessage[],
    serverTotal?: number,
  ) => AppliedPendingChatFramesResult;
  /** Applies a single live prompt-progress frame onto store state. */
  reduceLivePromptProgressFrame: (state: AppState, frame: WsPromptProgressFrame) => AppState;
  /** Applies a single live token frame onto store state. */
  reduceLiveTokenFrame: (state: AppState, frame: WsTokenFrame) => AppState;
}

/**
 * Creates a fresh isolated {@link StoreRuntime} instance for a store.
 *
 * @returns Initialized runtime object with bound helper methods.
 */
export function createStoreRuntime(): StoreRuntime {
  const runtime: StoreRuntime = {
    ws: null,
    currentReconnectDelay: 2000,
    reconnectTimer: null,
    pendingChatFrames: new Map<string, WsFrame[]>(),
    pendingChatFramesUpdatedAt: new Map<string, number>(),
    sendInProgress: false,
    activeChatLoadRequestId: 0,
    activeChatReloadingId: null,
    activeChatReloadingRequestId: null,
    latestRequestedChatId: null,
    activeChatLoadController: null,
    activeLoadModelRequestId: 0,
    activeLoadModelController: null,
    olderPageRequestId: 0,
    olderPageInFlight: false,
    pendingContextUsageChatId: undefined,
    pendingContextUsage: null,
    activeContextUsageController: null,
    activeServerStatusRequestId: 0,
    pendingServerStatusHint: null,
    pendingServerStatus: null,
    pendingProcessUsage: null,
    hasConnectedOnce: false,
    queuedLogLines: [],
    liveLogFrameHandle: null,
    queuedLivePromptProgressFrames: [],
    queuedLiveTokenFrames: [],
    liveTokenFrameHandle: null,
    socketSerial: 0,
    dropTokenEpoch: 0,
    acceptedTokenEpoch: 0,
    lastInboundAt: 0,
    heartbeatTimer: null,
    watchdogTimer: null,
    setState: null,
    getState: null,

    inboundGenerationSuppressed() {
      return runtime.acceptedTokenEpoch !== runtime.dropTokenEpoch;
    },

    suppressInboundGeneration() {
      runtime.dropTokenEpoch += 1;
    },

    releaseInboundGeneration() {
      runtime.acceptedTokenEpoch = runtime.dropTokenEpoch;
    },

    shouldDropLiveFrame(frame: WsFrame) {
      if (!runtime.inboundGenerationSuppressed()) return false;
      return (
        frame.type === "token" ||
        frame.type === "prompt_progress" ||
        frame.type === "tool_call" ||
        frame.type === "tool_approval_state"
      );
    },

    clearSocketTimers() {
      if (runtime.heartbeatTimer !== null) {
        window.clearInterval(runtime.heartbeatTimer);
        runtime.heartbeatTimer = null;
      }
      if (runtime.watchdogTimer !== null) {
        window.clearInterval(runtime.watchdogTimer);
        runtime.watchdogTimer = null;
      }
    },

    bufferChatFrame(frame: WsFrame) {
      if (!frameHasChatId(frame)) return;
      const now = Date.now();
      for (const [bufferedChatId, updatedAt] of runtime.pendingChatFramesUpdatedAt) {
        if (now - updatedAt > PENDING_CHAT_FRAMES_TTL_MS) {
          runtime.pendingChatFrames.delete(bufferedChatId);
          runtime.pendingChatFramesUpdatedAt.delete(bufferedChatId);
        }
      }
      const queued = runtime.pendingChatFrames.get(frame.chatId) || [];
      // Promote this chatId to most-recently-updated for bounded LRU eviction.
      runtime.pendingChatFrames.delete(frame.chatId);
      runtime.pendingChatFramesUpdatedAt.delete(frame.chatId);
      if (frame.type === "token") {
        const last = queued[queued.length - 1];
        if (last?.type === "token" && last.messageId === frame.messageId) {
          queued[queued.length - 1] = compactTokenFrame(last, frame);
          runtime.pendingChatFrames.set(frame.chatId, queued);
          runtime.pendingChatFramesUpdatedAt.set(frame.chatId, now);
          return;
        }
      }
      if (frame.type === "prompt_progress") {
        const last = queued[queued.length - 1];
        if (last?.type === "prompt_progress" && last.messageId === frame.messageId) {
          queued[queued.length - 1] = frame;
          runtime.pendingChatFrames.set(frame.chatId, queued);
          runtime.pendingChatFramesUpdatedAt.set(frame.chatId, now);
          return;
        }
      }
      queued.push(frame);
      if (queued.length > MAX_PENDING_CHAT_FRAMES) {
        queued.splice(0, queued.length - MAX_PENDING_CHAT_FRAMES);
      }
      runtime.pendingChatFrames.set(frame.chatId, queued);
      runtime.pendingChatFramesUpdatedAt.set(frame.chatId, now);
      while (runtime.pendingChatFrames.size > MAX_BUFFERED_CHATS) {
        const oldestChatId = runtime.pendingChatFrames.keys().next().value;
        if (oldestChatId === undefined) break;
        runtime.pendingChatFrames.delete(oldestChatId);
        runtime.pendingChatFramesUpdatedAt.delete(oldestChatId);
      }
    },

    deletePendingChatFrames(chatId: string) {
      runtime.pendingChatFrames.delete(chatId);
      runtime.pendingChatFramesUpdatedAt.delete(chatId);
    },

    isCurrentChatLoadRequest(requestId: number, chatId: string) {
      return (
        requestId === runtime.activeChatLoadRequestId && runtime.latestRequestedChatId === chatId
      );
    },

    flushQueuedLogLines() {
      flushQueuedLogLinesToStore();
    },

    enqueueLogLine(line: string) {
      enqueueLogLineToStore(line);
    },

    reduceLivePromptProgressFrame(state: AppState, frame: WsPromptProgressFrame): AppState {
      if (frame.chatId && frame.chatId !== state.currentChatId) {
        runtime.bufferChatFrame(frame);
        const nextUnread = addUnreadChatId(state.unreadChatIds, frame.chatId);
        return nextUnread === state.unreadChatIds ? state : { ...state, unreadChatIds: nextUnread };
      }
      if (frame.chatId && runtime.activeChatReloadingId === frame.chatId) {
        runtime.bufferChatFrame(frame);
      }
      if (state.isSyncingHistory) return state;
      return {
        ...state,
        isGenerating: true,
        isWaitingForToolApproval: false,
        pendingToolCallId: null,
        currentGenerationId: frame.generationId ?? state.currentGenerationId,
        generationStats: {
          tokensCached: frame.cache,
          tokensEvaluated: frame.total,
          promptTokens: frame.total,
          promptProgressProcessed: frame.processed,
          promptProgressTotal: frame.total,
          contextSize: frame.contextSize ?? state.generationStats?.contextSize ?? 0,
        },
      };
    },

    reduceLiveTokenFrame(state: AppState, frame: WsTokenFrame): AppState {
      if (frame.chatId && frame.chatId !== state.currentChatId) {
        runtime.bufferChatFrame(frame);
        const nextUnread = addUnreadChatId(state.unreadChatIds, frame.chatId);
        return nextUnread === state.unreadChatIds ? state : { ...state, unreadChatIds: nextUnread };
      }
      if (frame.chatId && runtime.activeChatReloadingId === frame.chatId) {
        runtime.bufferChatFrame(frame);
      }
      if (state.isSyncingHistory) return state;

      let targetIndex = findMessageIndexFromTail(state.messages, frame.messageId);
      let addedMessage = false;
      if (targetIndex < 0) {
        if (!state.isGenerating || frame.chatId !== state.currentChatId) return state;
        addedMessage = true;
        targetIndex = state.messages.length;
      }

      const messages = state.messages.slice();
      if (addedMessage) {
        messages.push({
          id: frame.messageId,
          chatId: frame.chatId,
          role: "assistant",
          content: "",
          rawContent: "",
          position: nextMessagePosition(messages, state.totalMessages),
          createdAt: Date.now(),
        });
      }

      const thinkingDurationMs =
        frame.thinkingDurationMs ?? state.generationStats?.thinkingDurationMs;
      const totalPredicted =
        typeof frame.predictedTokens === "number"
          ? frame.predictedTokens
          : state.generationStats?.totalPredicted;
      const tokensPerSecond =
        typeof frame.tokensPerSecond === "number"
          ? frame.tokensPerSecond
          : state.generationStats?.tokensPerSecond;
      const stats: GenerationStats = {
        tokensCached: frame.tokensCached ?? state.generationStats?.tokensCached ?? 0,
        ...(totalPredicted !== undefined ? { totalPredicted } : {}),
        tokensEvaluated:
          typeof frame.promptTokens === "number" && frame.promptTokens > 0
            ? frame.promptTokens
            : (state.generationStats?.tokensEvaluated ?? 0),
        promptTokens: frame.promptTokens ?? state.generationStats?.promptTokens ?? 0,
        contextSize: frame.contextSize ?? state.generationStats?.contextSize ?? 0,
        ...(tokensPerSecond !== undefined ? { tokensPerSecond } : {}),
        stopReason: state.generationStats?.stopReason,
        ...(thinkingDurationMs !== undefined ? { thinkingDurationMs } : {}),
      };
      const nextMsg = { ...messages[targetIndex] } as ChatMessage;
      nextMsg.content += frame.delta;
      nextMsg.rawContent += frame.delta;
      if (frame.thinkingDelta !== undefined) {
        nextMsg.thinkingContent = (nextMsg.thinkingContent || "") + frame.thinkingDelta;
      }
      if (frame.thinkingDurationMs !== undefined) {
        nextMsg.metrics = {
          predictedTokens: nextMsg.metrics?.predictedTokens ?? 0,
          tokensPerSecond: nextMsg.metrics?.tokensPerSecond ?? 0,
          promptTokens: nextMsg.metrics?.promptTokens ?? 0,
          promptTokensPerSecond: nextMsg.metrics?.promptTokensPerSecond ?? 0,
          cachedPromptTokens: nextMsg.metrics?.cachedPromptTokens ?? 0,
          evaluatedPromptTokens: nextMsg.metrics?.evaluatedPromptTokens ?? 0,
          ...nextMsg.metrics,
          thinkingDurationMs: frame.thinkingDurationMs,
        };
      }
      messages[targetIndex] = nextMsg;

      const isTailAssistant = targetIndex === messages.length - 1 && nextMsg.role === "assistant";
      let historicalMessages = state.historicalMessages;
      let streamingTailMessage: ChatMessage | null = null;
      if (isTailAssistant) {
        streamingTailMessage = nextMsg;
        if (
          addedMessage ||
          state.streamingTailMessage === null ||
          state.historicalMessages.length !== messages.length - 1 ||
          state.messages[messages.length - 1] !== state.streamingTailMessage
        ) {
          historicalMessages = messages.slice(0, -1);
        }
      } else {
        historicalMessages = [];
      }

      return {
        ...state,
        messages,
        historicalMessages,
        streamingTailMessage,
        totalMessages: addedMessage
          ? Math.max(messages.length, state.totalMessages + 1)
          : state.totalMessages,
        isGenerating: true,
        isWaitingForToolApproval: false,
        pendingToolCallId: null,
        generationStats: stats,
        currentGenerationId: frame.generationId ?? state.currentGenerationId,
      };
    },

    clearQueuedLiveTokenFrames() {
      if (runtime.liveTokenFrameHandle !== null && typeof cancelAnimationFrame === "function") {
        cancelAnimationFrame(runtime.liveTokenFrameHandle);
      }
      runtime.liveTokenFrameHandle = null;
      runtime.queuedLivePromptProgressFrames.length = 0;
      runtime.queuedLiveTokenFrames.length = 0;
    },

    drainQueuedLiveTokenFramesToBuffer(discardChatId?: string | null) {
      if (runtime.liveTokenFrameHandle !== null && typeof cancelAnimationFrame === "function") {
        cancelAnimationFrame(runtime.liveTokenFrameHandle);
      }
      runtime.liveTokenFrameHandle = null;
      const queuedProgress = runtime.queuedLivePromptProgressFrames.splice(0);
      for (const frame of queuedProgress) {
        if (discardChatId && frame.chatId === discardChatId) continue;
        runtime.bufferChatFrame(frame);
      }
      const queued = runtime.queuedLiveTokenFrames.splice(0);
      for (const frame of queued) {
        if (discardChatId && frame.chatId === discardChatId) continue;
        runtime.bufferChatFrame(frame);
      }
    },

    flushQueuedLiveTokenFrames() {
      if (runtime.liveTokenFrameHandle !== null && typeof cancelAnimationFrame === "function") {
        cancelAnimationFrame(runtime.liveTokenFrameHandle);
      }
      runtime.liveTokenFrameHandle = null;
      const progressBatch = runtime.queuedLivePromptProgressFrames.splice(0);
      const tokenBatch = runtime.queuedLiveTokenFrames.splice(0);
      if (
        (progressBatch.length === 0 && tokenBatch.length === 0) ||
        runtime.inboundGenerationSuppressed() ||
        !runtime.setState
      ) {
        return;
      }
      runtime.setState((state) => {
        let next = state;
        for (let i = 0; i < progressBatch.length; i++) {
          const frame = progressBatch[i];
          if (frame) next = runtime.reduceLivePromptProgressFrame(next, frame);
        }
        for (let i = 0; i < tokenBatch.length; i++) {
          const frame = tokenBatch[i];
          if (frame) next = runtime.reduceLiveTokenFrame(next, frame);
        }
        return next;
      });
    },

    enqueueLivePromptProgressFrame(frame: WsPromptProgressFrame) {
      const existingIndex = runtime.queuedLivePromptProgressFrames.findIndex(
        (queued) => queued.chatId === frame.chatId && queued.messageId === frame.messageId,
      );
      if (existingIndex >= 0) {
        runtime.queuedLivePromptProgressFrames[existingIndex] = frame;
      } else {
        runtime.queuedLivePromptProgressFrames.push(frame);
      }
      if (runtime.liveTokenFrameHandle !== null) return;
      const immediate =
        typeof requestAnimationFrame !== "function" ||
        Boolean((globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT);
      if (immediate) {
        runtime.flushQueuedLiveTokenFrames();
        return;
      }
      runtime.liveTokenFrameHandle = requestAnimationFrame(() => {
        runtime.liveTokenFrameHandle = null;
        runtime.flushQueuedLiveTokenFrames();
      });
    },

    enqueueLiveTokenFrame(frame: WsTokenFrame) {
      const lastIndex = runtime.queuedLiveTokenFrames.length - 1;
      const last = lastIndex >= 0 ? runtime.queuedLiveTokenFrames[lastIndex] : undefined;
      if (last && last.chatId === frame.chatId && last.messageId === frame.messageId) {
        runtime.queuedLiveTokenFrames[lastIndex] = compactTokenFrame(last, frame);
      } else {
        runtime.queuedLiveTokenFrames.push(frame);
      }
      if (runtime.liveTokenFrameHandle !== null) return;
      const immediate =
        typeof requestAnimationFrame !== "function" ||
        Boolean((globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT);
      if (immediate) {
        runtime.flushQueuedLiveTokenFrames();
        return;
      }
      runtime.liveTokenFrameHandle = requestAnimationFrame(() => {
        runtime.liveTokenFrameHandle = null;
        runtime.flushQueuedLiveTokenFrames();
      });
    },

    applyPendingChatFrames(
      chatId: string,
      messages: ChatMessage[],
      serverTotal = messages.length,
    ): AppliedPendingChatFramesResult {
      const pending = runtime.pendingChatFrames.get(chatId);
      if (!pending?.length) {
        return {
          messages,
          stillGenerating: false,
          waitingForToolApproval: false,
          pendingToolCallId: null,
          addedMessages: 0,
          generationId: null,
          generationStats: null,
        };
      }

      const nextMessages = [...messages];
      let addedMessages = 0;
      let sawTokens = false;
      let sawStop = false;
      let awaitingToolFollowUp = false;
      let waitingForToolApproval = false;
      let pendingToolCallId: string | null = null;
      let restoredGenerationId: string | null = null;
      let generationStats = null as GenerationStats | null;

      for (const frame of pending) {
        if (
          "generationId" in frame &&
          typeof frame.generationId === "string" &&
          frame.generationId
        ) {
          restoredGenerationId = frame.generationId;
        }
        if (frame.type === "message") {
          if (!nextMessages.some((m) => m.id === frame.message.id)) {
            nextMessages.push(frame.message);
            addedMessages += 1;
          }
        }
        if (frame.type === "prompt_progress") {
          sawTokens = true;
          sawStop = false;
          waitingForToolApproval = false;
          pendingToolCallId = null;
          generationStats = {
            tokensCached: frame.cache,
            tokensEvaluated: frame.total,
            promptTokens: frame.total,
            promptProgressProcessed: frame.processed,
            promptProgressTotal: frame.total,
            contextSize: frame.contextSize ?? generationStats?.contextSize ?? 0,
          };
        }
        if (frame.type === "token") {
          sawTokens = true;
          sawStop = false;
          waitingForToolApproval = false;
          pendingToolCallId = null;
          let idx = nextMessages.findIndex((m) => m.id === frame.messageId);
          if (idx < 0) {
            nextMessages.push({
              id: frame.messageId,
              chatId,
              role: "assistant",
              content: "",
              rawContent: "",
              position: nextMessagePosition(nextMessages, serverTotal + addedMessages),
              createdAt: Date.now(),
            });
            idx = nextMessages.length - 1;
            addedMessages += 1;
          }
          const message = { ...nextMessages[idx] } as ChatMessage;
          message.content = mergeBufferedText(message.content, frame.delta, frame.contentOffset);
          message.rawContent = mergeBufferedText(
            message.rawContent || "",
            frame.delta,
            frame.contentOffset,
          );
          if (frame.thinkingDelta !== undefined) {
            message.thinkingContent = mergeBufferedText(
              message.thinkingContent || "",
              frame.thinkingDelta,
              frame.thinkingOffset,
            );
          }
          if (frame.thinkingDurationMs !== undefined) {
            message.metrics = {
              predictedTokens: message.metrics?.predictedTokens ?? 0,
              tokensPerSecond: message.metrics?.tokensPerSecond ?? 0,
              promptTokens: message.metrics?.promptTokens ?? 0,
              promptTokensPerSecond: message.metrics?.promptTokensPerSecond ?? 0,
              cachedPromptTokens: message.metrics?.cachedPromptTokens ?? 0,
              evaluatedPromptTokens: message.metrics?.evaluatedPromptTokens ?? 0,
              ...message.metrics,
              thinkingDurationMs: frame.thinkingDurationMs,
            };
          }
          nextMessages[idx] = message;

          const thinkingDurationMs: number | undefined =
            frame.thinkingDurationMs ?? generationStats?.thinkingDurationMs;
          const totalPredicted: number | undefined =
            typeof frame.predictedTokens === "number"
              ? frame.predictedTokens
              : generationStats?.totalPredicted;
          const tokensPerSecond: number | undefined =
            typeof frame.tokensPerSecond === "number"
              ? frame.tokensPerSecond
              : generationStats?.tokensPerSecond;
          generationStats = {
            tokensCached: frame.tokensCached ?? generationStats?.tokensCached ?? 0,
            ...(totalPredicted !== undefined ? { totalPredicted } : {}),
            tokensEvaluated:
              typeof frame.promptTokens === "number" && frame.promptTokens > 0
                ? frame.promptTokens
                : (generationStats?.tokensEvaluated ?? 0),
            promptTokens: frame.promptTokens ?? generationStats?.promptTokens ?? 0,
            contextSize: frame.contextSize ?? generationStats?.contextSize ?? 0,
            ...(tokensPerSecond !== undefined ? { tokensPerSecond } : {}),
            ...(generationStats?.stopReason !== undefined
              ? { stopReason: generationStats.stopReason }
              : {}),
            ...(thinkingDurationMs !== undefined ? { thinkingDurationMs } : {}),
          };
        }
        if (frame.type === "stop") {
          if (frame.stopReason === "tool_calls") {
            awaitingToolFollowUp = true;
          } else {
            sawStop = true;
            awaitingToolFollowUp = false;
            restoredGenerationId = null;
          }
          waitingForToolApproval = false;
          pendingToolCallId = null;

          const messageMetrics = buildMessageMetrics(
            frame.timings,
            frame.promptTokens ?? generationStats?.promptTokens ?? 0,
            {
              thinkingDurationMs: frame.thinkingDurationMs,
              stopReason: frame.stopReason,
            },
          );
          const idx = nextMessages.findIndex((m) => m.id === frame.messageId);
          const incomingContent = frame.fullContent ?? "";
          const incomingThinking = frame.fullThinking ?? "";
          if (idx >= 0) {
            const existing = nextMessages[idx];
            const removeEmptyCancel =
              frame.stopReason === "cancelled" &&
              incomingContent.length === 0 &&
              incomingThinking.length === 0 &&
              existing?.role === "assistant" &&
              existing.content.length === 0 &&
              !existing.thinkingContent;
            if (removeEmptyCancel) {
              nextMessages.splice(idx, 1);
              addedMessages -= 1;
            } else if (existing) {
              const message = { ...existing };
              if (frame.fullContent !== undefined) message.content = frame.fullContent;
              if (frame.fullRawContent !== undefined) message.rawContent = frame.fullRawContent;
              if (frame.fullThinking !== undefined) message.thinkingContent = frame.fullThinking;
              message.metrics = messageMetrics;
              nextMessages[idx] = message;
            }
          } else if (!(
            frame.stopReason === "cancelled" &&
            incomingContent.length === 0 &&
            incomingThinking.length === 0
          )) {
            nextMessages.push({
              id: frame.messageId,
              chatId,
              role: "assistant",
              content: frame.fullContent ?? "",
              rawContent: frame.fullRawContent ?? frame.fullContent ?? "",
              thinkingContent: frame.fullThinking,
              metrics: messageMetrics,
              position: nextMessagePosition(nextMessages, serverTotal + addedMessages),
              createdAt: Date.now(),
            });
            addedMessages += 1;
          }

          const cacheCounts = readPromptCacheCounts(frame.timings);
          generationStats = {
            tokensCached: cacheCounts.cachedPromptTokens,
            totalPredicted: frame.timings.predicted_n,
            tokensEvaluated: cacheCounts.evaluatedPromptTokens,
            promptTokens: frame.promptTokens ?? generationStats?.promptTokens ?? 0,
            contextSize: frame.contextSize ?? generationStats?.contextSize ?? 0,
            tokensPerSecond: messageMetrics.tokensPerSecond,
            promptTokensPerSecond: messageMetrics.promptTokensPerSecond,
            stopReason: frame.stopReason,
          };
        }
        if (frame.type === "tool_call") {
          const idx = nextMessages.findIndex((m) => m.id === frame.messageId);
          const hadToolCalls = idx >= 0 && Boolean(nextMessages[idx]?.toolCallsJson);
          if (idx >= 0) {
            const message = { ...nextMessages[idx] } as ChatMessage;
            message.toolCallsJson = JSON.stringify(frame.toolCalls);
            nextMessages[idx] = message;
          } else {
            nextMessages.push({
              id: frame.messageId,
              chatId,
              role: "assistant",
              content: "",
              rawContent: "",
              toolCallsJson: JSON.stringify(frame.toolCalls),
              position: nextMessagePosition(nextMessages, serverTotal + addedMessages),
              createdAt: Date.now(),
            });
            addedMessages += 1;
          }
          if (!hadToolCalls) {
            waitingForToolApproval = true;
            pendingToolCallId = pendingToolCallId ?? frame.toolCalls[0]?.id ?? null;
          }
        }
        if (frame.type === "tool_approval_state") {
          waitingForToolApproval = frame.pending;
          pendingToolCallId = frame.pending ? (frame.toolCallId ?? pendingToolCallId) : null;
          if (!frame.pending && frame.resumeGeneration) {
            awaitingToolFollowUp = true;
          }
        }
        if (frame.type === "error") {
          sawStop = true;
          awaitingToolFollowUp = false;
          waitingForToolApproval = false;
          pendingToolCallId = null;
          restoredGenerationId = null;
        }
      }

      runtime.pendingChatFrames.delete(chatId);
      runtime.pendingChatFramesUpdatedAt.delete(chatId);
      const stillGenerating =
        !sawStop && !waitingForToolApproval && (sawTokens || awaitingToolFollowUp);
      return {
        messages: nextMessages,
        stillGenerating,
        waitingForToolApproval,
        pendingToolCallId: waitingForToolApproval ? pendingToolCallId : null,
        addedMessages,
        generationId: stillGenerating || waitingForToolApproval ? restoredGenerationId : null,
        generationStats,
      };
    },
  };

  return runtime;
}
