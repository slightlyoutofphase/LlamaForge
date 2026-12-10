/**
 * @packageDocumentation
 * Store slice managing WebSocket connection lifecycle, heartbeats, watchdogs,
 * and inbound server frame dispatch.
 */

import { buildMessageMetrics, readPromptCacheCounts } from "../../shared/generationMetrics";
import type { ChatMessage, WsFrame } from "../../shared/types";
import { logError, logInfo } from "../logger";
import { queryClient } from "../queryClient";
import { queryKeys } from "../queryKeys";
import { nextMessagePosition, type StoreRuntime } from "./runtime";
import type { AppSliceCreator, AppState, WsSlice } from "./types";

const MAX_RECONNECT_DELAY = 30000;
const CLIENT_HEARTBEAT_MS = 10_000;
const INBOUND_WATCHDOG_MS = 45_000;
const WATCHDOG_POLL_MS = 5_000;

/**
 * Starts a window interval and detaches it from the test runner when the host allows it.
 *
 * @param callback - Function invoked on each tick.
 * @param intervalMs - Delay between ticks in milliseconds.
 * @returns The timer id passed to `clearInterval`.
 */
function scheduleInterval(callback: () => void, intervalMs: number): number {
  const id = window.setInterval(callback, intervalMs);
  const timer = id as unknown as { unref?: () => void };
  if (typeof timer === "object" && timer !== null && typeof timer.unref === "function") {
    timer.unref();
  }
  return id;
}

/**
 * Creates the WebSocket connection and inbound frame routing slice.
 *
 * @param runtime - Per-store runtime handles for socket, timers, and frame buffers.
 * @returns Zustand slice creator for {@link WsSlice}.
 */
export function createWsSlice(runtime: StoreRuntime): AppSliceCreator<WsSlice> {
  return (set, get) => ({
    isConnected: false,
    shouldReconnect: true,

    reloadServerBackedClientState: async (options) => {
      const shouldInvalidateQueries = options?.invalidateQueries ?? true;
      const chatId = get().currentChatId;
      set({
        isGenerating: false,
        isWaitingForToolApproval: false,
        pendingToolCallId: null,
        currentGenerationId: null,
        loadedModel: null,
        loadedConfig: null,
      });
      void get().fetchModels();
      // fetchServerStatus refreshes process usage once server status is resolved.
      void get().fetchServerStatus();
      void get().fetchHardware();
      if (shouldInvalidateQueries) {
        void queryClient.invalidateQueries({ queryKey: queryKeys.presetsLoad() });
        void queryClient.invalidateQueries({ queryKey: queryKeys.presetsInference() });
        void queryClient.invalidateQueries({ queryKey: queryKeys.presetsSystem() });
        void queryClient.invalidateQueries({ queryKey: queryKeys.tools() });
        void queryClient.invalidateQueries({ queryKey: queryKeys.loras() });
        void queryClient.invalidateQueries({ queryKey: queryKeys.settings() });
        void queryClient.invalidateQueries({ queryKey: ["chats"] });
      }
      if (chatId) {
        void get().loadChat(chatId);
      }
    },

    connectWs: (manual = true) => {
      if (!manual && !get().shouldReconnect) return;
      if (
        runtime.ws &&
        (runtime.ws.readyState === WebSocket.OPEN || runtime.ws.readyState === WebSocket.CONNECTING)
      ) {
        return;
      }

      if (runtime.reconnectTimer !== null) {
        window.clearTimeout(runtime.reconnectTimer);
        runtime.reconnectTimer = null;
      }

      set({ shouldReconnect: true });

      const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      const wsUrl = `${protocol}//${window.location.host}/ws`;

      const socket = new WebSocket(wsUrl);
      const serial = ++runtime.socketSerial;
      runtime.ws = socket;

      socket.onopen = () => {
        if (serial !== runtime.socketSerial) return;
        runtime.currentReconnectDelay = 2000;
        runtime.lastInboundAt = Date.now();
        // Release any inbound generation fence set by a prior watchdog or disconnect
        // so resumed streams and tool approvals are accepted on the new socket.
        runtime.releaseInboundGeneration();
        runtime.clearSocketTimers();
        runtime.heartbeatTimer = scheduleInterval(() => {
          if (serial !== runtime.socketSerial || socket.readyState !== WebSocket.OPEN) return;
          try {
            socket.send(JSON.stringify({ type: "heartbeat" }));
          } catch {
            // The socket is already closing.
          }
        }, CLIENT_HEARTBEAT_MS);
        runtime.watchdogTimer = scheduleInterval(() => {
          if (serial !== runtime.socketSerial) return;
          const state = get();
          if (!state.isGenerating && !state.isWaitingForToolApproval) return;
          if (Date.now() - runtime.lastInboundAt < INBOUND_WATCHDOG_MS) return;
          runtime.suppressInboundGeneration();
          try {
            if (socket.readyState === WebSocket.OPEN) {
              socket.send(JSON.stringify({ type: "session_close" }));
            }
          } catch {
            // The socket is already closing.
          }
          set({
            isGenerating: false,
            isWaitingForToolApproval: false,
            pendingToolCallId: null,
            currentGenerationId: null,
            isConnected: false,
            errorMessage: "Lost contact with LlamaForge while a response was still streaming.",
            errorActionLabel: "Reconnect",
            errorAction: () => get().connectWs(),
          });
          if (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING) {
            socket.close(4000, "Inbound watchdog");
          }
        }, WATCHDOG_POLL_MS);
        const isReconnect = runtime.hasConnectedOnce;
        runtime.hasConnectedOnce = true;
        set({ isConnected: true, errorMessage: null, errorActionLabel: null, errorAction: null });
        logInfo("WS connected");
        void get().reloadServerBackedClientState({ invalidateQueries: isReconnect });
      };

      socket.onerror = () => {
        if (serial !== runtime.socketSerial) return;
        set({
          isConnected: false,
          isGenerating: false,
          isWaitingForToolApproval: false,
          pendingToolCallId: null,
          currentGenerationId: null,
          errorMessage: "WebSocket connection error.",
          errorActionLabel: "Retry",
          errorAction: () => get().connectWs(),
        });
      };

      socket.onclose = () => {
        if (serial !== runtime.socketSerial) return;
        const shouldReconnect = get().shouldReconnect;
        if (runtime.ws === socket) runtime.ws = null;
        runtime.clearSocketTimers();
        set({
          isConnected: false,
          isGenerating: false,
          isWaitingForToolApproval: false,
          pendingToolCallId: null,
          currentGenerationId: null,
        });
        if (shouldReconnect) {
          set({
            errorMessage: `WebSocket disconnected. Reconnecting in ${runtime.currentReconnectDelay / 1000}s...`,
            errorActionLabel: "Retry",
            errorAction: () => get().connectWs(),
          });
          logInfo(`WS disconnected, reconnecting in ${runtime.currentReconnectDelay}ms...`);
          runtime.reconnectTimer = window.setTimeout(() => {
            runtime.reconnectTimer = null;
            get().connectWs(false);
          }, runtime.currentReconnectDelay);
          runtime.currentReconnectDelay = Math.min(
            runtime.currentReconnectDelay * 1.5,
            MAX_RECONNECT_DELAY,
          );
        } else {
          set({ errorMessage: null, errorActionLabel: null, errorAction: null });
        }
      };

      socket.onmessage = (event) => {
        if (serial !== runtime.socketSerial) return;
        let frame: WsFrame;
        try {
          frame = JSON.parse(event.data) as WsFrame;
        } catch (err) {
          logError("Failed to parse WS message", err);
          return;
        }
        runtime.lastInboundAt = Date.now();
        if (frame.type === "heartbeat") return;
        if (frame.type !== "token") runtime.flushQueuedLiveTokenFrames();
        if (runtime.shouldDropLiveFrame(frame)) return;

        try {
          if (frame.type === "server_status") {
            const prevState = get();
            const prevStatus = prevState.serverStatus;
            const prevLoadedModel = prevState.loadedModel;
            if (frame.status === "idle") {
              runtime.clearQueuedLiveTokenFrames();
              if (
                prevState.isGenerating ||
                prevState.isWaitingForToolApproval ||
                prevState.currentGenerationId
              ) {
                runtime.suppressInboundGeneration();
              }
            }
            set(() => {
              const updates: Partial<AppState> = { serverStatus: frame.status };
              if (frame.status !== "loading") {
                updates.loadProgress = null;
                updates.loadProgressStage = null;
                updates.loadProgressDetail = null;
              }
              if (frame.status === "idle") {
                updates.isGenerating = false;
                updates.isWaitingForToolApproval = false;
                updates.pendingToolCallId = null;
                updates.currentGenerationId = null;
                updates.errorMessage = null;
                updates.loadedConfig = null;
                updates.loadedModel = null;
              }
              return updates;
            });
            if (
              frame.status !== prevStatus ||
              (frame.status === "running" && prevLoadedModel === null)
            ) {
              void get().fetchServerStatus();
            }
          } else if (frame.type === "load_progress") {
            set({
              loadProgress: typeof frame.progress === "number" ? frame.progress : null,
              loadProgressStage: frame.stage,
              loadProgressDetail: frame.detail ?? null,
            });
          } else if (frame.type === "log") {
            runtime.enqueueLogLine(`[${frame.level}] ${frame.body}`);
          } else if (frame.type === "prompt_progress") {
            set((state) => {
              if (frame.chatId && frame.chatId !== state.currentChatId) {
                runtime.bufferChatFrame(frame);
                return {
                  ...state,
                  unreadChatIds: [...new Set([...state.unreadChatIds, frame.chatId])],
                };
              }
              if (frame.chatId && runtime.activeChatReloadingId === frame.chatId) {
                runtime.bufferChatFrame(frame);
              }
              if (state.isSyncingHistory) return state;
              return {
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
            });
          } else if (frame.type === "token") {
            runtime.enqueueLiveTokenFrame(frame);
          } else if (frame.type === "stop") {
            set((state) => {
              if (frame.chatId && frame.chatId !== state.currentChatId) {
                runtime.bufferChatFrame(frame);
                return {
                  ...state,
                  unreadChatIds: [...new Set([...state.unreadChatIds, frame.chatId])],
                };
              }
              if (frame.chatId && runtime.activeChatReloadingId === frame.chatId) {
                runtime.bufferChatFrame(frame);
              }
              if (state.isSyncingHistory) {
                return {
                  isGenerating: false,
                  isWaitingForToolApproval: false,
                  pendingToolCallId: null,
                  currentGenerationId: null,
                };
              }
              const nextMessages = [...state.messages];
              const targetIndex = nextMessages.findIndex((m) => m.id === frame.messageId);
              let removedEmptyAssistant = false;
              let addedAssistant = false;
              const messageMetrics = buildMessageMetrics(
                frame.timings,
                frame.promptTokens ?? state.generationStats?.promptTokens ?? 0,
                {
                  thinkingDurationMs: frame.thinkingDurationMs,
                  stopReason: frame.stopReason,
                },
              );
              if (targetIndex >= 0) {
                const existing = nextMessages[targetIndex];
                const incomingContent = frame.fullContent ?? "";
                const incomingThinking = frame.fullThinking ?? "";
                const removeEmptyCancel =
                  frame.stopReason === "cancelled" &&
                  incomingContent.length === 0 &&
                  incomingThinking.length === 0 &&
                  existing?.role === "assistant" &&
                  existing.content.length === 0 &&
                  !existing.thinkingContent;
                if (removeEmptyCancel) {
                  nextMessages.splice(targetIndex, 1);
                  removedEmptyAssistant = true;
                } else if (existing) {
                  const nextMsg = { ...existing };
                  if (frame.fullContent !== undefined) nextMsg.content = frame.fullContent;
                  if (frame.fullRawContent !== undefined) nextMsg.rawContent = frame.fullRawContent;
                  if (frame.fullThinking !== undefined)
                    nextMsg.thinkingContent = frame.fullThinking;
                  if (frame.swipes !== undefined) {
                    if (frame.swipes.length > 0) {
                      nextMsg.swipes = frame.swipes;
                      nextMsg.activeSwipeIndex = frame.activeSwipeIndex ?? 0;
                    } else {
                      delete nextMsg.swipes;
                      delete nextMsg.activeSwipeIndex;
                    }
                  }
                  nextMsg.metrics = messageMetrics;
                  nextMessages[targetIndex] = nextMsg;
                }
              } else if (
                state.isGenerating &&
                !(
                  frame.stopReason === "cancelled" &&
                  (frame.fullContent ?? "").length === 0 &&
                  (frame.fullThinking ?? "").length === 0
                )
              ) {
                nextMessages.push({
                  id: frame.messageId,
                  chatId: frame.chatId,
                  role: "assistant",
                  content: frame.fullContent ?? "",
                  rawContent: frame.fullRawContent ?? frame.fullContent ?? "",
                  thinkingContent: frame.fullThinking,
                  metrics: messageMetrics,
                  position: nextMessagePosition(nextMessages, state.totalMessages),
                  createdAt: Date.now(),
                });
                addedAssistant = true;
              }
              const cacheCounts = readPromptCacheCounts(frame.timings);
              const followUpAfterTools = frame.stopReason === "tool_calls";
              return {
                isGenerating: followUpAfterTools,
                isWaitingForToolApproval: false,
                pendingToolCallId: null,
                currentGenerationId: followUpAfterTools
                  ? (frame.generationId ?? state.currentGenerationId)
                  : null,
                messages: nextMessages,
                totalMessages: removedEmptyAssistant
                  ? Math.max(nextMessages.length, state.totalMessages - 1)
                  : addedAssistant
                    ? Math.max(nextMessages.length, state.totalMessages + 1)
                    : state.totalMessages,
                generationStats: {
                  tokensCached: cacheCounts.cachedPromptTokens,
                  totalPredicted: frame.timings.predicted_n,
                  tokensEvaluated: cacheCounts.evaluatedPromptTokens,
                  promptTokens: frame.promptTokens ?? state.generationStats?.promptTokens ?? 0,
                  contextSize: frame.contextSize ?? state.generationStats?.contextSize ?? 0,
                  tokensPerSecond: messageMetrics.tokensPerSecond,
                  promptTokensPerSecond: messageMetrics.promptTokensPerSecond,
                  stopReason: frame.stopReason,
                },
              };
            });
            const currentChatId = get().currentChatId;
            if (currentChatId) {
              void get().fetchPromptCacheStats(currentChatId);
              void get().refreshContextUsage(currentChatId);
            }
          } else if (frame.type === "tool_call") {
            set((state) => {
              if (frame.chatId && frame.chatId !== state.currentChatId) {
                runtime.bufferChatFrame(frame);
                return {
                  ...state,
                  unreadChatIds: [...new Set([...state.unreadChatIds, frame.chatId])],
                };
              }
              if (frame.chatId && runtime.activeChatReloadingId === frame.chatId) {
                runtime.bufferChatFrame(frame);
              }
              if (state.isSyncingHistory) return state;
              const messages = [...state.messages];
              const targetIndex = messages.findIndex((m) => m.id === frame.messageId);
              const hadExistingToolCalls =
                targetIndex >= 0 && Boolean(messages[targetIndex]?.toolCallsJson);
              let addedAssistant = false;
              if (targetIndex >= 0) {
                const nextMsg = { ...messages[targetIndex] } as ChatMessage;
                nextMsg.toolCallsJson = JSON.stringify(frame.toolCalls);
                messages[targetIndex] = nextMsg;
              } else if (state.isGenerating) {
                messages.push({
                  id: frame.messageId,
                  chatId: frame.chatId,
                  role: "assistant",
                  content: "",
                  rawContent: "",
                  toolCallsJson: JSON.stringify(frame.toolCalls),
                  position: nextMessagePosition(messages, state.totalMessages),
                  createdAt: Date.now(),
                });
                addedAssistant = true;
              }
              return {
                messages,
                totalMessages: addedAssistant
                  ? Math.max(messages.length, state.totalMessages + 1)
                  : state.totalMessages,
                ...(hadExistingToolCalls
                  ? {}
                  : {
                      isGenerating: false,
                      isWaitingForToolApproval: true,
                      pendingToolCallId: state.pendingToolCallId ?? frame.toolCalls[0]?.id ?? null,
                    }),
                currentGenerationId: frame.generationId ?? state.currentGenerationId,
              };
            });
          } else if (frame.type === "tool_approval_state") {
            set((state) => {
              if (frame.chatId && frame.chatId !== state.currentChatId) {
                runtime.bufferChatFrame(frame);
                return {
                  ...state,
                  unreadChatIds: [...new Set([...state.unreadChatIds, frame.chatId])],
                };
              }
              if (frame.chatId && runtime.activeChatReloadingId === frame.chatId) {
                runtime.bufferChatFrame(frame);
              }

              return {
                isWaitingForToolApproval: frame.pending,
                pendingToolCallId: frame.pending
                  ? (frame.toolCallId ?? state.pendingToolCallId)
                  : null,
                isGenerating: frame.pending ? false : (frame.resumeGeneration ?? false),
                currentGenerationId: frame.generationId ?? state.currentGenerationId,
              };
            });
          } else if (frame.type === "message") {
            set((state) => {
              if (state.currentChatId === frame.chatId) {
                if (frame.chatId && runtime.activeChatReloadingId === frame.chatId) {
                  runtime.bufferChatFrame(frame);
                }
                if (state.isSyncingHistory) return state;
                const reconciled = state.messages.filter(
                  (m) => !(m.id.startsWith("temp-") && m.role === frame.message.role),
                );
                const replacedOptimistic = state.messages.some(
                  (message) =>
                    message.id.startsWith("temp-") && message.role === frame.message.role,
                );
                const existingIndex = reconciled.findIndex(
                  (message) => message.id === frame.message.id,
                );
                const alreadyPresent = existingIndex >= 0;
                if (alreadyPresent) {
                  reconciled[existingIndex] = frame.message;
                } else {
                  reconciled.push(frame.message);
                }
                return {
                  messages: reconciled,
                  totalMessages:
                    state.totalMessages + (!alreadyPresent && !replacedOptimistic ? 1 : 0),
                };
              }
              runtime.bufferChatFrame(frame);
              return {
                ...state,
                unreadChatIds: frame.chatId
                  ? [...new Set([...state.unreadChatIds, frame.chatId])]
                  : state.unreadChatIds,
              };
            });
          } else if (frame.type === "autoname_result") {
            set((state) => {
              if (state.currentChatId === frame.chatId && state.currentChatMetadata) {
                return {
                  currentChatMetadata: {
                    ...state.currentChatMetadata,
                    name: frame.name,
                  },
                };
              }
              return state;
            });
            window.dispatchEvent(new CustomEvent("llamaforge:chats-invalidate"));
          } else if (frame.type === "presets_updated") {
            window.dispatchEvent(new CustomEvent("llamaforge:presets-invalidate"));
          } else if (frame.type === "error") {
            if (runtime.inboundGenerationSuppressed()) {
              set({
                isGenerating: false,
                isWaitingForToolApproval: false,
                pendingToolCallId: null,
                currentGenerationId: null,
              });
              return;
            }
            logError("WS Error frame:", frame.message);
            set((state) => {
              if (frame.chatId && frame.chatId !== state.currentChatId) {
                runtime.bufferChatFrame(frame);
                return state;
              }
              if (frame.chatId && runtime.activeChatReloadingId === frame.chatId) {
                runtime.bufferChatFrame(frame);
              }
              return {
                isGenerating: false,
                isWaitingForToolApproval: false,
                pendingToolCallId: null,
                currentGenerationId: null,
                errorMessage: frame.message || "An unknown error occurred during generation.",
              };
            });
          }
        } catch (err) {
          logError("Error processing WS frame:", err);
        }
      };
    },

    disconnectWs: () => {
      runtime.suppressInboundGeneration();
      runtime.clearQueuedLiveTokenFrames();
      runtime.clearSocketTimers();
      set({
        shouldReconnect: false,
        isConnected: false,
        isGenerating: false,
        isWaitingForToolApproval: false,
        pendingToolCallId: null,
        currentGenerationId: null,
        errorMessage: null,
        errorActionLabel: null,
        errorAction: null,
      });
      if (runtime.reconnectTimer !== null) {
        window.clearTimeout(runtime.reconnectTimer);
        runtime.reconnectTimer = null;
      }
      const socket = runtime.ws;
      if (socket && socket.readyState === WebSocket.OPEN) {
        try {
          socket.send(JSON.stringify({ type: "session_close" }));
        } catch {
          // The socket is already closing.
        }
      }
      if (socket && socket.readyState !== WebSocket.CLOSED) {
        socket.close(1000, "Client initiated disconnect");
      }
    },
  });
}
