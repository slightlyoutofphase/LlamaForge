/**
 * @packageDocumentation
 * Store slice for active chat sessions, transcript pagination, message sending,
 * context usage tracking, and interactive tool-call approval.
 */

import { isExtractedVideoAudioAttachment } from "../../shared/extractedAudio";
import type { ChatContextUsage, ChatMediaSummary, ChatMessage } from "../../shared/types";
import { request } from "../http";
import { logDebug, logError, logWarn } from "../logger";
import {
  nextMessagePosition,
  persistedTranscriptHeadId,
  removeUnreadChatId,
  type StoreRuntime,
} from "./runtime";
import type { AppSliceCreator, ChatSessionSlice } from "./types";

/**
 * Derives a {@link ChatMediaSummary} directly from a loaded list of messages when
 * the server response did not include an explicit `mediaSummary` field.
 *
 * @param messages - Loaded chat messages.
 * @returns Summary indicating whether vision or user audio attachments are present.
 */
function deriveMediaSummaryFromMessages(messages: readonly ChatMessage[]): ChatMediaSummary {
  let hasVision = false;
  let hasAudio = false;
  for (const message of messages) {
    for (const attachment of message.attachments ?? []) {
      if (attachment.mimeType.startsWith("image/") || attachment.mimeType.startsWith("video/")) {
        hasVision = true;
      } else if (
        !isExtractedVideoAudioAttachment(attachment) &&
        attachment.mimeType.startsWith("audio/")
      ) {
        hasAudio = true;
      }
    }
    if (hasVision && hasAudio) break;
  }
  return { hasVision, hasAudio };
}

/**
 * Merges newly uploaded files into the current chat's multimodal summary.
 *
 * @param current - Existing media summary for the open chat.
 * @param files - Newly uploaded browser `File` instances.
 * @returns Updated media summary including any new vision or audio uploads.
 */
function mergeUploadedFilesIntoMediaSummary(
  current: ChatMediaSummary | null,
  files: readonly File[] | undefined,
): ChatMediaSummary | null {
  if (!files?.length) return current;
  let hasVision = current?.hasVision ?? false;
  let hasAudio = current?.hasAudio ?? false;
  for (const file of files) {
    if (file.type.startsWith("image/") || file.type.startsWith("video/")) {
      hasVision = true;
    } else if (file.type.startsWith("audio/")) {
      hasAudio = true;
    }
  }
  return { hasVision, hasAudio };
}

/**
 * Creates the chat-session state and action slice.
 *
 * @param runtime - Per-store runtime handles for request cancellation and buffering.
 * @returns Zustand slice creator for {@link ChatSessionSlice}.
 */
export function createChatSessionSlice(runtime: StoreRuntime): AppSliceCreator<ChatSessionSlice> {
  return (set, get) => {
    /**
     * Fetches context usage for one chat and writes it when that chat is still current.
     *
     * @param targetChatId - Chat to measure, or `null` when nothing is open.
     * @returns A promise that resolves once the store has been updated or the request failed.
     */
    const refreshContextUsageNow = async (targetChatId: string | null): Promise<void> => {
      runtime.activeContextUsageController?.abort();
      if (!targetChatId) {
        runtime.activeContextUsageController = null;
        set({ contextUsage: null });
        return;
      }
      const controller = new AbortController();
      runtime.activeContextUsageController = controller;
      try {
        const res = await fetch(`/api/chats/${encodeURIComponent(targetChatId)}/context-usage`, {
          signal: controller.signal,
        });
        if (controller.signal.aborted || runtime.activeContextUsageController !== controller) {
          return;
        }
        if (!res.ok) {
          if (get().currentChatId === targetChatId) {
            set({
              contextUsage: {
                usedTokens: 0,
                contextSize: get().loadedConfig?.contextSize ?? null,
              },
            });
          }
          return;
        }
        const usage = (await res.json()) as ChatContextUsage;
        if (
          controller.signal.aborted ||
          runtime.activeContextUsageController !== controller ||
          get().currentChatId !== targetChatId
        ) {
          return;
        }
        set({ contextUsage: usage });
      } catch (e: unknown) {
        if (controller.signal.aborted) return;
        logDebug("Context usage refresh failed", e);
      } finally {
        if (runtime.activeContextUsageController === controller) {
          runtime.activeContextUsageController = null;
        }
      }
    };

    return {
      contextUsage: null,
      messages: [],
      historicalMessages: [],
      streamingTailMessage: null,
      currentChatId: null,
      currentChatMetadata: null,
      currentChatMediaSummary: null,
      isGenerating: false,
      isSending: false,
      isWaitingForToolApproval: false,
      pendingToolCallId: null,
      generationStats: null,
      currentGenerationId: null,
      promptCacheStats: null,
      totalMessages: 0,
      unreadChatIds: [],
      isSyncingHistory: false,

      clearUnreadChat: (chatId) =>
        set((state) => {
          const nextUnread = removeUnreadChatId(state.unreadChatIds, chatId);
          return nextUnread === state.unreadChatIds ? state : { unreadChatIds: nextUnread };
        }),

      sendMessage: async (content: string, files?: File[], inferencePresetId?: string) => {
        const state = get();
        const chatId = state.currentChatId;
        if (state.isSyncingHistory) {
          const error = new Error(
            "Please wait for the chat history to finish updating before sending.",
          );
          set({ errorMessage: error.message });
          throw error;
        }
        if (state.isGenerating || state.isWaitingForToolApproval) {
          const error = new Error(
            "Wait for the current response to finish before sending another message.",
          );
          set({ errorMessage: error.message });
          throw error;
        }
        if (runtime.latestRequestedChatId && runtime.latestRequestedChatId !== chatId) {
          const error = new Error(
            "Please wait for the selected chat to finish loading before sending a message.",
          );
          set({ errorMessage: error.message });
          throw error;
        }
        if (!chatId) {
          const error = new Error("Unable to send message: no chat selected.");
          set({ errorMessage: error.message });
          throw error;
        }
        if (content.length > 25000) {
          const error = new Error("Message content exceeds maximum length of 25,000 characters.");
          set({ errorMessage: error.message });
          throw error;
        }
        if (runtime.sendInProgress) {
          logWarn("sendMessage blocked: send already in progress");
          throw new Error("A message is already being sent.");
        }
        runtime.sendInProgress = true;
        const expectedHeadMessageId = persistedTranscriptHeadId(state.messages);
        logDebug("sendMessage initiated", {
          chatId,
          content: content.slice(0, 50),
          files: files?.length,
        });
        if (files?.length && files.length > 5) {
          runtime.sendInProgress = false;
          const error = new Error("A maximum of 5 attachments is supported per message.");
          set({ errorMessage: error.message });
          throw error;
        }
        if (files?.some((f) => f.size > 10 * 1024 * 1024)) {
          runtime.sendInProgress = false;
          const error = new Error("Attachments must be 10MB or smaller.");
          set({ errorMessage: error.message });
          throw error;
        }
        const optimisticMessageId = `temp-${crypto.randomUUID()}`;
        const optimisticCreatedAt = Date.now();
        const optimisticAttachments = files?.length
          ? files.map((file, index) => ({
              id: `temp-att-${optimisticMessageId}-${index}`,
              messageId: optimisticMessageId,
              mimeType: file.type || "application/octet-stream",
              filePath: "",
              fileName: file.name,
              createdAt: optimisticCreatedAt,
            }))
          : undefined;
        runtime.releaseInboundGeneration();
        set((s) => ({
          messages: [
            ...s.messages,
            {
              id: optimisticMessageId,
              chatId,
              role: "user" as const,
              content,
              rawContent: content,
              ...(optimisticAttachments ? { attachments: optimisticAttachments } : {}),
              position: nextMessagePosition(s.messages, s.totalMessages),
              createdAt: optimisticCreatedAt,
            },
          ],
          historicalMessages: [],
          streamingTailMessage: null,
          isGenerating: true,
          isSending: true,
          isWaitingForToolApproval: false,
          pendingToolCallId: null,
          generationStats: null,
          totalMessages: s.totalMessages + 1,
        }));

        const requestTimeoutMs = 180000;

        try {
          const requestUrl = `/api/chats/${encodeURIComponent(chatId)}/messages`;
          const hasAttachments = Boolean(files?.length);

          let res: Response;
          if (files?.length) {
            const formData = new FormData();
            formData.append("content", content);
            formData.append("expectedHeadMessageId", expectedHeadMessageId ?? "");
            if (inferencePresetId) {
              formData.append("inferencePresetId", inferencePresetId);
            }
            for (const f of files) {
              formData.append("file", f);
            }

            logDebug("Sending multipart message", {
              url: requestUrl,
              fileCount: files.length,
              files: files.map((file) => ({
                name: file.name,
                type: file.type,
                size: file.size,
              })),
            });
            res = (await request(requestUrl, {
              method: "POST",
              body: formData,
              timeoutMs: requestTimeoutMs,
            })) as Response;
          } else {
            logDebug("Sending JSON message", { url: requestUrl });
            res = (await request(requestUrl, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                content,
                expectedHeadMessageId,
                ...(inferencePresetId ? { inferencePresetId } : {}),
              }),
              timeoutMs: requestTimeoutMs,
            })) as Response;
          }

          logDebug("Message send fetch resolved", {
            url: requestUrl,
            hasAttachments,
            status: res.status,
            ok: res.ok,
          });

          if (!res.ok) {
            const errorBody = await res.text().catch(() => "");
            let parsedError: string | undefined;
            let parsedCode: string | undefined;
            if (errorBody.length > 0) {
              try {
                const parsed = JSON.parse(errorBody) as { error?: unknown; code?: unknown };
                if (typeof parsed.error === "string" && parsed.error.length > 0) {
                  parsedError = parsed.error;
                }
                if (typeof parsed.code === "string") {
                  parsedCode = parsed.code;
                }
              } catch {
                parsedError = undefined;
              }
            }
            logWarn("Message send returned non-OK response", {
              url: requestUrl,
              hasAttachments,
              status: res.status,
              bodyLength: errorBody.length,
            });
            if (parsedCode === "TRANSCRIPT_MISMATCH") {
              if (get().currentChatId === chatId) {
                await get().loadChat(chatId);
              }
              throw new Error(
                "Chat history was out of date and has been reloaded. Please send again.",
              );
            }
            throw new Error(parsedError ?? "Message send failed.");
          }
          set((s) => {
            if (s.currentChatId !== chatId) return s;
            return {
              errorMessage: null,
              currentChatMediaSummary: mergeUploadedFilesIntoMediaSummary(
                s.currentChatMediaSummary,
                files,
              ),
            };
          });
        } catch (err: unknown) {
          const message = err instanceof Error ? err.message : "Message send failed.";
          if (err instanceof Error && err.name === "TimeoutError") {
            logWarn("Message send request timed out", {
              url: `/api/chats/${chatId}/messages`,
              hasAttachments: Boolean(files?.length),
              timeoutMs: requestTimeoutMs,
            });
          }
          logError("Message send fetch failed", {
            url: `/api/chats/${chatId}/messages`,
            hasAttachments: Boolean(files?.length),
            aborted:
              err instanceof Error
                ? err.name === "AbortError" || err.name === "TimeoutError"
                : false,
            errorName: err instanceof Error ? err.name : undefined,
            errorMessage: err instanceof Error ? err.message : String(err),
          });
          if (get().currentChatId === chatId) {
            set((s) => {
              if (s.currentChatId !== chatId) return s;
              const hadOptimistic = s.messages.some((msg) => msg.id === optimisticMessageId);
              const nextMessages = s.messages.filter((msg) => msg.id !== optimisticMessageId);
              return {
                messages: nextMessages,
                totalMessages: hadOptimistic
                  ? Math.max(nextMessages.length, s.totalMessages - 1)
                  : s.totalMessages,
                isGenerating: false,
                isWaitingForToolApproval: false,
                pendingToolCallId: null,
                errorMessage: message,
              };
            });
          } else {
            get().addNotification(message, "error");
          }
          throw err;
        } finally {
          runtime.sendInProgress = false;
          set({ isSending: false });
        }
      },

      stopGeneration: () => {
        const state = get();
        if ((!state.isGenerating && !state.isWaitingForToolApproval) || !state.currentChatId) {
          return;
        }
        runtime.suppressInboundGeneration();
        runtime.clearQueuedLiveTokenFrames();
        set({
          isGenerating: false,
          isWaitingForToolApproval: false,
          pendingToolCallId: null,
          currentGenerationId: null,
          historicalMessages: [],
          streamingTailMessage: null,
        });

        const lastMsg = state.messages[state.messages.length - 1];
        if (runtime.ws && runtime.ws.readyState === WebSocket.OPEN) {
          runtime.ws.send(
            JSON.stringify({
              type: "cancel",
              chatId: state.currentChatId,
              messageId:
                lastMsg && lastMsg.role === "assistant"
                  ? lastMsg.id
                  : (state.currentGenerationId ?? undefined),
              generationId: state.currentGenerationId ?? undefined,
            }),
          );
        }
      },

      loadChat: async (chatId: string) => {
        const requestId = ++runtime.activeChatLoadRequestId;
        const chatLoadTimeoutMs = 30000;
        const isSameChatReload = get().currentChatId === chatId;
        runtime.latestRequestedChatId = chatId;
        // Drain any rAF-queued live token frames into pendingChatFrames instead of
        // discarding frames belonging to other chats or the chat being reloaded.
        runtime.drainQueuedLiveTokenFramesToBuffer();
        runtime.activeChatLoadController?.abort();
        runtime.activeContextUsageController?.abort();
        runtime.activeContextUsageController = null;
        const controller = new AbortController();
        let didTimeout = false;
        let appliedReloadBuffer = false;
        const timeoutId = window.setTimeout(() => {
          didTimeout = true;
          controller.abort();
        }, chatLoadTimeoutMs);
        runtime.activeChatLoadController = controller;
        if (isSameChatReload) {
          runtime.activeChatReloadingId = chatId;
          runtime.activeChatReloadingRequestId = requestId;
        } else {
          runtime.activeChatReloadingId = null;
          runtime.activeChatReloadingRequestId = null;
        }
        set((state) => {
          if (state.currentChatId === chatId) {
            return { errorMessage: null };
          }

          return {
            currentChatId: null,
            currentChatMetadata: null,
            currentChatMediaSummary: null,
            messages: [],
            historicalMessages: [],
            streamingTailMessage: null,
            generationStats: null,
            contextUsage: null,
            promptCacheStats: null,
            totalMessages: 0,
            currentGenerationId: null,
            isGenerating: false,
            isWaitingForToolApproval: false,
            pendingToolCallId: null,
            errorMessage: null,
          };
        });

        try {
          const res = await fetch(`/api/chats/${encodeURIComponent(chatId)}`, {
            signal: controller.signal,
          });
          if (!runtime.isCurrentChatLoadRequest(requestId, chatId)) {
            return;
          }
          if (res.ok) {
            const chat = await res.json();
            if (!runtime.isCurrentChatLoadRequest(requestId, chatId)) {
              return;
            }
            if (runtime.activeChatReloadingRequestId === requestId) {
              runtime.activeChatReloadingId = null;
              runtime.activeChatReloadingRequestId = null;
            }
            const serverTotal =
              typeof chat.totalMessages === "number"
                ? chat.totalMessages
                : (chat.messages?.length ?? 0);
            const {
              messages,
              stillGenerating,
              waitingForToolApproval,
              pendingToolCallId,
              addedMessages,
              generationId: restoredGenerationId,
              generationStats: restoredStats,
            } = runtime.applyPendingChatFrames(chatId, chat.messages || [], serverTotal);
            appliedReloadBuffer = true;
            const mediaSummary: ChatMediaSummary =
              chat.mediaSummary &&
              typeof chat.mediaSummary.hasVision === "boolean" &&
              typeof chat.mediaSummary.hasAudio === "boolean"
                ? chat.mediaSummary
                : deriveMediaSummaryFromMessages(messages);
            set((state) => ({
              currentChatId: chatId,
              messages,
              historicalMessages: [],
              streamingTailMessage: null,
              totalMessages: Math.max(messages.length, serverTotal + addedMessages),
              isGenerating: stillGenerating,
              isWaitingForToolApproval: waitingForToolApproval,
              pendingToolCallId,
              currentGenerationId: restoredGenerationId,
              ...(restoredStats ? { generationStats: restoredStats } : {}),
              currentChatMetadata: {
                name: chat.name,
                systemPresetId: chat.systemPresetId,
                inferencePresetId: chat.inferencePresetId,
              },
              currentChatMediaSummary: mediaSummary,
              unreadChatIds: removeUnreadChatId(state.unreadChatIds, chatId),
              errorMessage: null,
            }));
            void get().refreshContextUsage(chatId);
          } else {
            if (chatId === "default" || chatId === "default-chat") {
              const createRes = await request("/api/chats", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ name: "Default Chat" }),
              });
              if (!runtime.isCurrentChatLoadRequest(requestId, chatId)) {
                return;
              }
              if (createRes.ok) {
                const newChat = await createRes.json();
                if (!runtime.isCurrentChatLoadRequest(requestId, chatId)) {
                  return;
                }
                set((state) => ({
                  currentChatId: newChat.id,
                  messages: [],
                  historicalMessages: [],
                  streamingTailMessage: null,
                  totalMessages: 0,
                  isGenerating: false,
                  isWaitingForToolApproval: false,
                  pendingToolCallId: null,
                  currentChatMetadata: {
                    name: newChat.name,
                    systemPresetId: null,
                    inferencePresetId: null,
                  },
                  currentChatMediaSummary: { hasVision: false, hasAudio: false },
                  unreadChatIds: removeUnreadChatId(state.unreadChatIds, newChat.id),
                  errorMessage: null,
                }));
                return;
              }
            }
            get().unloadChat();
            if (chatId !== "default" && chatId !== "default-chat") {
              get().setError(`Chat not found: ${chatId}`);
            }
          }
        } catch (e: unknown) {
          if (didTimeout) {
            logWarn("Chat load request timed out", {
              url: `/api/chats/${chatId}`,
              timeoutMs: chatLoadTimeoutMs,
            });
            if (runtime.isCurrentChatLoadRequest(requestId, chatId)) {
              runtime.latestRequestedChatId = null;
              get().setError("Timed out loading chat.", "Retry", () => get().loadChat(chatId));
            }
            return;
          }
          if (controller.signal.aborted || !runtime.isCurrentChatLoadRequest(requestId, chatId)) {
            return;
          }
          logError("Fetch chat failed", e);
          runtime.latestRequestedChatId = null;
          get().setError(e instanceof Error ? e.message : "Failed to load chat.", "Retry", () =>
            get().loadChat(chatId),
          );
        } finally {
          window.clearTimeout(timeoutId);
          if (runtime.activeChatLoadController === controller) {
            runtime.activeChatLoadController = null;
          }
          if (runtime.activeChatReloadingRequestId === requestId) {
            runtime.activeChatReloadingId = null;
            runtime.activeChatReloadingRequestId = null;
            if (isSameChatReload && !appliedReloadBuffer && get().currentChatId === chatId) {
              // Frames arriving during a failed same-chat reload were already applied live;
              // drop the duplicate reload buffer so it cannot double-apply on a future load.
              runtime.deletePendingChatFrames(chatId);
            }
          }
        }
      },

      unloadChat: () => {
        const previousChatId = get().currentChatId;
        if (previousChatId) runtime.deletePendingChatFrames(previousChatId);
        runtime.drainQueuedLiveTokenFramesToBuffer(previousChatId);
        runtime.activeChatLoadRequestId += 1;
        runtime.latestRequestedChatId = null;
        runtime.activeChatReloadingId = null;
        runtime.activeChatReloadingRequestId = null;
        runtime.activeChatLoadController?.abort();
        runtime.activeChatLoadController = null;
        runtime.activeContextUsageController?.abort();
        runtime.activeContextUsageController = null;
        set({
          currentChatId: null,
          currentChatMetadata: null,
          currentChatMediaSummary: null,
          messages: [],
          historicalMessages: [],
          streamingTailMessage: null,
          generationStats: null,
          contextUsage: null,
          promptCacheStats: null,
          totalMessages: 0,
          isGenerating: false,
          currentGenerationId: null,
          isWaitingForToolApproval: false,
          pendingToolCallId: null,
          errorMessage: null,
          isSyncingHistory: false,
        });
      },

      discardPendingChatFrames: (chatId) => {
        runtime.deletePendingChatFrames(chatId);
      },

      loadMoreMessages: async () => {
        if (runtime.olderPageInFlight) return;
        const state = get();
        const chatId = state.currentChatId;
        if (!chatId) return;
        const currentCount = state.messages.length;
        if (currentCount >= state.totalMessages) return;
        const oldestPosition = state.messages.reduce(
          (min, message) => Math.min(message.position, min),
          Number.POSITIVE_INFINITY,
        );
        if (!Number.isFinite(oldestPosition)) return;
        const requestId = ++runtime.olderPageRequestId;
        runtime.olderPageInFlight = true;
        try {
          const res = await fetch(
            `/api/chats/${encodeURIComponent(chatId)}?messageLimit=500&beforePosition=${oldestPosition}`,
          );
          if (!res.ok) return;
          const chat = (await res.json()) as {
            messages?: ChatMessage[];
            totalMessages?: number;
          };
          const olderMessages = chat.messages ?? [];
          if (olderMessages.length === 0) {
            if (typeof chat.totalMessages === "number" && get().currentChatId === chatId) {
              set({ totalMessages: chat.totalMessages });
            }
            return;
          }
          if (requestId !== runtime.olderPageRequestId || get().currentChatId !== chatId) return;
          set((s) => {
            if (s.currentChatId !== chatId) return s;
            const existingIds = new Set(s.messages.map((m) => m.id));
            const unique = olderMessages.filter((m) => !existingIds.has(m.id));
            return {
              messages: [...unique, ...s.messages],
              historicalMessages: [],
              streamingTailMessage: null,
              totalMessages: chat.totalMessages ?? s.totalMessages,
            };
          });
        } catch (e) {
          logError("Failed to load more messages", e);
        } finally {
          runtime.olderPageInFlight = false;
        }
      },

      patchMessage: (messageId, updates) => {
        set((state) => ({
          messages: state.messages.map((message) =>
            message.id === messageId ? { ...message, ...updates } : message,
          ),
          historicalMessages: [],
          streamingTailMessage: null,
        }));
      },

      patchCurrentChatMetadata: (updates) => {
        set((state) => {
          if (!state.currentChatMetadata) return state;
          return {
            currentChatMetadata: {
              ...state.currentChatMetadata,
              ...updates,
            },
          };
        });
        if (updates.systemPresetId !== undefined) {
          void get().refreshContextUsage();
        }
      },

      refreshContextUsage: (chatId?: string | null) => {
        runtime.pendingContextUsageChatId = chatId;
        if (runtime.pendingContextUsage) return runtime.pendingContextUsage;
        runtime.pendingContextUsage = Promise.resolve().then(async () => {
          const targetChatId =
            runtime.pendingContextUsageChatId === undefined
              ? get().currentChatId
              : runtime.pendingContextUsageChatId;
          runtime.pendingContextUsage = null;
          await refreshContextUsageNow(targetChatId);
        });
        return runtime.pendingContextUsage;
      },

      fetchPromptCacheStats: async (chatId: string) => {
        try {
          const res = await fetch(`/api/chats/${encodeURIComponent(chatId)}/prompt-cache`);
          if (res.ok) {
            const promptCacheStats = await res.json();
            if (get().currentChatId !== chatId) return;
            set({ promptCacheStats });
          } else {
            const errorBody = await res.text().catch(() => "");
            get().addNotification(
              `Failed to fetch prompt cache stats: ${res.status}${errorBody ? `: ${errorBody}` : ""}`,
              "error",
            );
          }
        } catch (e: unknown) {
          logError("Fetch prompt cache stats failed", e);
          get().addNotification(
            e instanceof Error ? e.message : "Failed to fetch prompt cache stats.",
            "error",
          );
        }
      },

      approveToolCall: async (_messageId, toolCallId, approved, editedArguments) => {
        const chatId = get().currentChatId;
        if (!chatId) {
          get().addNotification("No chat is open for this tool approval.", "error");
          return false;
        }
        try {
          const res = await fetch(
            `/api/chats/${encodeURIComponent(chatId)}/tool-approvals/${encodeURIComponent(toolCallId)}`,
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                approved,
                ...(editedArguments !== undefined ? { editedArguments } : {}),
              }),
            },
          );
          if (res.ok) return true;
          const errorBody = await res.text().catch(() => "");
          let message = "Tool approval failed.";
          if (errorBody.length > 0) {
            try {
              const parsed = JSON.parse(errorBody) as { error?: unknown };
              if (typeof parsed.error === "string" && parsed.error.length > 0) {
                message = parsed.error;
              }
            } catch {
              message = errorBody;
            }
          }
          get().addNotification(message, "error");
          return false;
        } catch (err: unknown) {
          logError("Tool approval failed", err);
          get().addNotification(
            err instanceof Error ? err.message : "Tool approval failed.",
            "error",
          );
          return false;
        }
      },
    };
  };
}
