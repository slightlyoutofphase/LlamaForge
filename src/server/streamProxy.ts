/**
 * @packageDocumentation
 * Proxies streaming inference from llama-server to clients over WebSocket.
 * Orchestrates prompt preparation, SSE parsing, thinking-tag splitting,
 * tool-call approval/execution loops, and idempotent turn finalization.
 */

import { createDefaultInferenceSampling } from "../shared/defaults";
import { contextOccupancyTokens, readPromptCacheCounts } from "../shared/generationMetrics";
import { resolveInferencePreset } from "../shared/inferencePresetResolve";
import type { Attachment, ChatMessage, WsStopFrame, WsTokenFrame } from "../shared/types";
import { cancelActiveAutoname } from "./autoname";
import {
  applyAssistantStreamDelta,
  type AssistantStreamState,
  detectThinkingConfig,
  inferNativeReasoningReuse,
} from "./chatTemplateEngine";
import {
  type GenerationAbortReason,
  type GenerationSession,
  getActiveGenerations,
  registerGenerationSettlement,
} from "./generationRegistry";
import {
  EMPTY_TIMINGS,
  formatTransportErrorMessage,
  GenerationFinalizer,
  getModelFailureContext,
  logStreamProxyError,
} from "./inference/generationFinalizer";
import { prepareCompletionRequest } from "./inference/promptPreparation";
import {
  accumulateToolCallDeltas,
  finalizeAccumulatedToolCalls,
  SseEventParser,
  type ToolCallAccumulatorSlot,
} from "./inference/sseParser";
import { runToolCallLoop } from "./inference/toolLoop";
import { getActiveThinkingTagOverride, getServerStatus } from "./llamaServer";
import { logDebug, logError, logWarn } from "./logger";
import { type ProcessedAttachment, processUpload, resolveStoredAttachmentPath } from "./multimodal";
import { ContextOverflowError } from "./overflow";
import {
  addMessage,
  getChatForPrompt,
  getMetadataForPath,
  updateChat,
} from "./persistence/chatRepo";
import { getDb } from "./persistence/db";
import { getInferencePresets, getSystemPresets } from "./persistence/presetRepo";
import { loadSettings } from "./persistence/settingsRepo";
import {
  buildRequestResponseFormat,
  buildRequestThinkingConfig,
  buildRequestTools,
  type PromptTool,
  withSystemPrompt,
} from "./promptPayload";
import { ensureSlotRestoredForChat, scheduleSlotCacheSaveForChat } from "./slotCache";
import { cancelPendingApprovals } from "./tools";
import { broadcast } from "./wsHub";

export { getActiveGenerationChatIds } from "./generationRegistry";

const activeGenerations = getActiveGenerations();
const abortReasons = new Map<string, GenerationAbortReason>();

/**
 * Maps a generation abort onto the tool-approval cancellation vocabulary.
 *
 * @param reason - Why the generation is stopping.
 * @returns The approval reason stored with a rejected tool call.
 */
function approvalCancelReason(
  reason: GenerationAbortReason,
): "cancelled" | "disconnected" | "unloaded" {
  if (reason === "disconnected") return "disconnected";
  if (reason === "unloaded") return "unloaded";
  return "cancelled";
}

/**
 * Reads and forgets the abort reason recorded for a generation.
 *
 * @param generationId - Generation whose abort reason should be consumed.
 * @returns The recorded reason, or `cancelled` when the signal fired without one.
 */
function takeAbortReason(generationId: string): GenerationAbortReason {
  const reason = abortReasons.get(generationId) ?? "cancelled";
  abortReasons.delete(generationId);
  return reason;
}

/**
 * Stops one generation and remembers why, so the stream catch can finish the
 * message without reporting a transport failure.
 *
 * @param id - Generation id.
 * @param session - Live session to abort.
 * @param reason - Why the generation is stopping.
 * @returns No return value.
 */
function abortSession(id: string, session: GenerationSession, reason: GenerationAbortReason): void {
  abortReasons.set(id, reason);
  session.abortReason = reason;
  session.controller.abort();
  cancelPendingApprovals(session.chatId, approvalCancelReason(reason), id);
  activeGenerations.delete(id);
}

/**
 * Terminates an active generation by generation ID or chat ID.
 *
 * @param idOrChatId - The generation session ID or chat ID.
 * @param reason - Why the generation is stopping. Defaults to an explicit user cancel.
 * @returns No return value.
 */
export function abortGeneration(
  idOrChatId: string,
  reason: GenerationAbortReason = "cancelled",
): void {
  const exact = activeGenerations.get(idOrChatId);
  if (exact) {
    abortSession(idOrChatId, exact, reason);
    return;
  }

  for (const [id, session] of activeGenerations.entries()) {
    if (session.chatId === idOrChatId) {
      abortSession(id, session, reason);
    }
  }
}

/**
 * Stops every in-flight generation.
 *
 * Disconnect, unload, and process shutdown all use this so a browser that has
 * gone away cannot keep receiving tokens from a stream nobody is watching.
 *
 * @param reason - Why every generation is stopping.
 * @returns No return value.
 */
export function abortAllGenerations(reason: GenerationAbortReason = "cancelled"): void {
  for (const id of [...activeGenerations.keys()]) {
    abortGeneration(id, reason);
  }
}

/**
 * Extracts the allowlist of tool function names enabled for the current request.
 *
 * @param requestTools - Tool schemas advertised to llama-server.
 * @returns Set of allowed function names.
 */
function buildAllowedToolNames(requestTools: readonly PromptTool[] | undefined): Set<string> {
  const allowed = new Set<string>();
  if (!requestTools) return allowed;
  for (const entry of requestTools) {
    const fn = entry.function as { name?: unknown } | undefined;
    if (typeof fn?.name === "string" && fn.name.length > 0) {
      allowed.add(fn.name);
    }
  }
  return allowed;
}

/**
 * Removes a partially persisted user message and its attachment rows when
 * setup aborts or fails before generation starts.
 *
 * @param userMessageId - User message ID to roll back.
 * @returns No return value.
 */
function rollbackUserMessage(userMessageId: string): void {
  const db = getDb();
  db.query("DELETE FROM attachments WHERE message_id = ?").run(userMessageId);
  db.query("DELETE FROM messages WHERE id = ?").run(userMessageId);
}

/**
 * Defines the parameters for proxying completion requests against the backend server.
 */
export interface ProxyCompletionParams {
  /** Chat session identifier for the completion request. */
  chatId: string;
  /** User content to send to the backend as the new message. */
  content: string;
  /** Files attached to the completion request. */
  attachments?: File[];
  /** Whether this request should continue the last assistant response. */
  isContinue?: boolean;
  /** Whether this request should regenerate the current assistant message. */
  isRegenerate?: boolean;
  /** Existing assistant message ID being regenerated in place into a new swipe slot. */
  swipeMessageId?: string | undefined;
  /** Prior active swipe index for rolling back an empty swipe slot if regeneration aborts/fails. */
  previousSwipeIndex?: number | undefined;
  /** Whether this request is triggered from an internal tool call recursion. */
  isToolRecurse?: boolean;
  /** The current depth of internal tool-call recursion for this request chain. */
  toolRecursionDepth?: number;
  /**
   * Inference preset the client is currently displaying. Used when the chat row
   * has not yet persisted `inferencePresetId`.
   */
  inferencePresetId?: string | undefined;
}

/**
 * Proxies a completion request to llama-server and broadcasts results over WebSocket.
 *
 * Registers a deferred settlement promise immediately upon session creation so
 * callers such as chat deletion (`waitForChatGenerationsToSettle`) wait cleanly
 * even if cancellation arrives during async upload or setup steps.
 *
 * @param params - Configuration for the request, including message content and attachments.
 * @returns The UUID of the assistant message being generated.
 * @throws {Error} If the server is not running, the chat is not found, or setup is cancelled.
 */
export async function proxyCompletion(params: ProxyCompletionParams): Promise<string> {
  const {
    chatId,
    content: newMessage,
    attachments = [],
    isContinue = false,
    isRegenerate = false,
    swipeMessageId,
    previousSwipeIndex,
    isToolRecurse = false,
    toolRecursionDepth = 0,
    inferencePresetId: requestedInferencePresetId,
  } = params;

  if (!isToolRecurse) {
    for (const [id, session] of activeGenerations.entries()) {
      if (session.chatId === chatId) {
        abortSession(id, session, "cancelled");
      }
    }
    // A pending tool approval can outlive the generation map entry. A new
    // send must resolve it so the old turn cannot continue after the user moved on.
    cancelPendingApprovals(chatId, "cancelled");
    cancelActiveAutoname();
  }

  const server = getServerStatus();
  logDebug("Starting proxyCompletion", {
    chatId,
    isContinue,
    isRegenerate,
    serverStatus: server.status,
  });

  if (server.status !== "running" || !server.port) {
    logWarn("proxyCompletion blocked: server is not running");
    throw new Error("Llama-server is not running.");
  }

  const chat = await getChatForPrompt(chatId);
  if (!chat) {
    logError("proxyCompletion failed: chat not found", chatId);
    throw new Error("Chat not found");
  }

  const lastMessage = chat.messages?.[chat.messages.length - 1];
  const isSwipeReuse = Boolean(isRegenerate && swipeMessageId);
  let reuseAssistantRow = false;
  if (isSwipeReuse) {
    reuseAssistantRow = true;
  } else if (isContinue) {
    if (!lastMessage) {
      throw new Error("Cannot continue because there is no last message.");
    }
    if (lastMessage.role === "assistant") {
      reuseAssistantRow = true;
    } else if (lastMessage.role === "tool") {
      // Continue must never overwrite a tool row. Append a new assistant turn instead.
      reuseAssistantRow = false;
    } else {
      throw new Error(
        "Cannot continue because the last message is not an assistant or tool response.",
      );
    }
  }

  const assistantMessageId = isSwipeReuse
    ? (swipeMessageId as string)
    : reuseAssistantRow && lastMessage
      ? lastMessage.id
      : Bun.randomUUIDv7();
  const userMessageId = Bun.randomUUIDv7();
  const abortController = new AbortController();
  const generationId = Bun.randomUUIDv7();

  let resolveSessionDone!: () => void;
  const sessionDone = new Promise<void>((resolve) => {
    resolveSessionDone = resolve;
  });

  activeGenerations.set(generationId, {
    chatId,
    controller: abortController,
    messageId: assistantMessageId,
    startedAt: Date.now(),
    done: sessionDone,
  });
  registerGenerationSettlement(chatId, sessionDone);

  let handedOffToBackground = false;
  let userMessageInserted = false;

  try {
    const [sysPresets, infPresets] = await Promise.all([getSystemPresets(), getInferencePresets()]);
    if (abortController.signal.aborted) {
      throw new Error("Generation cancelled.");
    }

    const sysPreset = sysPresets.find((p) => p.id === chat.systemPresetId);
    const infPreset = resolveInferencePreset(infPresets, {
      chatPresetId: chat.inferencePresetId,
      preferredPresetId: requestedInferencePresetId,
      modelPath: server.config?.modelPath ?? chat.modelPath,
    });
    if (infPreset && infPreset.id !== chat.inferencePresetId && !isToolRecurse) {
      await updateChat(chatId, { inferencePresetId: infPreset.id });
      chat.inferencePresetId = infPreset.id;
    }
    if (abortController.signal.aborted) {
      throw new Error("Generation cancelled.");
    }

    const processedAttachments: ProcessedAttachment[] = [];
    let userMsg: ChatMessage | null = null;

    if (!isContinue && !isRegenerate && !isToolRecurse) {
      userMsg = {
        id: userMessageId,
        chatId,
        role: "user",
        content: newMessage,
        rawContent: newMessage,
        position: 0,
        createdAt: Date.now(),
      };
      await addMessage(userMsg);
      userMessageInserted = true;
    }

    const cleanupUploadedFiles = async (): Promise<void> => {
      if (processedAttachments.length === 0) return;
      await Promise.all(
        processedAttachments.map(async (att) => {
          const abs = resolveStoredAttachmentPath(att.filePath);
          if (abs) {
            await Bun.file(abs)
              .delete()
              .catch(() => {});
          }
        }),
      );
    };

    try {
      if (attachments.length > 0) {
        if (abortController.signal.aborted) {
          throw new Error("Generation cancelled.");
        }
        const uploadResults = await Promise.allSettled(
          attachments.map((file) =>
            processUpload(chatId, userMessageId, file.name, file.type, file),
          ),
        );
        let firstError: unknown;
        for (const result of uploadResults) {
          if (result.status === "fulfilled") {
            processedAttachments.push(result.value);
          } else if (firstError === undefined) {
            firstError = result.reason;
          }
        }
        if (firstError !== undefined) {
          await cleanupUploadedFiles();
          throw firstError;
        }
      }
    } catch (err) {
      if (userMessageInserted) {
        rollbackUserMessage(userMessageId);
        userMessageInserted = false;
        logError(
          "[streamProxy] Rolled back partially created user message after attachment processing failed",
          {
            chatId,
            userMessageId,
            error: err instanceof Error ? err.message : String(err),
          },
        );
      }
      throw err;
    }

    if (abortController.signal.aborted) {
      await cleanupUploadedFiles();
      if (userMessageInserted) {
        rollbackUserMessage(userMessageId);
        userMessageInserted = false;
      }
      throw new Error("Generation cancelled.");
    }

    const modelMeta = server.config?.modelPath
      ? await getMetadataForPath(server.config.modelPath)
      : null;
    if (abortController.signal.aborted) {
      if (userMessageInserted) {
        rollbackUserMessage(userMessageId);
        userMessageInserted = false;
      }
      throw new Error("Generation cancelled.");
    }

    const thinkingTagOverride = getActiveThinkingTagOverride();
    const thinkingConfig = detectThinkingConfig(modelMeta?.architecture, thinkingTagOverride);

    const historyForPrompt = isSwipeReuse
      ? (chat.messages || []).filter((message) => message.id !== swipeMessageId)
      : chat.messages || [];
    const rawMessages = withSystemPrompt(
      chatId,
      sysPreset?.content || "",
      historyForPrompt,
      Date.now(),
    );

    const inferenceDefaults = createDefaultInferenceSampling();
    const safeInfPreset = infPreset ?? inferenceDefaults;
    const overflowPolicy = safeInfPreset.contextOverflowPolicy ?? "TruncateMiddle";
    const ctxSize = server.config?.contextSize || 4096;
    const requestTools = await buildRequestTools(infPreset);
    const allowedToolNames = buildAllowedToolNames(requestTools);
    const useTools = allowedToolNames.size > 0;
    const requestResponseFormat = buildRequestResponseFormat(infPreset);
    const requestThinkingConfig = await buildRequestThinkingConfig(
      infPreset,
      server.config?.presetId,
      thinkingTagOverride?.enableToken,
    );

    if (abortController.signal.aborted) {
      if (userMessageInserted) {
        rollbackUserMessage(userMessageId);
        userMessageInserted = false;
      }
      throw new Error("Generation cancelled.");
    }

    if (!isContinue && !isRegenerate && !isToolRecurse && userMsg) {
      userMsg.attachments = processedAttachments;
      rawMessages.push(userMsg);

      // Strip transient extracted-text buffers before broadcasting the persisted message row.
      const broadcastAttachments: Attachment[] = processedAttachments.map((att) => ({
        id: att.id,
        messageId: att.messageId,
        mimeType: att.mimeType,
        filePath: att.filePath,
        fileName: att.fileName,
        createdAt: att.createdAt,
        ...(att.virBudget !== undefined ? { virBudget: att.virBudget } : {}),
        ...(att.textTruncated ? { textTruncated: true } : {}),
      }));
      // Reconcile optimistic client-side temp IDs with the persisted user message ID.
      broadcast({
        type: "message",
        chatId,
        message: { ...userMsg, attachments: broadcastAttachments },
      });
      userMessageInserted = false;
    }

    if (!reuseAssistantRow) {
      if (abortController.signal.aborted) {
        throw new Error("Generation cancelled.");
      }
      const assistantPlaceholder: ChatMessage = {
        id: assistantMessageId,
        chatId,
        role: "assistant",
        content: "",
        rawContent: "",
        position: 0,
        createdAt: Date.now(),
      };
      await addMessage(assistantPlaceholder);
      broadcast({ type: "message", chatId, message: assistantPlaceholder });
    }

    const seedFromExistingAssistant = reuseAssistantRow && !isSwipeReuse;
    const reusedRaw = seedFromExistingAssistant ? lastMessage?.rawContent || "" : "";
    const streamState: AssistantStreamState = {
      fullRawContent: reusedRaw,
      prevContent: seedFromExistingAssistant ? lastMessage?.content || "" : "",
      prevThinking: seedFromExistingAssistant ? lastMessage?.thinkingContent || "" : "",
      usedNativeReasoning: Boolean(
        seedFromExistingAssistant &&
        inferNativeReasoningReuse(
          lastMessage?.thinkingContent,
          reusedRaw,
          thinkingConfig.openTag,
          thinkingConfig.closeTag,
          lastMessage?.metrics?.thinkingSource,
        ),
      ),
    };

    const finalizer = new GenerationFinalizer({
      chatId,
      assistantMessageId,
      generationId,
      ctxSize,
      reuseAssistantRow,
      ...(previousSwipeIndex !== undefined ? { previousSwipeIndex } : {}),
      thinkingConfig,
      streamState,
    });

    const apiMessageContext = {
      preserveThinking: requestThinkingConfig.chat_template_kwargs.preserve_thinking,
      thinkingConfig,
      modelMeta,
    };

    const serverPort = server.port;

    /**
     * Prepares the prompt, streams SSE frames from llama-server, handles any
     * tool-call loop, and finalizes persistence via {@link finalizer}.
     *
     * @returns A promise that settles once streaming and persistence complete.
     */
    const runInference = async (): Promise<void> => {
      const prepared = await prepareCompletionRequest({
        chatId,
        generationId,
        rawMessages,
        port: serverPort,
        serverConfig: server.config ?? null,
        modelMeta,
        infPreset,
        requestTools,
        requestResponseFormat,
        requestThinkingConfig,
        apiMessageContext,
        ctxSize,
        overflowPolicy,
        abortSignal: abortController.signal,
      });

      if (prepared.aborted) {
        finalizer.finalizePreStreamAbort(takeAbortReason(generationId), prepared.promptTokensCount);
        activeGenerations.delete(generationId);
        return;
      }

      const { endpoint, promptTokensCount, requestBody } = prepared;
      finalizer.setPromptTokensCount(promptTokensCount);

      if (!isToolRecurse) {
        await ensureSlotRestoredForChat({
          chatId,
          port: serverPort,
          serverConfig: server.config ?? null,
          abortSignal: abortController.signal,
        });
        if (abortController.signal.aborted) {
          finalizer.finalizePreStreamAbort(takeAbortReason(generationId), promptTokensCount);
          activeGenerations.delete(generationId);
          return;
        }
      }

      const settings = await loadSettings();
      const timeoutSeconds = settings.requestTimeoutSeconds ?? 60;
      const timeoutMs = timeoutSeconds === 0 ? 0 : timeoutSeconds * 1000;
      let inactivityTimer: ReturnType<typeof setTimeout> | undefined;
      let lastActivityAt = 0;

      /**
       * Cancels any armed inactivity timer before awaiting non-stream phases
       * (such as interactive tool approval) or cleaning up after termination.
       *
       * @returns No return value.
       */
      const clearInactivityTimer = () => {
        if (inactivityTimer) {
          clearTimeout(inactivityTimer);
          inactivityTimer = undefined;
        }
      };

      /**
       * Schedules a single self-rescheduling inactivity deadline check so steady
       * token streams avoid `clearTimeout`/`setTimeout` churn on every chunk.
       *
       * @param delayMs - Remaining milliseconds until the inactivity threshold expires.
       * @returns No return value.
       */
      const scheduleInactivityCheck = (delayMs: number) => {
        if (timeoutMs <= 0) return;
        inactivityTimer = setTimeout(() => {
          inactivityTimer = undefined;
          const elapsed = Date.now() - lastActivityAt;
          if (elapsed >= timeoutMs) {
            logWarn(
              `Generation inactivity timeout for generation ${generationId} (${timeoutMs}ms)`,
            );
            abortGeneration(generationId, "timeout");
          } else {
            scheduleInactivityCheck(Math.max(1, timeoutMs - elapsed));
          }
        }, delayMs);
      };

      /**
       * Records stream output activity and arms the inactivity timer once.
       *
       * The timer stays disarmed until the first SSE output chunk so prompt
       * evaluation silence is never misclassified as a stalled stream.
       *
       * @returns No return value.
       */
      const markStreamActivity = () => {
        if (timeoutMs <= 0) return;
        lastActivityAt = Date.now();
        if (!inactivityTimer) {
          scheduleInactivityCheck(timeoutMs);
        }
      };

      let res: Response;
      try {
        res = await fetch(endpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(requestBody),
          signal: abortController.signal,
        });
      } catch (err: unknown) {
        if (inactivityTimer) clearTimeout(inactivityTimer);
        cancelPendingApprovals(chatId, "cancelled", generationId);
        activeGenerations.delete(generationId);
        const aborted =
          abortController.signal.aborted || (err instanceof Error && err.name === "AbortError");
        if (aborted) {
          const reason = takeAbortReason(generationId);
          logWarn("[streamProxy] Generation aborted before the first token", {
            chatId,
            assistantMessageId,
            generationId,
            reason,
          });
          finalizer.finalizePreStreamAbort(reason, promptTokensCount);
          return;
        }
        abortReasons.delete(generationId);
        const failureContext = getModelFailureContext();
        logStreamProxyError("fetch-catch", err, {
          endpoint,
          chatId,
          assistantMessageId,
          generationId,
          ...failureContext,
        });
        finalizer.finalizePreStreamError(formatTransportErrorMessage(err, failureContext));
        return;
      }

      logDebug("Model server response received", { status: res.status });
      if (!res.ok) {
        const errorBody = await res.text().catch(() => "");
        const err = new Error(
          `Model server request failed: ${res.status}${errorBody ? `: ${errorBody}` : ""}`,
        );
        logStreamProxyError("fetch-response", err, {
          endpoint,
          chatId,
          assistantMessageId,
          generationId,
          responseStatus: res.status,
          responseBody: errorBody,
        });
        if (inactivityTimer) clearTimeout(inactivityTimer);
        cancelPendingApprovals(chatId, "cancelled", generationId);
        activeGenerations.delete(generationId);
        abortReasons.delete(generationId);
        const failureContext = getModelFailureContext();
        finalizer.finalizePreStreamError(formatTransportErrorMessage(err, failureContext));
        return;
      }
      if (!res.body) {
        const err = new Error("Model server returned an empty response stream.");
        logStreamProxyError("fetch-empty-body", err, {
          endpoint,
          chatId,
          assistantMessageId,
          generationId,
        });
        if (inactivityTimer) clearTimeout(inactivityTimer);
        cancelPendingApprovals(chatId, "cancelled", generationId);
        activeGenerations.delete(generationId);
        abortReasons.delete(generationId);
        const failureContext = getModelFailureContext();
        finalizer.finalizePreStreamError(formatTransportErrorMessage(err, failureContext));
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      const sseParser = new SseEventParser();
      const accumulatedToolCalls: Array<ToolCallAccumulatorSlot | undefined> = [];
      let lastFlushTime = Date.now();
      let lastProgressBroadcastAt = 0;
      let hasReceivedGenerationOutput = false;
      let shouldRecurseToolCalls = false;

      try {
        while (true) {
          const { done, value } = await reader.read();

          const chunk = value ? decoder.decode(value, { stream: true }) : "";
          const flushed = done ? decoder.decode() : "";
          const events = sseParser.push(chunk + flushed);
          if (done) {
            events.push(...sseParser.flush());
          }

          let shouldStop = false;
          let pendingTokenFrame: WsTokenFrame | null = null;
          const flushPendingTokenFrame = () => {
            if (pendingTokenFrame !== null) {
              broadcast(pendingTokenFrame);
              pendingTokenFrame = null;
            }
          };

          for (const parsed of events) {
            const progress = parsed.prompt_progress;
            if (
              progress &&
              typeof progress.total === "number" &&
              Number.isFinite(progress.total) &&
              progress.total > 0
            ) {
              const processed =
                typeof progress.processed === "number" && Number.isFinite(progress.processed)
                  ? Math.max(0, Math.floor(progress.processed))
                  : 0;
              const total = Math.max(0, Math.floor(progress.total));
              const cache =
                typeof progress.cache === "number" && Number.isFinite(progress.cache)
                  ? Math.max(0, Math.floor(progress.cache))
                  : 0;
              const now = Date.now();
              if (processed === 0 || processed >= total || now - lastProgressBroadcastAt >= 100) {
                flushPendingTokenFrame();
                lastProgressBroadcastAt = now;
                broadcast({
                  type: "prompt_progress",
                  chatId,
                  messageId: assistantMessageId,
                  generationId,
                  processed,
                  total,
                  cache,
                  contextSize: ctxSize,
                });
              }
            }

            const choice = parsed.choices?.[0];
            const tcDelta = choice?.delta?.tool_calls;
            if (tcDelta) {
              hasReceivedGenerationOutput = true;
              accumulateToolCallDeltas(accumulatedToolCalls, tcDelta);
            }

            const contentPiece = choice?.delta?.content || "";
            const reasoningPiece = choice?.delta?.reasoning_content || "";

            if (contentPiece || reasoningPiece) {
              const { contentDelta, thinkingDelta, isThinking } = applyAssistantStreamDelta(
                streamState,
                contentPiece,
                reasoningPiece,
                thinkingConfig.openTag,
                thinkingConfig.closeTag,
              );
              const isPrePrefillOnlyProgress =
                Boolean(progress) &&
                (!parsed.timings?.predicted_n || parsed.timings.predicted_n <= 0) &&
                contentDelta.length === 0 &&
                thinkingDelta.trim().length === 0;
              const thinkingDurationMs = isPrePrefillOnlyProgress
                ? undefined
                : finalizer.recordThinkingProgress(thinkingDelta, isThinking);

              if (!isPrePrefillOnlyProgress && (contentDelta || thinkingDelta)) {
                if (contentDelta.length > 0 || thinkingDelta.trim().length > 0) {
                  hasReceivedGenerationOutput = true;
                }
                const contentOffset = contentDelta
                  ? Math.max(0, streamState.prevContent.length - contentDelta.length)
                  : undefined;
                const thinkingOffset = thinkingDelta
                  ? Math.max(0, streamState.prevThinking.length - thinkingDelta.length)
                  : undefined;
                const liveCacheCounts = parsed.timings
                  ? readPromptCacheCounts(parsed.timings)
                  : null;
                const livePromptTokens =
                  liveCacheCounts && liveCacheCounts.evaluatedPromptTokens > 0
                    ? liveCacheCounts.evaluatedPromptTokens
                    : promptTokensCount;
                const liveTokensCached =
                  liveCacheCounts && liveCacheCounts.cachedPromptTokens > 0
                    ? liveCacheCounts.cachedPromptTokens
                    : undefined;
                const livePredictedTokens =
                  typeof parsed.timings?.predicted_n === "number" &&
                  Number.isFinite(parsed.timings.predicted_n) &&
                  parsed.timings.predicted_n > 0
                    ? Math.floor(parsed.timings.predicted_n)
                    : undefined;
                const liveTokensPerSecond =
                  typeof parsed.timings?.predicted_per_second === "number" &&
                  Number.isFinite(parsed.timings.predicted_per_second) &&
                  parsed.timings.predicted_per_second > 0
                    ? parsed.timings.predicted_per_second
                    : undefined;

                if (pendingTokenFrame === null) {
                  const frame: WsTokenFrame = {
                    type: "token",
                    chatId,
                    messageId: assistantMessageId,
                    generationId,
                    delta: contentDelta,
                    promptTokens: livePromptTokens,
                    contextSize: ctxSize,
                  };
                  if (thinkingDelta) frame.thinkingDelta = thinkingDelta;
                  if (contentOffset !== undefined) frame.contentOffset = contentOffset;
                  if (thinkingOffset !== undefined) frame.thinkingOffset = thinkingOffset;
                  if (liveTokensCached !== undefined) frame.tokensCached = liveTokensCached;
                  if (livePredictedTokens !== undefined)
                    frame.predictedTokens = livePredictedTokens;
                  if (liveTokensPerSecond !== undefined) {
                    frame.tokensPerSecond = liveTokensPerSecond;
                  }
                  if (thinkingDurationMs !== undefined) {
                    frame.thinkingDurationMs = thinkingDurationMs;
                  }
                  pendingTokenFrame = frame;
                } else {
                  if (contentDelta) {
                    if (pendingTokenFrame.contentOffset === undefined) {
                      pendingTokenFrame.contentOffset = contentOffset;
                    }
                    pendingTokenFrame.delta += contentDelta;
                  }
                  if (thinkingDelta) {
                    if (pendingTokenFrame.thinkingOffset === undefined) {
                      pendingTokenFrame.thinkingOffset = thinkingOffset;
                    }
                    pendingTokenFrame.thinkingDelta =
                      (pendingTokenFrame.thinkingDelta ?? "") + thinkingDelta;
                  }
                  pendingTokenFrame.promptTokens = livePromptTokens;
                  if (liveTokensCached !== undefined) {
                    pendingTokenFrame.tokensCached = liveTokensCached;
                  }
                  if (livePredictedTokens !== undefined) {
                    pendingTokenFrame.predictedTokens = livePredictedTokens;
                  }
                  if (liveTokensPerSecond !== undefined) {
                    pendingTokenFrame.tokensPerSecond = liveTokensPerSecond;
                  }
                  if (thinkingDurationMs !== undefined) {
                    pendingTokenFrame.thinkingDurationMs = thinkingDurationMs;
                  }
                }
              }

              if (Date.now() - lastFlushTime > 1000) {
                lastFlushTime = Date.now();
                finalizer.flushPartialToDb();
              }
            }

            const finishReason = choice?.finish_reason;
            if (useTools && finishReason === "tool_calls") {
              const toolCalls = finalizeAccumulatedToolCalls(accumulatedToolCalls);
              if (toolCalls.length > 0) {
                flushPendingTokenFrame();
                clearInactivityTimer();
                const toolTimings = parsed.timings || EMPTY_TIMINGS;
                const loopOutcome = await runToolCallLoop({
                  chatId,
                  assistantMessageId,
                  generationId,
                  toolCalls,
                  timings: toolTimings,
                  allowedToolNames,
                  toolRecursionDepth,
                  abortSignal: abortController.signal,
                  finalizer,
                });
                shouldRecurseToolCalls = loopOutcome.shouldRecurse;
                shouldStop = true;
                break;
              }
              // Empty tool_calls finish: fall through to normal terminal stop
              // without flickering tool_approval_state or recursing.
            }

            if (finishReason) {
              flushPendingTokenFrame();
              clearInactivityTimer();
              const timings = parsed.timings || EMPTY_TIMINGS;
              let stopReason: WsStopFrame["stopReason"] = "eos";
              if (finishReason === "length") stopReason = "max_tokens";
              if (finishReason === "tool_calls") stopReason = "tool_calls";

              if (
                stopReason === "max_tokens" &&
                infPreset?.contextOverflowPolicy === "StopAtLimit" &&
                contextOccupancyTokens(timings) >= ctxSize - 16
              ) {
                stopReason = "contextLengthReached";
              }

              await finalizer.finalizeNormalStop({
                stopReason,
                timings,
                autonameEnabled: Boolean(settings.autonameEnabled),
              });
              if (stopReason !== "tool_calls") {
                const totalSlotTokens = Math.max(
                  contextOccupancyTokens(timings),
                  promptTokensCount + (timings.predicted_n || 0),
                );
                scheduleSlotCacheSaveForChat({
                  chatId,
                  port: serverPort,
                  serverConfig: server.config ?? null,
                  totalTokens: totalSlotTokens,
                });
              }
              shouldStop = true;
              break;
            }
          }

          flushPendingTokenFrame();

          if (shouldStop || done) break;
          if (hasReceivedGenerationOutput) {
            markStreamActivity();
          }
        }

        if (!finalizer.isTerminal()) {
          finalizer.finalizeInterrupted("The model stream ended before it finished.");
        }

        if (shouldRecurseToolCalls) {
          try {
            await proxyCompletion({
              chatId,
              content: "",
              attachments: [],
              isToolRecurse: true,
              toolRecursionDepth: toolRecursionDepth + 1,
            });
          } catch (recurseErr: unknown) {
            if (!abortController.signal.aborted) {
              logStreamProxyError("tool-recurse", recurseErr, {
                chatId,
                assistantMessageId,
                generationId,
              });
              broadcast({
                type: "error",
                chatId,
                messageId: assistantMessageId,
                generationId,
                message: recurseErr instanceof Error ? recurseErr.message : String(recurseErr),
              });
            }
          }
        }
      } catch (err: unknown) {
        const aborted =
          abortController.signal.aborted || (err instanceof Error && err.name === "AbortError");
        if (aborted) {
          const reason = takeAbortReason(generationId);
          finalizer.finalizeAbortedStream(reason);
        } else {
          logStreamProxyError("stream-parse", err, {
            chatId,
            assistantMessageId,
            generationId,
          });
          const message = err instanceof Error && err.message ? err.message : String(err);
          finalizer.finalizeInterrupted(message);
        }
      } finally {
        clearInactivityTimer();
        await reader.cancel().catch(() => {});
        cancelPendingApprovals(chatId, "cancelled", generationId);
        activeGenerations.delete(generationId);
        abortReasons.delete(generationId);
      }
    };

    handedOffToBackground = true;
    void Promise.resolve()
      .then(() => runInference())
      .catch((err: unknown) => {
        cancelPendingApprovals(chatId, "cancelled", generationId);
        activeGenerations.delete(generationId);
        const aborted =
          abortController.signal.aborted || (err instanceof Error && err.name === "AbortError");
        if (aborted) {
          finalizer.finalizePreStreamAbort(takeAbortReason(generationId));
          return;
        }
        abortReasons.delete(generationId);
        if (err instanceof ContextOverflowError) {
          finalizer.finalizePreStreamError(err.message);
          return;
        }
        const failureContext = getModelFailureContext();
        logStreamProxyError("run-inference", err, {
          chatId,
          assistantMessageId,
          generationId,
          ...failureContext,
        });
        finalizer.finalizePreStreamError(formatTransportErrorMessage(err, failureContext));
      })
      .finally(() => {
        resolveSessionDone();
      });

    return assistantMessageId;
  } catch (err) {
    if (userMessageInserted) {
      rollbackUserMessage(userMessageId);
    }
    cancelPendingApprovals(chatId, "cancelled", generationId);
    activeGenerations.delete(generationId);
    abortReasons.delete(generationId);
    if (!handedOffToBackground) {
      resolveSessionDone();
    }
    throw err;
  }
}
