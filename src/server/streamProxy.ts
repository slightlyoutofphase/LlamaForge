/**
 * @packageDocumentation
 * Proxies streaming inference from llama-server to clients over WebSocket.
 * Handles thinking tag splitting and prompt cache bookkeeping.
 */

import { createDefaultInferenceSampling } from "../shared/defaults";
import { isExtractedVideoAudioAttachment } from "../shared/extractedAudio";
import { buildMessageMetrics, contextOccupancyTokens } from "../shared/generationMetrics";
import { resolveInferencePreset } from "../shared/inferencePresetResolve";
import type { ChatMessage, LlamaTimings } from "../shared/types";
import { cancelActiveAutoname, triggerAutoname } from "./autoname";
import {
  applyAssistantStreamDelta,
  type AssistantStreamState,
  detectThinkingConfig,
  finalizeAssistantStreamState,
  inferNativeReasoningReuse,
} from "./chatTemplateEngine";
import {
  type GenerationAbortReason,
  type GenerationSession,
  getActiveGenerations,
  registerGenerationSettlement,
} from "./generationRegistry";
import {
  getActiveThinkingTagOverride,
  getProc,
  getRecentServerLogs,
  getServerStatus,
} from "./llamaServer";
import { logDebug, logError, logInfo, logVerbose, logWarn } from "./logger";
import {
  assignOutgoingVirBudgets,
  budgetFactorsForLoadedModel,
  sumMessageVirBudget,
} from "./mediaBudget";
import {
  attachPendingVideoSoundtracks,
  mergeExtractedAttachmentText,
  type ProcessedAttachment,
  processUpload,
} from "./multimodal";
import { ContextOverflowError, truncateMessages } from "./overflow";
import { recordChatOccupancy } from "./contextUsage";
import {
  addMessage,
  getChatForPrompt,
  getMetadataForPath,
  updateChat,
} from "./persistence/chatRepo";
import { getDb } from "./persistence/db";
import { getInferencePresets, getSystemPresets } from "./persistence/presetRepo";
import { loadSettings } from "./persistence/settingsRepo";
import { updatePromptCacheStats } from "./promptCache";
import {
  type ChatCompletionMessage,
  buildApiMessages,
  buildRequestResponseFormat,
  buildRequestThinkingConfig,
  buildRequestTools,
  withSystemPrompt,
} from "./promptPayload";
import { cancelPendingApprovals, executeTool, waitForToolApproval } from "./tools";
import { broadcast } from "./wsHub";

export { getActiveGenerationChatIds } from "./generationRegistry";

const activeGenerations = getActiveGenerations();
const MAX_TOOL_RECURSION_DEPTH = 5;
/** Maximum buffered characters allowed for a single incomplete SSE line before aborting. */
const MAX_SSE_BUFFER_CHARS = 16 * 1024 * 1024;
const abortReasons = new Map<string, GenerationAbortReason>();

const EMPTY_TIMINGS: LlamaTimings = {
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
 * Reads the video-audio switch without applying the stored log level.
 *
 * `loadSettings` also resets the process log level, which would hide a verbose
 * line that is emitted later in the same send.
 *
 * @returns `true` when extracted video soundtracks should be sent.
 */
async function readIncludeVideoAudio(): Promise<boolean> {
  try {
    const row = getDb()
      .query<{ settings_json: string }, []>("SELECT settings_json FROM settings WHERE id = 1")
      .get();
    if (!row) return false;
    const parsed = JSON.parse(row.settings_json) as { includeVideoAudio?: unknown };
    return parsed.includeVideoAudio === true;
  } catch {
    return false;
  }
}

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
 * Tells connected browsers that a generation ended because it was stopped,
 * rather than because llama-server failed.
 *
 * Timeouts still emit an error frame so the existing banner remains. Unload,
 * disconnect, and the stop button emit a normal stop so the composer does not
 * turn a deliberate halt into a red error.
 *
 * @param params - Identifiers and any partial text already produced.
 * @returns No return value.
 */
function finishAbortedGeneration(params: {
  chatId: string;
  messageId: string;
  generationId: string;
  reason: GenerationAbortReason;
  fullContent?: string | undefined;
  fullRawContent?: string | undefined;
  fullThinking?: string | undefined;
  promptTokens?: number | undefined;
  contextSize?: number | undefined;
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
  });
}

type ChatCompletionRequestBody = {
  stream: boolean;
  cache_prompt: boolean;
  temperature: number;
  top_k: number;
  top_p: number;
  min_p: number;
  typical_p: number;
  repeat_penalty: number;
  repeat_last_n: number;
  presence_penalty: number;
  frequency_penalty: number;
  mirostat: 0 | 1 | 2;
  mirostat_tau: number;
  mirostat_eta: number;
  dynatemp_range: number;
  dynatemp_exponent: number;
  dry_multiplier: number;
  dry_base: number;
  dry_allowed_length: number;
  dry_penalty_last_n: number;
  dry_sequence_breakers: string[];
  xtc_probability: number;
  xtc_threshold: number;
  seed?: number | undefined;
  n_predict: number;
  stop: string[];
  messages: ChatCompletionMessage[];
  tools?: { type: "function"; function: unknown }[];
  response_format?: {
    type: "json_schema";
    schema: Record<string, unknown>;
  };
  chat_template_kwargs?: {
    enable_thinking: boolean;
    preserve_thinking?: boolean;
    enable_token?: string;
  };
  reasoning_format?: "none";
};

/**
 * Logs a structured stream-proxy failure with optional contextual metadata.
 *
 * @param context - High-level stage where the error occurred.
 * @param err - Underlying error or failure payload.
 * @param details - Optional structured metadata describing the failed operation.
 * @returns No return value.
 */
function logStreamProxyError(context: string, err: unknown, details?: Record<string, unknown>) {
  logError(
    "[streamProxy] Error in",
    context,
    details ? JSON.stringify(details) : undefined,
    err instanceof Error ? err.stack || err.message : err,
  );
}

/**
 * Summarizes a chat-completion `content` field as part types for logs.
 *
 * @param content - String body or OpenAI-style content-part array.
 * @returns `"text"` for a string body, or the ordered part `type` values.
 */
function summarizeContentPartTypes(content: unknown): string | string[] {
  if (typeof content === "string") return "text";
  if (!Array.isArray(content)) return [];
  return content.map((part) => {
    if (part && typeof part === "object" && "type" in part && typeof part.type === "string") {
      return part.type;
    }
    return "unknown";
  });
}

/**
 * Builds a per-message outline of the llama-server payload for verbose logs.
 * Each entry is one chat turn (system, user, assistant, or tool), not a growing bag of parts.
 *
 * @param messages - OpenAI-style messages about to be sent.
 * @returns Role plus content-part types for each message.
 */
function summarizeRequestMessages(
  messages: ChatCompletionMessage[],
): Array<{ role: string; content: string | string[] }> {
  return messages.map((message) => ({
    role: message.role,
    content: summarizeContentPartTypes(message.content),
  }));
}

/**
 * Captures the current llama-server process state so transport failures can be tied to
 * an exited process or the latest server-side stderr/stdout lines.
 *
 * @returns Structured diagnostics describing the active model process at failure time.
 */
function getModelFailureContext(): {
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
function formatTransportErrorMessage(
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
 * Terminate an active generation.
 *
 * @param idOrChatId - The generation session ID or chat ID.
 * @param reason - Why the generation is stopping. Defaults to an explicit user cancel.
 * @returns No return value.
 */
export function abortGeneration(idOrChatId: string, reason: GenerationAbortReason = "cancelled") {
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
 * Maps a tool-approval cancellation reason to a user-facing assistant message.
 *
 * @param reason - Tool approval termination reason returned by the approval subsystem.
 * @returns Human-readable text describing why tool execution could not continue.
 */
function getToolApprovalFailureMessage(reason?: string): string {
  if (reason === "timeout") return "Tool approval timed out.";
  if (reason === "disconnected") return "Tool approval cancelled because the client disconnected.";
  if (reason === "unloaded") return "Tool approval cancelled because the model was unloaded.";
  if (reason === "cancelled") return "Tool approval cancelled.";
  return "Tool approval rejected.";
}

/**
 * Builds the tool-role payload stored when a call does not run.
 *
 * Every assistant `tool_calls` entry needs a matching tool message. A rejection,
 * cancellation, or timeout still records one so the next request can replay the turn.
 *
 * @param reason - Why the call did not execute.
 * @returns JSON string suitable for a tool message body.
 */
function toolDecisionErrorContent(reason?: string): string {
  switch (reason) {
    case "timeout":
      return JSON.stringify({ error: "tool approval timed out" });
    case "cancelled":
      return JSON.stringify({ error: "cancelled" });
    case "disconnected":
      return JSON.stringify({ error: "disconnected" });
    case "unloaded":
      return JSON.stringify({ error: "model unloaded" });
    default:
      return JSON.stringify({ error: "rejected by user" });
  }
}

/**
 * Persists a tool result and broadcasts it to the open chat.
 *
 * @param chatId - Chat that owns the tool call.
 * @param toolCallId - Identifier matching the assistant `tool_calls` entry.
 * @param content - Tool output, or a JSON error when the call did not run.
 * @returns No return value.
 */
async function recordToolResultMessage(
  chatId: string,
  toolCallId: string,
  content: string,
): Promise<void> {
  const toolMsg: ChatMessage = {
    id: Bun.randomUUIDv7(),
    chatId,
    role: "tool",
    content,
    rawContent: content,
    position: 0,
    createdAt: Date.now(),
    toolCallId,
  };
  await addMessage(toolMsg);
  broadcast({ type: "message", chatId, message: toolMsg });
}

/**
 * Runs a tool, but stops waiting if the generation is aborted.
 *
 * The tool function itself cannot be cancelled. When the abort wins the race,
 * the result is ignored and the caller records a cancelled tool message instead
 * of starting another completion.
 *
 * @param name - Tool name to execute.
 * @param args - JSON argument string.
 * @param signal - Abort signal for the generation that requested the tool.
 * @returns The tool's string result, or `null` when the generation was aborted.
 */
async function executeToolRespectingAbort(
  name: string,
  args: string,
  signal: AbortSignal,
): Promise<string | null> {
  if (signal.aborted) return null;
  const execution = executeTool(name, args);
  const aborted = new Promise<null>((resolve) => {
    if (signal.aborted) {
      resolve(null);
      return;
    }
    const onAbort = () => resolve(null);
    signal.addEventListener("abort", onAbort, { once: true });
    void execution.finally(() => signal.removeEventListener("abort", onAbort));
  });
  const outcome = await Promise.race([
    execution.then((value) => ({ kind: "result" as const, value })),
    aborted.then(() => ({ kind: "aborted" as const })),
  ]);
  if (outcome.kind === "aborted") {
    void execution.catch(() => {});
    return null;
  }
  return outcome.value;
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
 * Proxies a completion request to the llama-server and broadcasts results over WebSocket.
 *
 * @param params - Configuration for the request, including message content and attachments.
 * @returns The UUID of the assistant message being generated.
 * @throws {Error} If the server is not running or the chat is not found.
 */
export async function proxyCompletion(params: ProxyCompletionParams): Promise<string> {
  const {
    chatId,
    content: newMessage,
    attachments = [],
    isContinue = false,
    isRegenerate = false,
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
  let reuseAssistantRow = false;
  if (isContinue) {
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
  const assistantMessageId = reuseAssistantRow && lastMessage ? lastMessage.id : Bun.randomUUIDv7();
  const userMessageId = Bun.randomUUIDv7();
  const abortController = new AbortController();
  const generationId = Bun.randomUUIDv7();
  try {
    activeGenerations.set(generationId, {
      chatId,
      controller: abortController,
      messageId: assistantMessageId,
      startedAt: Date.now(),
    });
    const [sysPresets, infPresets] = await Promise.all([getSystemPresets(), getInferencePresets()]);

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

    const processedAttachments: ProcessedAttachment[] = [];
    let userMsg: ChatMessage | null = null;
    let userMessageInserted = false;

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

    try {
      for (const file of attachments) {
        if (abortController.signal.aborted) {
          throw new Error("Generation cancelled.");
        }
        const arr = await file.arrayBuffer();
        processedAttachments.push(
          await processUpload(chatId, userMessageId, file.name, file.type, arr),
        );
      }
    } catch (err) {
      activeGenerations.delete(generationId);
      if (userMessageInserted) {
        const db = await import("./persistence/db").then((m) => m.getDb());
        db.prepare("DELETE FROM attachments WHERE message_id = ?").run(userMessageId);
        db.prepare("DELETE FROM messages WHERE id = ?").run(userMessageId);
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
      activeGenerations.delete(generationId);
      if (userMessageInserted) {
        const db = getDb();
        db.prepare("DELETE FROM attachments WHERE message_id = ?").run(userMessageId);
        db.prepare("DELETE FROM messages WHERE id = ?").run(userMessageId);
      }
      throw new Error("Generation cancelled.");
    }

    // Construct message content parts
    const dbContent = mergeExtractedAttachmentText(newMessage, processedAttachments);

    const modelMeta = server.config?.modelPath
      ? await getMetadataForPath(server.config.modelPath)
      : null;
    const thinkingTagOverride = getActiveThinkingTagOverride();
    const thinkingConfig = detectThinkingConfig(modelMeta?.architecture, thinkingTagOverride);

    let rawMessages = withSystemPrompt(
      chatId,
      sysPreset?.content || "",
      chat.messages || [],
      Date.now(),
    );

    if (!isContinue && !isRegenerate && !isToolRecurse) {
      if (userMsg) {
        userMsg.content = dbContent;
        userMsg.rawContent = dbContent;
        userMsg.attachments = processedAttachments;
        rawMessages.push(userMsg);

        const db = getDb();
        db.prepare("UPDATE messages SET content = ?, raw_content = ? WHERE id = ?").run(
          dbContent,
          dbContent,
          userMessageId,
        );

        // Reconcile optimistic client-side temp IDs with the persisted user message ID.
        broadcast({ type: "message", chatId, message: userMsg });
      }
    }

    // --- Overflow Policy Truncation ---
    // C7 fix: guard against infPreset being undefined (edge case after data wipe)
    const inferenceDefaults = createDefaultInferenceSampling();
    const safeInfPreset = infPreset ?? inferenceDefaults;
    const overflowPolicy = safeInfPreset.contextOverflowPolicy ?? "TruncateMiddle";
    const ctxSize = server.config?.contextSize || 4096;
    const requestTools = await buildRequestTools(infPreset);
    const useTools = Boolean(requestTools?.length);
    const requestResponseFormat = buildRequestResponseFormat(infPreset);
    const requestThinkingConfig = await buildRequestThinkingConfig(
      infPreset,
      server.config?.presetId,
      thinkingTagOverride?.enableToken,
    );
    const apiMessageContext = {
      preserveThinking: requestThinkingConfig.chat_template_kwargs.preserve_thinking,
      thinkingConfig,
      modelMeta,
    };

    const tokenOptions = {
      tools: requestTools,
      responseFormat: requestResponseFormat,
      chatTemplateKwargs: requestThinkingConfig.chat_template_kwargs,
    };

    if (!reuseAssistantRow) {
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

    /**
     * Removes the placeholder assistant row when generation fails before any content is written.
     * Reasoning traces and tool-call metadata are substantive and must not be discarded.
     *
     * @returns No return value.
     */
    const cleanupEmptyAssistantMessage = () => {
      if (reuseAssistantRow) return;

      try {
        const row = getDb()
          .query<
            { content: string; thinking_content: string | null; tool_calls_json: string | null },
            [string]
          >("SELECT content, thinking_content, tool_calls_json FROM messages WHERE id = ?")
          .get(assistantMessageId);
        const hasContent = Boolean(row?.content);
        const hasThinking = Boolean(row?.thinking_content);
        const hasToolCalls = Boolean(row?.tool_calls_json);
        if (row && !hasContent && !hasThinking && !hasToolCalls) {
          getDb().prepare("DELETE FROM messages WHERE id = ?").run(assistantMessageId);
        }
      } catch (cleanupErr) {
        logError("[streamProxy] Failed to clean up orphaned assistant message", cleanupErr);
      }
    };

    /**
     * Truncates history, tokenises the prompt, and starts the llama-server stream.
     * Runs after the HTTP handler has already returned the assistant message ID.
     *
     * @returns A promise that resolves once the stream has been started or failed.
     */
    const runInference = async (): Promise<void> => {
      const architecture = modelMeta?.architecture;
      const lfm3 = (architecture ?? "").toLowerCase() === "lfm3";
      const sendExtractedAudio =
        !lfm3 && (await readIncludeVideoAudio()) && modelMeta?.hasAudioEncoder !== false;
      await attachPendingVideoSoundtracks(rawMessages, sendExtractedAudio);
      if (lfm3) {
        for (const message of rawMessages) {
          if (!message.attachments?.length) continue;
          message.attachments = message.attachments.filter(
            (attachment) => !isExtractedVideoAudioAttachment(attachment),
          );
        }
      }
      const budgetFactors = await budgetFactorsForLoadedModel(server.config, architecture, {
        ...(modelMeta?.hasVisionEncoder !== undefined
          ? { hasVisionEncoder: modelMeta.hasVisionEncoder }
          : {}),
        ...(modelMeta?.hasAudioEncoder !== undefined
          ? { hasAudioEncoder: modelMeta.hasAudioEncoder }
          : {}),
        includeVideoAudio: sendExtractedAudio,
      });
      await assignOutgoingVirBudgets(rawMessages, budgetFactors);
      const builtMessages = await buildApiMessages(rawMessages, apiMessageContext);
      const sourceIds = rawMessages.map((message) => message.id);
      const mediaTokens = rawMessages.map((message) => sumMessageVirBudget(message));
      logDebug("Truncating message history", { ctxSize, overflowPolicy });
      rawMessages = await truncateMessages(
        rawMessages,
        overflowPolicy,
        ctxSize,
        safeInfPreset.maxTokens || 4096,
        server.port ?? undefined,
        true,
        {
          ...tokenOptions,
          apiMessages: builtMessages,
          mediaTokens,
        },
      );
      if (abortController.signal.aborted) {
        finishAbortedGeneration({
          chatId,
          messageId: assistantMessageId,
          generationId,
          reason: takeAbortReason(generationId),
          contextSize: ctxSize,
        });
        cleanupEmptyAssistantMessage();
        activeGenerations.delete(generationId);
        return;
      }
      const keptIds = new Set(rawMessages.map((message) => message.id));
      const apiMessages: ChatCompletionMessage[] = [];
      const keptMedia: number[] = [];
      for (let index = 0; index < builtMessages.length; index++) {
        const source = sourceIds[index];
        if (!source || !keptIds.has(source)) continue;
        const built = builtMessages[index];
        if (!built) continue;
        apiMessages.push(built);
        keptMedia.push(mediaTokens[index] ?? 0);
      }
      logDebug("Calculating prompt token count");
      const { countTemplatedPromptTokens } = await import("./overflow");
      if (!server.port) {
        throw new Error("Cannot count prompt tokens without a loaded model.");
      }
      const promptTokensCount = await countTemplatedPromptTokens({
        port: server.port,
        messages: apiMessages,
        tools: requestTools,
        responseFormat: requestResponseFormat,
        chatTemplateKwargs: requestThinkingConfig.chat_template_kwargs,
        mediaTokens: keptMedia.reduce((sum, value) => sum + value, 0),
      });
      if (abortController.signal.aborted) {
        finishAbortedGeneration({
          chatId,
          messageId: assistantMessageId,
          generationId,
          reason: takeAbortReason(generationId),
          promptTokens: promptTokensCount,
          contextSize: ctxSize,
        });
        cleanupEmptyAssistantMessage();
        activeGenerations.delete(generationId);
        return;
      }
      logInfo("Prompt prepared", { tokens: promptTokensCount, model: server.config?.modelPath });
      // --- End Overflow Policy ---
      // Always use /v1/chat/completions — llama-server is launched with --jinja
      // and handles chat template rendering natively. The old /completion fallback
      // used a broken "{{ messages }}" Jinja template that serialized the messages
      // array as raw JSON, producing garbage output.

      const requestBody: ChatCompletionRequestBody = {
        stream: true,
        cache_prompt: true,
        temperature: infPreset?.temperature ?? inferenceDefaults.temperature,
        top_k: infPreset?.topK ?? inferenceDefaults.topK,
        top_p: infPreset?.topP ?? inferenceDefaults.topP,
        min_p: infPreset?.minP ?? inferenceDefaults.minP,
        typical_p: infPreset?.typicalP ?? inferenceDefaults.typicalP,

        repeat_penalty: infPreset?.repeatPenalty ?? inferenceDefaults.repeatPenalty,
        repeat_last_n: infPreset?.repeatLastN ?? inferenceDefaults.repeatLastN,
        presence_penalty: infPreset?.presencePenalty ?? inferenceDefaults.presencePenalty,
        frequency_penalty: infPreset?.frequencyPenalty ?? inferenceDefaults.frequencyPenalty,
        mirostat: infPreset?.mirostat ?? inferenceDefaults.mirostat,
        mirostat_tau: infPreset?.mirostatTau ?? inferenceDefaults.mirostatTau,
        mirostat_eta: infPreset?.mirostatEta ?? inferenceDefaults.mirostatEta,
        dynatemp_range: infPreset?.dynaTempRange ?? inferenceDefaults.dynaTempRange,
        dynatemp_exponent: infPreset?.dynaTempExponent ?? inferenceDefaults.dynaTempExponent,
        dry_multiplier: infPreset?.dryMultiplier ?? inferenceDefaults.dryMultiplier ?? 0.0,
        dry_base: infPreset?.dryBase ?? inferenceDefaults.dryBase ?? 1.75,
        dry_allowed_length: infPreset?.dryAllowedLength ?? inferenceDefaults.dryAllowedLength ?? 2,
        dry_penalty_last_n: infPreset?.dryPenaltyLastN ?? inferenceDefaults.dryPenaltyLastN ?? 64,
        dry_sequence_breakers: infPreset?.drySequenceBreakers ??
          inferenceDefaults.drySequenceBreakers ?? ["\n", ":", '"', "*"],
        xtc_probability: infPreset?.xtcProbability ?? inferenceDefaults.xtcProbability ?? 0.0,
        xtc_threshold: infPreset?.xtcThreshold ?? inferenceDefaults.xtcThreshold ?? 0.1,
        seed: infPreset?.seed !== undefined && infPreset.seed !== -1 ? infPreset.seed : undefined,
        n_predict: infPreset?.maxTokens ?? inferenceDefaults.maxTokens,
        stop: infPreset?.stopStrings ?? inferenceDefaults.stopStrings,
        messages: apiMessages,
      };

      if (requestTools) {
        requestBody.tools = requestTools;
      }

      if (requestResponseFormat) {
        requestBody.response_format = requestResponseFormat;
      }

      if (requestThinkingConfig) {
        requestBody.chat_template_kwargs = requestThinkingConfig.chat_template_kwargs;
        if (requestThinkingConfig.reasoning_format) {
          requestBody.reasoning_format = requestThinkingConfig.reasoning_format;
        }
      }

      const endpoint = `http://127.0.0.1:${server.port}/v1/chat/completions`;
      logDebug("Constructed inference request", {
        endpoint,
        promptTokensCount,
        ctxSize,
        messagesCount: requestBody.messages.length,
        messages: summarizeRequestMessages(requestBody.messages),
      });

      logInfo("Initiating model inference", {
        chatId,
        endpoint,
        messages: requestBody.messages.length,
        maxTokens: requestBody.n_predict,
        thinking: requestBody.chat_template_kwargs?.enable_thinking,
      });
      logVerbose("Active inference settings", {
        chatId,
        generationId,
        modelPath: server.config?.modelPath,
        inferencePresetId: infPreset?.id ?? null,
        inferencePresetName: infPreset?.name ?? null,
        sampling: {
          temperature: requestBody.temperature,
          top_k: requestBody.top_k,
          top_p: requestBody.top_p,
          min_p: requestBody.min_p,
          typical_p: requestBody.typical_p,
          repeat_penalty: requestBody.repeat_penalty,
          repeat_last_n: requestBody.repeat_last_n,
          presence_penalty: requestBody.presence_penalty,
          frequency_penalty: requestBody.frequency_penalty,
          mirostat: requestBody.mirostat,
          mirostat_tau: requestBody.mirostat_tau,
          mirostat_eta: requestBody.mirostat_eta,
          dynatemp_range: requestBody.dynatemp_range,
          dynatemp_exponent: requestBody.dynatemp_exponent,
          dry_multiplier: requestBody.dry_multiplier,
          dry_base: requestBody.dry_base,
          dry_allowed_length: requestBody.dry_allowed_length,
          dry_penalty_last_n: requestBody.dry_penalty_last_n,
          dry_sequence_breakers: requestBody.dry_sequence_breakers,
          xtc_probability: requestBody.xtc_probability,
          xtc_threshold: requestBody.xtc_threshold,
          seed: requestBody.seed ?? null,
          n_predict: requestBody.n_predict,
          stop: requestBody.stop,
        },
        chat_template_kwargs: requestBody.chat_template_kwargs ?? null,
        reasoning_format: requestBody.reasoning_format ?? null,
        toolsEnabled: Boolean(requestBody.tools?.length),
        structuredOutput: Boolean(requestBody.response_format),
        messageCount: requestBody.messages.length,
        messages: summarizeRequestMessages(requestBody.messages),
        promptTokensCount,
        ctxSize,
      });

      const settings = await loadSettings();
      const timeoutSeconds = settings.requestTimeoutSeconds ?? 60;
      const timeoutMs = timeoutSeconds === 0 ? 0 : timeoutSeconds * 1000;
      let inactivityTimer: ReturnType<typeof setTimeout> | undefined;

      /**
       * Arms the inactivity timeout after a chunk has arrived.
       *
       * The timer stays disarmed until the first SSE chunk. llama-server sends
       * nothing while it evaluates the prompt, and that silence is not a stalled
       * generation. `0` disables the timer entirely.
       *
       * @returns No return value.
       */
      const resetInactivityTimer = () => {
        if (timeoutMs <= 0) return;
        if (inactivityTimer) clearTimeout(inactivityTimer);
        inactivityTimer = setTimeout(() => {
          logWarn(`Generation inactivity timeout for generation ${generationId} (${timeoutMs}ms)`);
          abortGeneration(generationId, "timeout");
        }, timeoutMs);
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
          cleanupEmptyAssistantMessage();
          logWarn("[streamProxy] Generation aborted before the first token", {
            chatId,
            assistantMessageId,
            generationId,
            reason,
          });
          finishAbortedGeneration({
            chatId,
            messageId: assistantMessageId,
            generationId,
            reason,
            promptTokens: promptTokensCount,
            contextSize: ctxSize,
          });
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
        cleanupEmptyAssistantMessage();
        broadcast({
          type: "error",
          chatId,
          messageId: assistantMessageId,
          generationId,
          message: formatTransportErrorMessage(err, failureContext),
        });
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
        cleanupEmptyAssistantMessage();
        const failureContext = getModelFailureContext();
        broadcast({
          type: "error",
          chatId,
          messageId: assistantMessageId,
          generationId,
          message: formatTransportErrorMessage(err, failureContext),
        });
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
        cleanupEmptyAssistantMessage();
        const failureContext = getModelFailureContext();
        broadcast({
          type: "error",
          chatId,
          messageId: assistantMessageId,
          generationId,
          message: formatTransportErrorMessage(err, failureContext),
        });
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();

      const reusedRaw = reuseAssistantRow ? lastMessage?.rawContent || "" : "";
      const streamState: AssistantStreamState = {
        fullRawContent: reusedRaw,
        prevContent: reuseAssistantRow ? lastMessage?.content || "" : "",
        prevThinking: reuseAssistantRow ? lastMessage?.thinkingContent || "" : "",
        usedNativeReasoning: Boolean(
          reuseAssistantRow &&
          inferNativeReasoningReuse(
            lastMessage?.thinkingContent,
            reusedRaw,
            thinkingConfig.openTag,
            thinkingConfig.closeTag,
            lastMessage?.metrics?.thinkingSource,
          ),
        ),
      };

      const accumulatedToolCalls: {
        id: string;
        type: "function";
        function: { name: string; arguments: string };
        index?: number;
      }[] = [];
      let lastFlushTime = Date.now();
      let streamBuffer = "";
      let thinkingStartedAt: number | null = null;
      let thinkingEndedAt: number | null = null;
      let reachedTerminalEvent = false;
      let interruptedFinalized = false;

      /**
       * Saves whatever text has already arrived when llama-server drops the stream.
       *
       * A missing finish reason used to leave the UI in `generating` and discard
       * the last unflushed tokens. This writes the partial reply, then tells the
       * client the turn stopped with an error.
       *
       * @param message - Error text shown for the interrupted turn.
       * @returns No return value.
       */
      const persistInterruptedGeneration = async (message: string): Promise<void> => {
        if (reachedTerminalEvent || interruptedFinalized) return;
        interruptedFinalized = true;
        finalizeAssistantStreamState(streamState, thinkingConfig.openTag, thinkingConfig.closeTag);
        if (thinkingStartedAt !== null && thinkingEndedAt === null) {
          thinkingEndedAt = Date.now();
        }
        const thinkingDurationMs =
          thinkingStartedAt !== null
            ? Math.max(0, (thinkingEndedAt ?? Date.now()) - thinkingStartedAt)
            : undefined;
        const metrics = buildMessageMetrics(EMPTY_TIMINGS, promptTokensCount, {
          stopReason: "error",
          ...(thinkingDurationMs !== undefined ? { thinkingDurationMs } : {}),
          ...(streamState.prevThinking
            ? {
                thinkingSource: streamState.usedNativeReasoning
                  ? ("native" as const)
                  : ("tags" as const),
              }
            : {}),
        });
        try {
          const db = await import("./persistence/db").then((m) => m.getDb());
          db.prepare(
            "UPDATE messages SET content = ?, raw_content = ?, thinking_content = ?, metrics_json = ? WHERE id = ?",
          ).run(
            streamState.prevContent,
            streamState.fullRawContent,
            streamState.prevThinking || null,
            JSON.stringify(metrics),
            assistantMessageId,
          );
        } catch (persistErr) {
          logStreamProxyError("interrupt-flush", persistErr, {
            chatId,
            assistantMessageId,
            generationId,
          });
        }
        cleanupEmptyAssistantMessage();
        broadcast({
          type: "error",
          chatId,
          messageId: assistantMessageId,
          generationId,
          message,
        });
        broadcast({
          type: "stop",
          chatId,
          messageId: assistantMessageId,
          generationId,
          stopReason: "error",
          timings: EMPTY_TIMINGS,
          promptTokens: promptTokensCount,
          contextSize: ctxSize,
          fullContent: streamState.prevContent,
          fullRawContent: streamState.fullRawContent,
          fullThinking: streamState.prevThinking,
          ...(thinkingDurationMs !== undefined ? { thinkingDurationMs } : {}),
        });
      };

      try {
        while (true) {
          const { done, value } = await reader.read();
          if (inactivityTimer) clearTimeout(inactivityTimer);

          const chunk = value ? decoder.decode(value, { stream: true }) : "";
          const flushed = done ? decoder.decode() : "";
          streamBuffer += chunk + flushed;
          if (streamBuffer.length > MAX_SSE_BUFFER_CHARS) {
            throw new Error("Model server emitted an oversized SSE frame.");
          }

          const lines = streamBuffer.split("\n");
          if (!done) {
            streamBuffer = lines.pop() || "";
          } else {
            streamBuffer = "";
          }

          let shouldStop = false;

          for (const rawLine of lines) {
            const line = rawLine.endsWith("\r") ? rawLine.slice(0, -1) : rawLine;
            if (!line.startsWith("data:")) continue;
            const dataStr = line.startsWith("data: ") ? line.slice(6) : line.slice(5);
            if (dataStr === "[DONE]") continue;

            let parsed: {
              choices?: {
                delta?: {
                  content?: string;
                  reasoning_content?: string;
                  tool_calls?: {
                    index: number;
                    id: string;
                    function: { name?: string; arguments?: string };
                  }[];
                };
                finish_reason?: string;
              }[];
              content?: string;
              stop?: boolean;
              timings?: import("../shared/types").LlamaTimings;
              stopped_limit?: boolean;
            };
            try {
              parsed = JSON.parse(dataStr);
            } catch {
              continue;
            }

            // Extract content delta from the OpenAI-style chat completions response
            const tcDelta = parsed.choices?.[0]?.delta?.tool_calls;
            if (tcDelta) {
              for (const tc of tcDelta) {
                const idx = tc.index ?? 0;
                if (!accumulatedToolCalls[idx]) {
                  accumulatedToolCalls[idx] = {
                    id: tc.id,
                    type: "function",
                    function: { name: "", arguments: "" },
                  };
                }
                if (tc.id) accumulatedToolCalls[idx].id = tc.id;
                if (tc.function?.name) accumulatedToolCalls[idx].function.name += tc.function.name;
                if (tc.function?.arguments)
                  accumulatedToolCalls[idx].function.arguments += tc.function.arguments;
              }
            }
            const contentPiece = parsed.choices?.[0]?.delta?.content || "";
            const reasoningPiece = parsed.choices?.[0]?.delta?.reasoning_content || "";

            if (contentPiece || reasoningPiece) {
              const { contentDelta, thinkingDelta, isThinking } = applyAssistantStreamDelta(
                streamState,
                contentPiece,
                reasoningPiece,
                thinkingConfig.openTag,
                thinkingConfig.closeTag,
              );

              if (thinkingDelta && thinkingStartedAt === null) {
                thinkingStartedAt = Date.now();
              }
              if (thinkingStartedAt !== null && !isThinking && thinkingEndedAt === null) {
                thinkingEndedAt = Date.now();
              }

              if (contentDelta || thinkingDelta) {
                const thinkingDurationMs =
                  thinkingStartedAt !== null && thinkingEndedAt !== null
                    ? Math.max(0, thinkingEndedAt - thinkingStartedAt)
                    : undefined;
                const contentOffset = contentDelta
                  ? Math.max(0, streamState.prevContent.length - contentDelta.length)
                  : undefined;
                const thinkingOffset = thinkingDelta
                  ? Math.max(0, streamState.prevThinking.length - thinkingDelta.length)
                  : undefined;
                broadcast({
                  type: "token",
                  chatId,
                  messageId: assistantMessageId,
                  generationId,
                  delta: contentDelta,
                  thinkingDelta: thinkingDelta || undefined,
                  ...(contentOffset !== undefined ? { contentOffset } : {}),
                  ...(thinkingOffset !== undefined ? { thinkingOffset } : {}),
                  promptTokens: promptTokensCount,
                  contextSize: ctxSize,
                  ...(thinkingDurationMs !== undefined ? { thinkingDurationMs } : {}),
                });
              }

              if (Date.now() - lastFlushTime > 1000) {
                lastFlushTime = Date.now();
                const dbInstance = await import("./persistence/db").then((m) => m.getDb());
                dbInstance
                  .prepare(
                    "UPDATE messages SET content = ?, raw_content = ?, thinking_content = ? WHERE id = ?",
                  )
                  .run(
                    streamState.prevContent,
                    streamState.fullRawContent,
                    streamState.prevThinking || null,
                    assistantMessageId,
                  );
              }
            }

            if (useTools && parsed.choices?.[0]?.finish_reason === "tool_calls") {
              finalizeAssistantStreamState(
                streamState,
                thinkingConfig.openTag,
                thinkingConfig.closeTag,
              );
              const toolCalls = accumulatedToolCalls.filter(Boolean);
              broadcast({
                type: "tool_call",
                chatId,
                messageId: assistantMessageId,
                generationId,
                toolCalls,
              });

              // C1 fix: The assistant row was already INSERTed at line ~407.
              // Use UPDATE instead of a second INSERT to avoid PRIMARY KEY violation.
              const dbToolUpdate = await import("./persistence/db").then((m) => m.getDb());
              dbToolUpdate
                .prepare(
                  "UPDATE messages SET content = ?, raw_content = ?, thinking_content = ?, tool_calls_json = ? WHERE id = ?",
                )
                .run(
                  streamState.prevContent,
                  streamState.fullRawContent,
                  streamState.prevThinking || null,
                  JSON.stringify(toolCalls),
                  assistantMessageId,
                );

              broadcast({
                type: "tool_approval_state",
                chatId,
                messageId: assistantMessageId,
                generationId,
                pending: true,
                toolCallId: toolCalls[0]?.id,
                reason: "awaiting_user",
              });

              const toolTimings = parsed.timings || EMPTY_TIMINGS;
              /**
               * Records a tool message for this call and every later call that will not run.
               *
               * @param fromIndex - First tool call that still needs a result row.
               * @param decisionReason - Why those calls are not being executed.
               * @returns No return value.
               */
              const recordUnresolvedToolCalls = async (
                fromIndex: number,
                decisionReason: string | undefined,
              ) => {
                for (let index = fromIndex; index < toolCalls.length; index++) {
                  const pending = toolCalls[index];
                  if (!pending) continue;
                  await recordToolResultMessage(
                    chatId,
                    pending.id,
                    toolDecisionErrorContent(decisionReason),
                  );
                }
              };
              /**
               * Ends this generation without starting the tool follow-up.
               *
               * @param stopReason - Stop reason broadcast to the client.
               * @returns No return value.
               */
              const finishToolLoop = (stopReason: "error" | "cancelled") => {
                reachedTerminalEvent = true;
                shouldStop = true;
                broadcast({
                  type: "stop",
                  chatId,
                  messageId: assistantMessageId,
                  generationId,
                  stopReason,
                  timings: toolTimings,
                  fullContent: streamState.prevContent,
                  fullRawContent: streamState.fullRawContent,
                  fullThinking: streamState.prevThinking,
                });
              };

              for (let toolIndex = 0; toolIndex < toolCalls.length; toolIndex++) {
                const tc = toolCalls[toolIndex];
                if (!tc) continue;
                if (abortController.signal.aborted) {
                  await recordUnresolvedToolCalls(toolIndex, "cancelled");
                  finishToolLoop("cancelled");
                  break;
                }

                const { approved, editedArguments, reason } = await waitForToolApproval(
                  chatId,
                  tc.id,
                  generationId,
                );
                if (!approved || abortController.signal.aborted) {
                  const decisionReason = abortController.signal.aborted
                    ? "cancelled"
                    : (reason ?? "rejected");
                  broadcast({
                    type: "tool_approval_state",
                    chatId,
                    messageId: assistantMessageId,
                    generationId,
                    pending: false,
                    resumeGeneration: false,
                    toolCallId: tc.id,
                    reason: decisionReason,
                  });
                  if (!abortController.signal.aborted) {
                    broadcast({
                      type: "error",
                      chatId,
                      messageId: assistantMessageId,
                      generationId,
                      message: getToolApprovalFailureMessage(reason),
                    });
                  }
                  await recordUnresolvedToolCalls(toolIndex, decisionReason);
                  finishToolLoop(abortController.signal.aborted ? "cancelled" : "error");
                  break;
                }

                if (toolIndex === toolCalls.length - 1) {
                  broadcast({
                    type: "tool_approval_state",
                    chatId,
                    messageId: assistantMessageId,
                    generationId,
                    pending: false,
                    resumeGeneration: true,
                    toolCallId: tc.id,
                    reason: "approved",
                  });
                }

                const toolResult = await executeToolRespectingAbort(
                  tc.function.name,
                  editedArguments ?? tc.function.arguments,
                  abortController.signal,
                );
                if (toolResult === null) {
                  await recordUnresolvedToolCalls(toolIndex, "cancelled");
                  finishToolLoop("cancelled");
                  break;
                }
                await recordToolResultMessage(chatId, tc.id, toolResult);
              }

              if (!shouldStop && abortController.signal.aborted) {
                finishToolLoop("cancelled");
              }

              if (!shouldStop) {
                const timings = toolTimings;
                if (toolRecursionDepth >= MAX_TOOL_RECURSION_DEPTH) {
                  const recursionMessage = `Tool recursion limit (${MAX_TOOL_RECURSION_DEPTH}) reached for chat ${chatId}.`;
                  logWarn(recursionMessage);
                  reachedTerminalEvent = true;
                  broadcast({
                    type: "error",
                    chatId,
                    messageId: assistantMessageId,
                    generationId,
                    message: recursionMessage,
                  });
                  broadcast({
                    type: "stop",
                    chatId,
                    messageId: assistantMessageId,
                    generationId,
                    stopReason: "error",
                    timings,
                    fullContent: streamState.prevContent,
                    fullRawContent: streamState.fullRawContent,
                    fullThinking: streamState.prevThinking,
                  });
                } else {
                  reachedTerminalEvent = true;
                  broadcast({
                    type: "stop",
                    chatId,
                    messageId: assistantMessageId,
                    generationId,
                    stopReason: "tool_calls",
                    timings,
                    fullContent: streamState.prevContent,
                    fullRawContent: streamState.fullRawContent,
                    fullThinking: streamState.prevThinking,
                  });

                  const { proxyCompletion } = await import("./streamProxy");
                  await proxyCompletion({
                    chatId,
                    content: "",
                    attachments: [],
                    isToolRecurse: true,
                    toolRecursionDepth: toolRecursionDepth + 1,
                  });
                }
              }

              shouldStop = true;
              break;
            }

            // Detect stop condition from the chat completions response
            const finishReason = parsed.choices?.[0]?.finish_reason;
            if (finishReason) {
              finalizeAssistantStreamState(
                streamState,
                thinkingConfig.openTag,
                thinkingConfig.closeTag,
              );
              const timings = parsed.timings || {
                tokens_cached: 0,
                tokens_evaluated: 0,
                predicted_ms: 0,
                predicted_n: 0,
                predicted_per_second: 0,
                predicted_per_token_ms: 0,
                prompt_ms: 0,
                prompt_n: 0,
                prompt_per_second: 0,
                prompt_per_token_ms: 0,
              };
              let stopReason: import("../shared/types").WsStopFrame["stopReason"] = "eos";
              if (finishReason === "length") stopReason = "max_tokens";
              if (finishReason === "tool_calls") stopReason = "tool_calls";

              if (
                stopReason === "max_tokens" &&
                infPreset?.contextOverflowPolicy === "StopAtLimit"
              ) {
                const ctxSize = server.config?.contextSize || 4096;
                if (contextOccupancyTokens(timings) >= ctxSize - 16) {
                  stopReason = "contextLengthReached";
                }
              }

              recordChatOccupancy(chatId, contextOccupancyTokens(timings));
              updatePromptCacheStats(chatId, timings);
              if (thinkingStartedAt !== null && thinkingEndedAt === null) {
                thinkingEndedAt = Date.now();
              }
              const thinkingDurationMs =
                thinkingStartedAt !== null
                  ? Math.max(0, (thinkingEndedAt ?? Date.now()) - thinkingStartedAt)
                  : streamState.prevThinking
                    ? Math.max(0, timings.predicted_ms || 0)
                    : undefined;
              const messageMetrics = buildMessageMetrics(timings, promptTokensCount, {
                thinkingDurationMs,
                stopReason,
                thinkingSource: streamState.prevThinking
                  ? streamState.usedNativeReasoning
                    ? "native"
                    : "tags"
                  : undefined,
              });
              reachedTerminalEvent = true;
              broadcast({
                type: "stop",
                chatId,
                messageId: assistantMessageId,
                generationId,
                stopReason,
                timings,
                promptTokens: promptTokensCount,
                contextSize: ctxSize,
                fullContent: streamState.prevContent,
                fullRawContent: streamState.fullRawContent,
                fullThinking: streamState.prevThinking,
                ...(thinkingDurationMs !== undefined ? { thinkingDurationMs } : {}),
              });

              try {
                // C8 fix: explicitly pass updatedAt instead of relying on implicit empty-object behavior
                await updateChat(chatId, { updatedAt: Date.now() });
                const dbFinal = await import("./persistence/db").then((m) => m.getDb());
                dbFinal
                  .prepare(
                    "UPDATE messages SET content = ?, raw_content = ?, thinking_content = ?, metrics_json = ? WHERE id = ?",
                  )
                  .run(
                    streamState.prevContent,
                    streamState.fullRawContent,
                    streamState.prevThinking || null,
                    JSON.stringify(messageMetrics),
                    assistantMessageId,
                  );
              } catch (persistErr: unknown) {
                logStreamProxyError("final-persist", persistErr, {
                  chatId,
                  assistantMessageId,
                  generationId,
                });
              }
              if (settings.autonameEnabled) void triggerAutoname(chatId);
              shouldStop = true;
              break;
            }
          }
          if (shouldStop) reachedTerminalEvent = true;
          if (shouldStop || done) break;
          resetInactivityTimer();
        }
        if (!reachedTerminalEvent) {
          await persistInterruptedGeneration("The model stream ended before it finished.");
        }
      } catch (err: unknown) {
        const aborted =
          abortController.signal.aborted || (err instanceof Error && err.name === "AbortError");
        if (aborted) {
          const reason = takeAbortReason(generationId);
          finalizeAssistantStreamState(
            streamState,
            thinkingConfig.openTag,
            thinkingConfig.closeTag,
          );
          const stopReason = reason === "timeout" ? "error" : "cancelled";
          const thinkingDurationMs =
            thinkingStartedAt !== null
              ? Math.max(0, (thinkingEndedAt ?? Date.now()) - thinkingStartedAt)
              : undefined;
          const metrics = buildMessageMetrics(EMPTY_TIMINGS, promptTokensCount, {
            stopReason,
            ...(thinkingDurationMs !== undefined ? { thinkingDurationMs } : {}),
          });
          try {
            const db = await import("./persistence/db").then((m) => m.getDb());
            db.prepare(
              "UPDATE messages SET content = ?, raw_content = ?, thinking_content = ?, metrics_json = ? WHERE id = ?",
            ).run(
              streamState.prevContent,
              streamState.fullRawContent,
              streamState.prevThinking || null,
              JSON.stringify(metrics),
              assistantMessageId,
            );
          } catch (persistErr: unknown) {
            logStreamProxyError("abort-persist", persistErr, {
              chatId,
              assistantMessageId,
              generationId,
            });
          }
          cleanupEmptyAssistantMessage();
          logWarn("[streamProxy] Generation aborted by user or timeout", {
            chatId,
            assistantMessageId,
            generationId,
            reason,
          });
          if (!reachedTerminalEvent) {
            finishAbortedGeneration({
              chatId,
              messageId: assistantMessageId,
              generationId,
              reason,
              fullContent: streamState.prevContent,
              fullRawContent: streamState.fullRawContent,
              fullThinking: streamState.prevThinking,
              promptTokens: promptTokensCount,
              contextSize: ctxSize,
            });
          }
        } else {
          logStreamProxyError("stream-parse", err, {
            chatId,
            assistantMessageId,
            generationId,
          });
          const message = err instanceof Error && err.message ? err.message : String(err);
          await persistInterruptedGeneration(message);
        }
      } finally {
        if (inactivityTimer) clearTimeout(inactivityTimer);
        await reader.cancel().catch(() => {});
        cancelPendingApprovals(chatId, "cancelled", generationId);
        activeGenerations.delete(generationId);
        abortReasons.delete(generationId);
      }
    };

    const runPromise = Promise.resolve()
      .then(() => runInference())
      .catch((err: unknown) => {
        cancelPendingApprovals(chatId, "cancelled", generationId);
        activeGenerations.delete(generationId);
        cleanupEmptyAssistantMessage();
        const aborted =
          abortController.signal.aborted || (err instanceof Error && err.name === "AbortError");
        if (aborted) {
          finishAbortedGeneration({
            chatId,
            messageId: assistantMessageId,
            generationId,
            reason: takeAbortReason(generationId),
            contextSize: ctxSize,
          });
          return;
        }
        abortReasons.delete(generationId);
        if (err instanceof ContextOverflowError) {
          broadcast({
            type: "error",
            chatId,
            messageId: assistantMessageId,
            generationId,
            message: err.message,
          });
          return;
        }
        const failureContext = getModelFailureContext();
        logStreamProxyError("run-inference", err, {
          chatId,
          assistantMessageId,
          generationId,
          ...failureContext,
        });
        broadcast({
          type: "error",
          chatId,
          messageId: assistantMessageId,
          generationId,
          message: formatTransportErrorMessage(err, failureContext),
        });
      });

    const currentSession = activeGenerations.get(generationId);
    if (currentSession) {
      currentSession.done = runPromise;
    }
    registerGenerationSettlement(chatId, runPromise);

    return assistantMessageId;
  } catch (err) {
    cancelPendingApprovals(chatId, "cancelled", generationId);
    activeGenerations.delete(generationId);
    abortReasons.delete(generationId);
    throw err;
  }
}
