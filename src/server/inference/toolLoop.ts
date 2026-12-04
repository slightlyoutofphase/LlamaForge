/**
 * @packageDocumentation
 * Tool-call approval, allowlist enforcement, argument-edit persistence,
 * and execution loop for streaming assistant turns.
 */

import type { ChatMessage, LlamaTimings } from "../../shared/types";
import { logWarn } from "../logger";
import { addMessage } from "../persistence/chatRepo";
import { executeTool, waitForToolApproval } from "../tools";
import { broadcast } from "../wsHub";
import type { GenerationFinalizer } from "./generationFinalizer";
import type { AccumulatedToolCall } from "./sseParser";

/** Maximum recursive tool-call turns allowed in a single completion chain. */
export const MAX_TOOL_RECURSION_DEPTH = 5;

/**
 * Maps a tool-approval cancellation reason to a user-facing assistant message.
 *
 * @param reason - Tool approval termination reason returned by the approval subsystem.
 * @returns Human-readable text describing why tool execution could not continue.
 */
export function getToolApprovalFailureMessage(reason?: string): string {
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
export function toolDecisionErrorContent(reason?: string): string {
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
 * Runs a tool with allowlist enforcement, abort propagation, and timeout
 * protection, returning `null` if the owning generation is aborted while waiting.
 *
 * @param name - Tool name to execute.
 * @param args - JSON argument string.
 * @param signal - Abort signal for the generation that requested the tool.
 * @param allowedTools - Set of tool names enabled in the active inference preset.
 * @returns The tool's string result, or `null` when the generation was aborted.
 */
async function executeToolRespectingAbort(
  name: string,
  args: string,
  signal: AbortSignal,
  allowedTools: ReadonlySet<string>,
): Promise<string | null> {
  if (signal.aborted) return null;
  const execution = executeTool(name, args, { allowedTools, signal });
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
 * Inputs for executing the per-tool approval and execution loop on a turn
 * whose `finish_reason === "tool_calls"`.
 */
export interface RunToolCallLoopParams {
  /** Owning chat ID. */
  chatId: string;
  /** Assistant message row ID that emitted `toolCalls`. */
  assistantMessageId: string;
  /** Active generation session ID. */
  generationId: string;
  /** Non-empty list of tool calls accumulated from the SSE stream. */
  toolCalls: AccumulatedToolCall[];
  /** Completion timings reported by llama-server for this turn. */
  timings: LlamaTimings;
  /** Tool function names explicitly enabled in the active inference preset. */
  allowedToolNames: ReadonlySet<string>;
  /** Current recursive tool-call depth. */
  toolRecursionDepth: number;
  /** Abort signal for the active generation. */
  abortSignal: AbortSignal;
  /** Shared finalizer owning persistence, metrics, and terminal frames. */
  finalizer: GenerationFinalizer;
}

/**
 * Runs sequential user approval and execution for every tool call emitted in a
 * single assistant turn.
 *
 * - Rejects any tool outside `allowedToolNames` before prompting for approval.
 * - Broadcasts `tool_approval_state` per tool call so only the currently awaited
 *   tool displays active Approve/Reject controls, and clears pending state while
 *   each approved tool executes.
 * - Persists user-edited arguments back into `tool_calls_json` in SQLite.
 *
 * @param params - Tool loop context, allowlist, and finalizer.
 * @returns `{ shouldRecurse: true }` when all calls finished and a follow-up completion should run.
 */
export async function runToolCallLoop(
  params: RunToolCallLoopParams,
): Promise<{ shouldRecurse: boolean }> {
  const {
    chatId,
    assistantMessageId,
    generationId,
    toolCalls,
    timings,
    allowedToolNames,
    toolRecursionDepth,
    abortSignal,
    finalizer,
  } = params;

  broadcast({
    type: "tool_call",
    chatId,
    messageId: assistantMessageId,
    generationId,
    toolCalls,
  });

  const thinkingDurationMs = await finalizer.persistToolCallTurn(toolCalls, timings);

  /**
   * Records error tool-result rows for `fromIndex` and all remaining calls so
   * the transcript never ends with dangling `tool_calls` entries.
   *
   * @param fromIndex - First unresolved tool index.
   * @param decisionReason - Reason those calls were not executed.
   * @returns No return value.
   */
  const recordUnresolvedToolCalls = async (
    fromIndex: number,
    decisionReason: string | undefined,
  ): Promise<void> => {
    for (let index = fromIndex; index < toolCalls.length; index++) {
      const pending = toolCalls[index];
      if (!pending) continue;
      await recordToolResultMessage(chatId, pending.id, toolDecisionErrorContent(decisionReason));
    }
  };

  for (let toolIndex = 0; toolIndex < toolCalls.length; toolIndex++) {
    const tc = toolCalls[toolIndex];
    if (!tc) continue;

    if (abortSignal.aborted) {
      await recordUnresolvedToolCalls(toolIndex, "cancelled");
      finalizer.finalizeToolLoopTerminal({
        stopReason: "cancelled",
        timings,
        thinkingDurationMs,
      });
      return { shouldRecurse: false };
    }

    // Enforce the active inference preset's tool allowlist BEFORE prompting
    // the user for approval or invoking any executable tool.
    if (!allowedToolNames.has(tc.function.name)) {
      logWarn("[toolLoop] Blocked tool call not enabled in active inference preset", {
        chatId,
        assistantMessageId,
        toolCallId: tc.id,
        toolName: tc.function.name,
      });
      await recordToolResultMessage(
        chatId,
        tc.id,
        JSON.stringify({
          error: `Tool ${tc.function.name} is not enabled in the active inference preset.`,
        }),
      );
      continue;
    }

    broadcast({
      type: "tool_approval_state",
      chatId,
      messageId: assistantMessageId,
      generationId,
      pending: true,
      toolCallId: tc.id,
      reason: "awaiting_user",
    });

    const { approved, editedArguments, reason } = await waitForToolApproval(
      chatId,
      tc.id,
      generationId,
    );

    if (!approved || abortSignal.aborted) {
      const decisionReason = abortSignal.aborted ? "cancelled" : (reason ?? "rejected");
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
      if (!abortSignal.aborted) {
        broadcast({
          type: "error",
          chatId,
          messageId: assistantMessageId,
          generationId,
          message: getToolApprovalFailureMessage(reason),
        });
      }
      await recordUnresolvedToolCalls(toolIndex, decisionReason);
      finalizer.finalizeToolLoopTerminal({
        stopReason: abortSignal.aborted ? "cancelled" : "error",
        timings,
        thinkingDurationMs,
      });
      return { shouldRecurse: false };
    }

    // Clear the pending approval state immediately while this tool executes so
    // no later ToolCard displays active approval controls prematurely.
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

    if (editedArguments !== undefined && editedArguments !== tc.function.arguments) {
      tc.function.arguments = editedArguments;
      finalizer.updatePersistedToolCalls(toolCalls);
      broadcast({
        type: "tool_call",
        chatId,
        messageId: assistantMessageId,
        generationId,
        toolCalls,
      });
    }

    const toolResult = await executeToolRespectingAbort(
      tc.function.name,
      tc.function.arguments,
      abortSignal,
      allowedToolNames,
    );
    if (toolResult === null) {
      await recordUnresolvedToolCalls(toolIndex, "cancelled");
      finalizer.finalizeToolLoopTerminal({
        stopReason: "cancelled",
        timings,
        thinkingDurationMs,
      });
      return { shouldRecurse: false };
    }

    await recordToolResultMessage(chatId, tc.id, toolResult);
  }

  if (abortSignal.aborted) {
    finalizer.finalizeToolLoopTerminal({
      stopReason: "cancelled",
      timings,
      thinkingDurationMs,
    });
    return { shouldRecurse: false };
  }

  if (toolRecursionDepth >= MAX_TOOL_RECURSION_DEPTH) {
    const recursionMessage = `Tool recursion limit (${MAX_TOOL_RECURSION_DEPTH}) reached for chat ${chatId}.`;
    logWarn(recursionMessage);
    finalizer.finalizeToolLoopTerminal({
      stopReason: "error",
      timings,
      thinkingDurationMs,
      errorMessage: recursionMessage,
    });
    return { shouldRecurse: false };
  }

  finalizer.finalizeToolLoopTerminal({
    stopReason: "tool_calls",
    timings,
    thinkingDurationMs,
  });
  return { shouldRecurse: true };
}
