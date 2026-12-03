/**
 * @packageDocumentation
 * JSON Schema to GBNF compiler and tool calling utilities.
 */

/**
 * Converts JSON Schema to GBNF (Grammar-Based Network Format) using json2gbnf.
 */
import json2gbnf from "json2gbnf";
import { logError } from "./logger";
import { getExecutableTool } from "./toolRegistry";

/**
 * Converts a JSON Schema object into a GBNF grammar string for constrained model output.
 *
 * @param schema - The JSON Schema defining the expected output structure.
 * @returns The compiled GBNF grammar string.
 */
export function generateGrammarFromSchema(schema: Record<string, unknown>): string {
  try {
    return json2gbnf(schema);
  } catch (error) {
    logError("Failed to compile JSON schema to GBNF", error);
    return "";
  }
}

type PendingToolApproval = {
  chatId: string;
  generationId?: string | undefined;
  resolve: (decision: ToolApprovalDecision) => void;
  timer: ReturnType<typeof setTimeout>;
};

export type ToolApprovalDecision = {
  approved: boolean;
  editedArguments?: string | undefined;
  reason?: "approved" | "rejected" | "timeout" | "cancelled" | "disconnected" | "unloaded";
};

const pendingApprovals = new Map<string, PendingToolApproval>();
let toolApprovalTimeoutMs = 120_000;

/**
 * Resolves and removes a pending tool approval entry.
 *
 * @param toolCallId - Unique tool-call identifier waiting for a user decision.
 * @param decision - Final decision that should resolve the pending approval promise.
 * @returns `true` when a pending approval was found and settled.
 */
function settlePendingApproval(toolCallId: string, decision: ToolApprovalDecision): boolean {
  const pending = pendingApprovals.get(toolCallId);
  if (!pending) {
    return false;
  }

  clearTimeout(pending.timer);
  pendingApprovals.delete(toolCallId);
  pending.resolve(decision);
  return true;
}

/**
 * Overrides the default tool approval timeout for tests.
 *
 * @param timeoutMs - Timeout in milliseconds.
 * @returns No return value.
 * @internal
 */
export function __setToolApprovalTimeoutMs(timeoutMs: number): void {
  toolApprovalTimeoutMs = timeoutMs;
}

/**
 * Waits for a user to approve or edit a tool call via the UI.
 *
 * If an older pending entry already exists for the same `toolCallId`, it is
 * settled as cancelled before the new entry is registered so neither its
 * promise nor its timer can leak.
 *
 * @param chatId - The chat ID this tool call belongs to.
 * @param toolCallId - The unique ID of the tool call.
 * @param generationId - Optional generation identifier used to scope cleanup.
 * @returns A promise resolving to the user's decision (approval and optional edited arguments).
 */
export function waitForToolApproval(
  chatId: string,
  toolCallId: string,
  generationId?: string,
): Promise<ToolApprovalDecision> {
  if (pendingApprovals.has(toolCallId)) {
    settlePendingApproval(toolCallId, { approved: false, reason: "cancelled" });
  }
  return new Promise((resolve) => {
    const timer = setTimeout(() => {
      if (pendingApprovals.get(toolCallId)?.timer !== timer) return;
      settlePendingApproval(toolCallId, { approved: false, reason: "timeout" });
    }, toolApprovalTimeoutMs);
    pendingApprovals.set(toolCallId, { chatId, generationId, resolve, timer });
  });
}

/**
 * Cancels pending tool approvals for a specific generation, chat, or all chats.
 *
 * @param chatId - Optional chat ID used to limit which pending approvals are cancelled.
 * @param reason - Cancellation reason propagated back to the suspended generation.
 * @param generationId - Optional generation ID so a finishing turn cannot cancel a newer turn's approval.
 * @returns No return value.
 */
export function cancelPendingApprovals(
  chatId?: string,
  reason: "cancelled" | "disconnected" | "unloaded" = "cancelled",
  generationId?: string,
) {
  for (const [id, pending] of pendingApprovals.entries()) {
    const chatMatches = !chatId || pending.chatId === chatId;
    const generationMatches = !generationId || pending.generationId === generationId;
    if (chatMatches && generationMatches) {
      clearTimeout(pending.timer);
      pending.resolve({ approved: false, reason });
      pendingApprovals.delete(id);
    }
  }
}

/**
 * Releases the execution hold for an pending tool once user responds.
 *
 * @param toolCallId - Explicit lookup identifier mapped to pending interaction.
 * @param approved - Action explicitly sanctioned by the user natively.
 * @param editedArguments - Parameter string mapped for execution bypass/override.
 * @param chatId - Chat that must own the pending approval when the caller supplies one.
 * @returns `resolved` when the pending approval was settled, `not_found` when none is waiting, or `chat_mismatch` when the chat does not own it.
 */
export function resolveToolApproval(
  toolCallId: string,
  approved: boolean,
  editedArguments?: string | undefined,
  chatId?: string,
): "resolved" | "not_found" | "chat_mismatch" {
  const pending = pendingApprovals.get(toolCallId);
  if (!pending) return "not_found";
  if (chatId !== undefined && pending.chatId !== chatId) {
    logError("Rejected tool approval for mismatched chat", { toolCallId, chatId });
    return "chat_mismatch";
  }
  settlePendingApproval(toolCallId, {
    approved,
    editedArguments,
    reason: approved ? "approved" : "rejected",
  });
  return "resolved";
}

/**
 * Serializes a tool `execute` return value into the string stored on a tool message.
 *
 * @param result - Value returned by a tool module's `execute` function.
 * @returns JSON string payload for the tool role message.
 */
function serializeToolResult(result: unknown): string {
  if (typeof result === "string") {
    return result;
  }
  if (result === undefined) {
    return JSON.stringify({ result: null });
  }
  try {
    return JSON.stringify(result);
  } catch {
    return JSON.stringify({ error: "Tool result could not be serialized." });
  }
}

/**
 * Executes a discovered built-in or user TypeScript tool.
 *
 * @param name - The name of the tool to execute.
 * @param args - The JSON stringified arguments for the tool.
 * @returns The stringified result of the tool execution.
 */
export async function executeTool(name: string, args: string): Promise<string> {
  let parsedArgs: Record<string, unknown> = {};
  try {
    const parsed: unknown = JSON.parse(args || "{}");
    if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
      return JSON.stringify({ error: "Tool arguments must be a JSON object." });
    }
    parsedArgs = parsed as Record<string, unknown>;
  } catch {
    return JSON.stringify({ error: "Malformed tool arguments: invalid JSON." });
  }

  const tool = await getExecutableTool(name);
  if (!tool) {
    return JSON.stringify({ error: `Tool ${name} not found.` });
  }

  try {
    return serializeToolResult(await tool.execute(parsedArgs));
  } catch (error: unknown) {
    return JSON.stringify({ error: error instanceof Error ? error.message : String(error) });
  }
}
