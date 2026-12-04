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
  toolCallId: string;
  generationId?: string | undefined;
  resolve: (decision: ToolApprovalDecision) => void;
  timer: ReturnType<typeof setTimeout>;
};

export type ToolApprovalDecision = {
  approved: boolean;
  editedArguments?: string | undefined;
  reason?: "approved" | "rejected" | "timeout" | "cancelled" | "disconnected" | "unloaded";
};

/**
 * Execution guardrails applied when running a tool on behalf of a generation.
 */
export interface ExecuteToolOptions {
  /** When set, only tool names present in this allowlist may execute. */
  allowedTools?: ReadonlySet<string> | undefined;
  /** Optional abort signal propagated to the tool and raced against execution. */
  signal?: AbortSignal | undefined;
  /** Maximum milliseconds to wait for tool completion (`0` disables the timeout). */
  timeoutMs?: number | undefined;
}

/** Maximum character length permitted for a serialized tool result payload. */
export const MAX_TOOL_RESULT_CHARS = 200_000;

const DEFAULT_TOOL_EXECUTION_TIMEOUT_MS = 30_000;

const pendingApprovals = new Map<string, PendingToolApproval>();
let toolApprovalTimeoutMs = 120_000;
let defaultToolExecutionTimeoutMs = DEFAULT_TOOL_EXECUTION_TIMEOUT_MS;

/**
 * Builds the composite map key scoping a pending approval to its owning chat.
 *
 * Local models frequently reuse short tool-call IDs such as `"call_0"` or `"0"`
 * across concurrent chats; scoping the key prevents cross-chat collisions.
 *
 * @param chatId - Owning chat ID.
 * @param toolCallId - Tool-call identifier emitted by the model.
 * @returns Composite map key.
 */
function pendingApprovalKey(chatId: string, toolCallId: string): string {
  return `${chatId}\0${toolCallId}`;
}

/**
 * Resolves and removes a pending tool approval entry by composite map key.
 *
 * @param key - Composite `${chatId}\0${toolCallId}` key waiting for a decision.
 * @param decision - Final decision that should resolve the pending approval promise.
 * @returns `true` when a pending approval was found and settled.
 */
function settlePendingApproval(key: string, decision: ToolApprovalDecision): boolean {
  const pending = pendingApprovals.get(key);
  if (!pending) {
    return false;
  }

  clearTimeout(pending.timer);
  pendingApprovals.delete(key);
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
 * Overrides the default in-process tool execution timeout for tests.
 *
 * @param timeoutMs - Timeout in milliseconds (`0` disables the timeout).
 * @returns No return value.
 * @internal
 */
export function __setToolExecutionTimeoutMs(timeoutMs: number): void {
  defaultToolExecutionTimeoutMs = timeoutMs;
}

/**
 * Waits for a user to approve or edit a tool call via the UI.
 *
 * Pending approvals are keyed by `(chatId, toolCallId)` so concurrent chats
 * using identical model-generated IDs (such as `"call_0"`) do not cancel each
 * other. If an older pending entry already exists for the same `(chatId, toolCallId)`,
 * it is settled as cancelled before the new entry is registered so neither its
 * promise nor its timer can leak.
 *
 * @param chatId - The chat ID this tool call belongs to.
 * @param toolCallId - The unique ID of the tool call within the chat.
 * @param generationId - Optional generation identifier used to scope cleanup.
 * @returns A promise resolving to the user's decision (approval and optional edited arguments).
 */
export function waitForToolApproval(
  chatId: string,
  toolCallId: string,
  generationId?: string,
): Promise<ToolApprovalDecision> {
  const key = pendingApprovalKey(chatId, toolCallId);
  if (pendingApprovals.has(key)) {
    settlePendingApproval(key, { approved: false, reason: "cancelled" });
  }
  return new Promise((resolve) => {
    const timer = setTimeout(() => {
      if (pendingApprovals.get(key)?.timer !== timer) return;
      settlePendingApproval(key, { approved: false, reason: "timeout" });
    }, toolApprovalTimeoutMs);
    pendingApprovals.set(key, { chatId, toolCallId, generationId, resolve, timer });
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
  for (const [key, pending] of pendingApprovals.entries()) {
    const chatMatches = !chatId || pending.chatId === chatId;
    const generationMatches = !generationId || pending.generationId === generationId;
    if (chatMatches && generationMatches) {
      clearTimeout(pending.timer);
      pending.resolve({ approved: false, reason });
      pendingApprovals.delete(key);
    }
  }
}

/**
 * Releases the execution hold for a pending tool once the user responds.
 *
 * @param toolCallId - Explicit lookup identifier mapped to pending interaction.
 * @param approved - Action explicitly sanctioned by the user natively.
 * @param editedArguments - Parameter string mapped for execution bypass/override.
 * @param chatId - Chat that must own the pending approval when the caller supplies one.
 * @returns `resolved` when the pending approval was settled, `not_found` when none is waiting, or `chat_mismatch` when another chat owns `toolCallId`.
 */
export function resolveToolApproval(
  toolCallId: string,
  approved: boolean,
  editedArguments?: string | undefined,
  chatId?: string,
): "resolved" | "not_found" | "chat_mismatch" {
  const decision: ToolApprovalDecision = {
    approved,
    editedArguments,
    reason: approved ? "approved" : "rejected",
  };

  if (chatId !== undefined) {
    const exactKey = pendingApprovalKey(chatId, toolCallId);
    if (pendingApprovals.has(exactKey)) {
      settlePendingApproval(exactKey, decision);
      return "resolved";
    }
    for (const pending of pendingApprovals.values()) {
      if (pending.toolCallId === toolCallId) {
        logError("Rejected tool approval for mismatched chat", { toolCallId, chatId });
        return "chat_mismatch";
      }
    }
    return "not_found";
  }

  for (const [key, pending] of pendingApprovals.entries()) {
    if (pending.toolCallId === toolCallId) {
      settlePendingApproval(key, decision);
      return "resolved";
    }
  }
  return "not_found";
}

/**
 * Bounds a serialized tool payload to {@link MAX_TOOL_RESULT_CHARS} while keeping
 * valid JSON so oversized custom tool outputs cannot bloat SQLite or WebSocket frames.
 *
 * @param serialized - Raw serialized tool result string.
 * @returns Original string when within the limit, or a bounded JSON envelope.
 */
function clampSerializedToolResult(serialized: string): string {
  if (serialized.length <= MAX_TOOL_RESULT_CHARS) {
    return serialized;
  }
  const metadataOverhead = 256;
  let previewLen = Math.max(0, MAX_TOOL_RESULT_CHARS - metadataOverhead);
  while (previewLen >= 0) {
    const candidate = JSON.stringify({
      truncated: true,
      originalLength: serialized.length,
      content: serialized.slice(0, previewLen),
    });
    if (candidate.length <= MAX_TOOL_RESULT_CHARS || previewLen === 0) {
      return candidate.length <= MAX_TOOL_RESULT_CHARS
        ? candidate
        : JSON.stringify({ truncated: true, originalLength: serialized.length });
    }
    const nextLen = Math.floor(
      (previewLen * (MAX_TOOL_RESULT_CHARS - metadataOverhead)) / candidate.length,
    );
    previewLen = nextLen < previewLen ? nextLen : Math.max(0, previewLen - 1);
  }
  return JSON.stringify({ truncated: true, originalLength: serialized.length });
}

/**
 * Serializes a tool `execute` return value into the string stored on a tool message.
 *
 * @param result - Value returned by a tool module's `execute` function.
 * @returns Bounded JSON string payload for the tool role message.
 */
function serializeToolResult(result: unknown): string {
  if (typeof result === "string") {
    return clampSerializedToolResult(result);
  }
  if (result === undefined) {
    return JSON.stringify({ result: null });
  }
  try {
    return clampSerializedToolResult(JSON.stringify(result));
  } catch {
    return JSON.stringify({ error: "Tool result could not be serialized." });
  }
}

/**
 * Executes a discovered built-in or user TypeScript tool with allowlist,
 * timeout, abort-signal, and output-size guardrails.
 *
 * @param name - The name of the tool to execute.
 * @param args - The JSON stringified arguments for the tool.
 * @param options - Optional execution allowlist, abort signal, and timeout ceiling.
 * @returns The stringified result of the tool execution.
 */
export async function executeTool(
  name: string,
  args: string,
  options?: ExecuteToolOptions,
): Promise<string> {
  if (options?.allowedTools !== undefined && !options.allowedTools.has(name)) {
    return JSON.stringify({
      error: `Tool ${name} is not enabled in the active inference preset.`,
    });
  }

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

  if (options?.signal?.aborted) {
    return JSON.stringify({ error: "Tool execution cancelled." });
  }

  const tool = await getExecutableTool(name);
  if (!tool) {
    return JSON.stringify({ error: `Tool ${name} not found.` });
  }

  const timeoutMs =
    options?.timeoutMs !== undefined ? options.timeoutMs : defaultToolExecutionTimeoutMs;
  const toolAbortController = new AbortController();
  let timeoutId: ReturnType<typeof setTimeout> | undefined;
  let onExternalAbort: (() => void) | undefined;

  try {
    const executionPromise = Promise.resolve().then(() =>
      tool.execute(parsedArgs, { signal: toolAbortController.signal }),
    );

    const racers: Promise<
      { kind: "result"; value: unknown } | { kind: "timeout" } | { kind: "aborted" }
    >[] = [executionPromise.then((value) => ({ kind: "result" as const, value }))];

    if (options?.signal) {
      const externalSignal = options.signal;
      racers.push(
        new Promise<{ kind: "aborted" }>((resolve) => {
          onExternalAbort = () => {
            toolAbortController.abort();
            resolve({ kind: "aborted" });
          };
          if (externalSignal.aborted) {
            onExternalAbort();
            return;
          }
          externalSignal.addEventListener("abort", onExternalAbort, { once: true });
        }),
      );
    }

    if (Number.isFinite(timeoutMs) && timeoutMs > 0) {
      racers.push(
        new Promise<{ kind: "timeout" }>((resolve) => {
          timeoutId = setTimeout(() => {
            toolAbortController.abort();
            resolve({ kind: "timeout" });
          }, timeoutMs);
        }),
      );
    }

    const outcome = await Promise.race(racers);
    if (outcome.kind === "timeout") {
      void executionPromise.catch(() => {});
      return JSON.stringify({ error: `Tool ${name} timed out after ${timeoutMs}ms.` });
    }
    if (outcome.kind === "aborted") {
      void executionPromise.catch(() => {});
      return JSON.stringify({ error: "Tool execution cancelled." });
    }
    return serializeToolResult(outcome.value);
  } catch (error: unknown) {
    return JSON.stringify({ error: error instanceof Error ? error.message : String(error) });
  } finally {
    if (timeoutId !== undefined) clearTimeout(timeoutId);
    if (options?.signal && onExternalAbort) {
      options.signal.removeEventListener("abort", onExternalAbort);
    }
  }
}
