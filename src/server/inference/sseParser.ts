/**
 * @packageDocumentation
 * Spec-compliant Server-Sent Events (SSE) parser and tool-call delta accumulator
 * for streaming llama-server `/v1/chat/completions` responses.
 */

import type { LlamaTimings } from "../../shared/types";
import { logWarn } from "../logger";

/** Maximum buffered characters allowed across incomplete SSE lines/events before aborting. */
export const MAX_SSE_BUFFER_CHARS = 16 * 1024 * 1024;

/**
 * Incremental OpenAI-style tool-call delta chunk emitted inside an SSE choice.
 */
export interface SseToolCallDelta {
  /** Zero-based tool-call slot index within the assistant turn. */
  index?: number | undefined;
  /** Optional tool-call ID (may be omitted or empty on continuation deltas or non-compliant servers). */
  id?: string | undefined;
  /** Incremental function metadata. */
  function?: {
    /** Partial or complete function name. */
    name?: string | undefined;
    /** Partial or complete JSON argument fragment. */
    arguments?: string | undefined;
  };
}

/**
 * Parsed JSON payload of one `/v1/chat/completions` SSE event.
 */
export interface SseCompletionPayload {
  /** Completion choice deltas emitted by llama-server. */
  choices?: {
    /** Incremental assistant content, native reasoning, and tool calls. */
    delta?: {
      /** Incremental visible/tagged assistant text. */
      content?: string | undefined;
      /** Incremental native reasoning text. */
      reasoning_content?: string | undefined;
      /** Incremental tool-call chunks. */
      tool_calls?: SseToolCallDelta[] | undefined;
    };
    /** Terminal finish reason for this turn (`"stop"`, `"length"`, `"tool_calls"`, etc.). */
    finish_reason?: string | null | undefined;
  }[];
  /** Optional completion timings included per-token (`timings_per_token`) and on the terminal chunk. */
  timings?: LlamaTimings | undefined;
  /** Optional live prompt-evaluation progress emitted when `return_progress: true` is set. */
  prompt_progress?:
    | {
        /** Total prompt tokens to evaluate. */
        total?: number | undefined;
        /** Prompt tokens reused from KV cache. */
        cache?: number | undefined;
        /** Prompt tokens processed so far. */
        processed?: number | undefined;
        /** Elapsed prompt-processing milliseconds. */
        time_ms?: number | undefined;
      }
    | undefined;
}

/**
 * Completed function tool call assembled from one or more SSE deltas.
 */
export interface AccumulatedToolCall {
  /** Guaranteed non-empty tool-call identifier (UUID fallback when omitted by server). */
  id: string;
  /** Tool call type, always `"function"`. */
  type: "function";
  /** Reconstructed function name and JSON arguments string. */
  function: {
    /** Function name to invoke. */
    name: string;
    /** Concatenated JSON argument string. */
    arguments: string;
  };
}

/**
 * Internal mutable slot tracking whether the ID came from the server or a UUID fallback.
 */
export interface ToolCallAccumulatorSlot {
  /** Current tool-call ID (explicit server ID or fallback UUID). */
  id: string;
  /** Whether `id` was supplied by the model server rather than synthesized. */
  hasExplicitId: boolean;
  /** Tool call type, always `"function"`. */
  type: "function";
  /** Concatenated function name and arguments. */
  function: {
    /** Function name. */
    name: string;
    /** Raw arguments string. */
    arguments: string;
  };
}

/**
 * Stateful SSE event parser that buffers multi-line `data:` fields until a
 * blank-line event boundary (or stream EOF) before parsing JSON.
 */
export class SseEventParser {
  private lineBuffer = "";
  private firstDataLine: string | null = null;
  private extraDataLines: string[] | null = null;
  private pendingDataChars = 0;
  private trailingCr = false;

  /**
   * Feeds a decoded UTF-8 text chunk and returns every complete JSON event
   * delimited by blank lines within the chunk.
   *
   * @param chunk - Newly decoded text from the response stream.
   * @returns Parsed JSON payloads in arrival order.
   * @throws When the buffered incomplete SSE event exceeds {@link MAX_SSE_BUFFER_CHARS}.
   */
  push(chunk: string): SseCompletionPayload[] {
    if (!chunk) return [];
    let lineStart = 0;
    if (this.trailingCr) {
      this.trailingCr = false;
      if (chunk.charCodeAt(0) === 10) {
        lineStart = 1;
      }
    }

    const events: SseCompletionPayload[] = [];
    const len = chunk.length;
    const firstCr = chunk.indexOf("\r", lineStart);

    if (firstCr === -1) {
      // Fast path: LF-only chunks (the default for llama-server) scan via native indexOf("\n").
      while (lineStart < len) {
        const nl = chunk.indexOf("\n", lineStart);
        if (nl === -1) break;
        const piece = chunk.slice(lineStart, nl);
        const fullLine = this.lineBuffer ? this.lineBuffer + piece : piece;
        this.lineBuffer = "";
        this.processLine(fullLine, events);
        lineStart = nl + 1;
      }
    } else {
      let nextCr = firstCr;
      let nextNl = chunk.indexOf("\n", lineStart);
      while (lineStart < len) {
        let breakAt: number;
        let isCr: boolean;
        if (nextCr !== -1 && (nextNl === -1 || nextCr < nextNl)) {
          breakAt = nextCr;
          isCr = true;
        } else if (nextNl !== -1) {
          breakAt = nextNl;
          isCr = false;
        } else {
          break;
        }

        const piece = chunk.slice(lineStart, breakAt);
        const fullLine = this.lineBuffer ? this.lineBuffer + piece : piece;
        this.lineBuffer = "";
        this.processLine(fullLine, events);

        if (isCr) {
          if (breakAt + 1 < len) {
            if (chunk.charCodeAt(breakAt + 1) === 10) {
              lineStart = breakAt + 2;
              nextNl = chunk.indexOf("\n", lineStart);
            } else {
              lineStart = breakAt + 1;
            }
          } else {
            this.trailingCr = true;
            lineStart = len;
          }
          nextCr = lineStart < len ? chunk.indexOf("\r", lineStart) : -1;
        } else {
          lineStart = breakAt + 1;
          nextNl = lineStart < len ? chunk.indexOf("\n", lineStart) : -1;
        }
      }
    }

    if (lineStart < len) {
      this.lineBuffer += chunk.slice(lineStart);
    }

    if (this.lineBuffer.length + this.pendingDataChars > MAX_SSE_BUFFER_CHARS) {
      throw new Error("Model server emitted an oversized SSE frame.");
    }

    return events;
  }

  /**
   * Flushes any trailing incomplete line and buffered `data:` event when the
   * underlying HTTP response stream closes.
   *
   * @returns Any final parsed JSON payloads remaining in the buffer.
   */
  flush(): SseCompletionPayload[] {
    const events: SseCompletionPayload[] = [];
    this.trailingCr = false;
    if (this.lineBuffer.length > 0) {
      const remaining = this.lineBuffer;
      this.lineBuffer = "";
      this.processLine(remaining, events);
    }
    this.dispatchPendingEvent(events);
    return events;
  }

  /**
   * Processes one complete SSE line according to the EventSource framing rules.
   *
   * @param line - Line stripped of its CR/LF terminator.
   * @param out - Output array for dispatched events.
   * @returns No return value.
   */
  private processLine(line: string, out: SseCompletionPayload[]): void {
    if (line === "") {
      this.dispatchPendingEvent(out);
      return;
    }
    if (line.charCodeAt(0) === 58) {
      // SSE comment/keepalive line starting with ":".
      return;
    }
    if (line.startsWith("data:")) {
      const dataStr = line.charCodeAt(5) === 32 ? line.slice(6) : line.slice(5);
      if (this.firstDataLine === null) {
        this.firstDataLine = dataStr;
      } else if (this.extraDataLines === null) {
        this.extraDataLines = [this.firstDataLine, dataStr];
      } else {
        this.extraDataLines.push(dataStr);
      }
      this.pendingDataChars += dataStr.length + 1;
      if (this.pendingDataChars > MAX_SSE_BUFFER_CHARS) {
        throw new Error("Model server emitted an oversized SSE frame.");
      }
    }
  }

  /**
   * Joins accumulated `data:` lines with `\n`, parses the resulting JSON event,
   * and logs a warning if malformed JSON is encountered instead of silently dropping it.
   *
   * @param out - Output array receiving the parsed payload.
   * @returns No return value.
   */
  private dispatchPendingEvent(out: SseCompletionPayload[]): void {
    if (this.firstDataLine === null) return;
    const payloadStr =
      this.extraDataLines !== null ? this.extraDataLines.join("\n") : this.firstDataLine;
    this.firstDataLine = null;
    this.extraDataLines = null;
    this.pendingDataChars = 0;

    if (payloadStr === "[DONE]") {
      return;
    }

    try {
      const parsed: unknown = JSON.parse(payloadStr);
      if (parsed && typeof parsed === "object") {
        out.push(parsed as SseCompletionPayload);
      } else {
        logWarn("[sseParser] Ignoring non-object SSE JSON payload", {
          preview: payloadStr.slice(0, 200),
        });
      }
    } catch (error: unknown) {
      logWarn("[sseParser] Ignoring malformed SSE JSON event", {
        preview: payloadStr.slice(0, 200),
        error: error instanceof Error ? error.message : String(error),
      });
    }
  }
}

/**
 * Folds streamed `tool_calls` deltas into indexed accumulator slots, assigning
 * a fallback UUID whenever the server omits `tc.id` so pending-approval keys
 * and persisted `tool_calls_json` rows remain valid.
 *
 * @param slots - Mutable sparse array of tool-call accumulator slots.
 * @param deltas - Incoming `choices[0].delta.tool_calls` array.
 * @returns No return value.
 */
export function accumulateToolCallDeltas(
  slots: Array<ToolCallAccumulatorSlot | undefined>,
  deltas: readonly SseToolCallDelta[],
): void {
  for (const tc of deltas) {
    const idx =
      typeof tc.index === "number" && Number.isInteger(tc.index) && tc.index >= 0 ? tc.index : 0;
    const explicitId = typeof tc.id === "string" && tc.id.trim().length > 0 ? tc.id.trim() : null;

    let slot = slots[idx];
    if (!slot) {
      slot = {
        id: explicitId ?? Bun.randomUUIDv7(),
        hasExplicitId: explicitId !== null,
        type: "function",
        function: { name: "", arguments: "" },
      };
      slots[idx] = slot;
    } else if (explicitId !== null && (!slot.hasExplicitId || slot.id !== explicitId)) {
      slot.id = explicitId;
      slot.hasExplicitId = true;
    }

    if (tc.function?.name) {
      slot.function.name += tc.function.name;
    }
    if (tc.function?.arguments) {
      slot.function.arguments += tc.function.arguments;
    }
  }
}

/**
 * Converts accumulated tool-call slots into clean serializable tool-call entries.
 *
 * @param slots - Sparse array of tool-call accumulator slots.
 * @returns Ordered, non-empty tool-call definitions with guaranteed string IDs.
 */
export function finalizeAccumulatedToolCalls(
  slots: readonly (ToolCallAccumulatorSlot | undefined)[],
): AccumulatedToolCall[] {
  const result: AccumulatedToolCall[] = [];
  for (const slot of slots) {
    if (!slot) continue;
    result.push({
      id: slot.id || Bun.randomUUIDv7(),
      type: "function",
      function: {
        name: slot.function.name,
        arguments: slot.function.arguments,
      },
    });
  }
  return result;
}
