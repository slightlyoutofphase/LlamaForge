/**
 * @packageDocumentation
 * Dedicated Zustand store for the UI debug console log ring buffer.
 *
 * Isolating logs from {@link useAppStore} ensures high-frequency backend log
 * frames only notify the mounted debug console instead of waking every
 * subscriber across the chat workspace and sidebar.
 */

import { create } from "zustand";

/** Maximum number of UI console log entries kept in memory. */
export const MAX_LOG_LINES = 5000;

/**
 * Appends a batch of log lines in a single allocation while enforcing the
 * in-memory log buffer limit, returning how many oldest lines were trimmed so
 * virtualized row keys stay monotonic.
 *
 * @param logs - Existing UI log lines.
 * @param lines - Formatted log lines to append.
 * @returns Updated log buffer and count of dropped head lines.
 */
export function appendLogLinesWithTrimCount(
  logs: string[],
  lines: readonly string[],
): { logs: string[]; dropped: number } {
  if (lines.length === 0) {
    return { logs, dropped: 0 };
  }
  const next = logs.concat(lines);
  if (next.length <= MAX_LOG_LINES) {
    return { logs: next, dropped: 0 };
  }
  const overflow = next.length - MAX_LOG_LINES;
  const minDrop = Math.max(1, Math.floor(MAX_LOG_LINES * 0.1));
  const dropCount = Math.max(overflow, minDrop);
  return { logs: next.slice(dropCount), dropped: dropCount };
}

/**
 * Appends a single log line while enforcing the in-memory log buffer size limit,
 * returning how many oldest lines were trimmed so virtualized row keys stay monotonic.
 *
 * @param logs - Existing UI log lines.
 * @param line - New formatted log line to append.
 * @returns Updated log buffer and count of dropped head lines.
 */
export function appendLogLineWithTrimCount(
  logs: string[],
  line: string,
): { logs: string[]; dropped: number } {
  return appendLogLinesWithTrimCount(logs, [line]);
}

/**
 * State and actions owned by {@link useLogStore}.
 */
export interface LogState {
  /** Circular buffer of server and client logs. */
  logs: string[];
  /** Monotonic base sequence index for `logs[0]` so virtualized log row keys stay stable across trims. */
  logStartSeq: number;
  /** Appends a batch of pre-formatted log lines in one store update. */
  appendLogLines: (lines: readonly string[]) => void;
  /** Enqueues a single formatted log entry for batched store write. */
  addLog: (level: "info" | "warn" | "error" | "debug" | "server", body: string) => void;
  /** Clears all currently stored log lines while advancing `logStartSeq`. */
  clearLogs: () => void;
}

const queuedLogLines: string[] = [];
let liveLogFrameHandle: number | null = null;

/**
 * Flushes all queued UI log lines into {@link useLogStore} in a single update.
 *
 * @returns No return value.
 */
export function flushQueuedLogLines(): void {
  if (liveLogFrameHandle !== null && typeof cancelAnimationFrame === "function") {
    cancelAnimationFrame(liveLogFrameHandle);
  }
  liveLogFrameHandle = null;
  const batch = queuedLogLines.splice(0);
  if (batch.length === 0) return;
  useLogStore.getState().appendLogLines(batch);
}

/**
 * Enqueues a formatted log line for animation-frame batched writes to {@link useLogStore}.
 *
 * @param line - Pre-formatted `[level] message` line.
 * @returns No return value.
 */
export function enqueueLogLine(line: string): void {
  queuedLogLines.push(line);
  if (liveLogFrameHandle !== null) return;
  const immediate =
    typeof requestAnimationFrame !== "function" ||
    Boolean((globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT);
  if (immediate) {
    flushQueuedLogLines();
    return;
  }
  liveLogFrameHandle = requestAnimationFrame(() => {
    liveLogFrameHandle = null;
    flushQueuedLogLines();
  });
}

/**
 * Dedicated Zustand hook for the UI debug console log stream.
 */
export const useLogStore = create<LogState>((set) => ({
  logs: [],
  logStartSeq: 0,

  appendLogLines: (lines) => {
    if (lines.length === 0) return;
    set((state) => {
      const result = appendLogLinesWithTrimCount(state.logs, lines);
      return {
        logs: result.logs,
        logStartSeq: state.logStartSeq + result.dropped,
      };
    });
  },

  addLog: (level, body) => {
    enqueueLogLine(`[${level}] ${body}`);
  },

  clearLogs: () => {
    if (liveLogFrameHandle !== null && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(liveLogFrameHandle);
    }
    liveLogFrameHandle = null;
    queuedLogLines.length = 0;
    set((state) => ({
      logs: [],
      logStartSeq: state.logStartSeq + state.logs.length,
    }));
  },
}));
