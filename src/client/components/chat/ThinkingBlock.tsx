/**
 * @packageDocumentation
 * Provides the ThinkingBlock component for rendering language model "thinking" or reasoning steps.
 */

import { ChevronDown, ChevronRight, Loader2 } from "lucide-react";
import { memo, useEffect, useMemo, useRef, useState } from "react";
import { thinkingHeaderLabel } from "../../../shared/generationMetrics";
import { normalizeThinkingTrace, THINKING_TRACE_BODY_CLASS } from "../../../shared/thinkingDisplay";
import { StreamingMarkdown, useThrottledValue } from "./markdownPipeline";

const LIVE_THINKING_THROTTLE_MS = 200;
const MAX_THINKING_EXPANDED_OVERRIDES = 500;

/**
 * Bounded per-message map of manual expand/collapse toggles so user choices
 * survive transcript virtualization unmounts and streaming-to-final transitions.
 */
const thinkingExpandedOverrides = new Map<string, boolean>();

/**
 * Records a user's manual expand/collapse choice for a thinking block.
 *
 * @param messageId - Owning message identifier.
 * @param expanded - Desired expanded state.
 * @returns No return value.
 */
function recordThinkingExpandedOverride(messageId: string, expanded: boolean): void {
  thinkingExpandedOverrides.delete(messageId);
  thinkingExpandedOverrides.set(messageId, expanded);
  while (thinkingExpandedOverrides.size > MAX_THINKING_EXPANDED_OVERRIDES) {
    const oldest = thinkingExpandedOverrides.keys().next().value;
    if (oldest === undefined) break;
    thinkingExpandedOverrides.delete(oldest);
  }
}

/**
 * Properties for the ThinkingBlock component.
 */
interface ThinkingBlockProps {
  /** Optional message identifier used to preserve manual expand/collapse toggles across virtualized mounts. */
  messageId?: string | undefined;
  /** The text content of the thinking block. */
  content: string;
  /** Whether the block is currently generating live. */
  isLive?: boolean;
  /** Wall-clock thinking duration in milliseconds, once known. */
  durationMs?: number | undefined;
}

/**
 * Renders a thinking trace without subscribing to the elapsed-time ticker.
 *
 * @param props - Markdown source and streaming state for the trace.
 * @returns The memoized markdown body.
 */
const ThinkingTraceBody = memo(function ThinkingTraceBody({
  content,
  isLive,
}: {
  content: string;
  isLive: boolean;
}) {
  const normalized = useMemo(() => normalizeThinkingTrace(content), [content]);
  return (
    <div data-testid="thinking-trace" className={THINKING_TRACE_BODY_CLASS}>
      <StreamingMarkdown content={normalized} isStreaming={isLive} highlight={false} />
    </div>
  );
});

/**
 * Updates the live thinking label on a short interval.
 *
 * The ticker is its own component so each tick does not re-parse the trace.
 *
 * @param props - Whether the trace is live and the duration to show after it ends.
 * @returns The header label text.
 */
function ThinkingElapsedLabel({
  isLive,
  durationMs,
}: {
  isLive: boolean;
  durationMs: number | undefined;
}) {
  const [liveElapsedMs, setLiveElapsedMs] = useState(0);

  useEffect(() => {
    if (!isLive) {
      setLiveElapsedMs(0);
      return;
    }
    const startedAt = Date.now();
    setLiveElapsedMs(0);
    const timer = window.setInterval(() => {
      setLiveElapsedMs(Date.now() - startedAt);
    }, 100);
    return () => window.clearInterval(timer);
  }, [isLive]);

  return <>{thinkingHeaderLabel(isLive, liveElapsedMs, durationMs)}</>;
}

/**
 * A collapsible block for displaying large "thinking" reasoning outputs from models.
 *
 * @param props - The component properties: {@link ThinkingBlockProps}.
 * @returns The rendered React element.
 */
export const ThinkingBlock = memo(function ThinkingBlock({
  messageId,
  content,
  isLive,
  durationMs,
}: ThinkingBlockProps) {
  const [isExpanded, setIsExpanded] = useState(() => {
    if (messageId && thinkingExpandedOverrides.has(messageId)) {
      return thinkingExpandedOverrides.get(messageId) ?? Boolean(isLive);
    }
    return Boolean(isLive);
  });
  const prevIsLiveRef = useRef(Boolean(isLive));
  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const autoScrollEnabledRef = useRef(true);
  // Avoid throttling or publishing intermediate updates while the trace is collapsed.
  const activeContent = isExpanded ? content : "";
  const throttledContent = useThrottledValue(
    activeContent,
    LIVE_THINKING_THROTTLE_MS,
    Boolean(isLive) && isExpanded,
  );

  useEffect(() => {
    const liveNow = Boolean(isLive);
    if (prevIsLiveRef.current === liveNow) return;
    prevIsLiveRef.current = liveNow;
    const hasOverride = Boolean(messageId && thinkingExpandedOverrides.has(messageId));
    if (!hasOverride) {
      setIsExpanded(liveNow);
    }
    if (liveNow) {
      autoScrollEnabledRef.current = true;
    }
  }, [isLive, messageId]);

  useEffect(() => {
    if (!throttledContent || !isLive || !isExpanded || !autoScrollEnabledRef.current) return;
    const node = scrollContainerRef.current;
    if (!node) return;
    node.scrollTop = node.scrollHeight;
  }, [isLive, isExpanded, throttledContent]);

  /**
   * Tracks whether the user stayed near the bottom of the live thinking viewport
   * so manual upward scrolling is respected while streaming.
   *
   * @returns No return value.
   */
  const handleTraceScroll = () => {
    const node = scrollContainerRef.current;
    if (!node) return;
    autoScrollEnabledRef.current =
      node.scrollHeight - Math.ceil(node.scrollTop) - node.clientHeight < 24;
  };

  /**
   * Toggles expansion and persists the user's explicit preference for this message.
   *
   * @returns No return value.
   */
  const handleToggleExpanded = () => {
    setIsExpanded((prev) => {
      const next = !prev;
      if (messageId) {
        recordThinkingExpandedOverride(messageId, next);
      }
      return next;
    });
  };

  return (
    <div className="mb-2 max-w-[85%] border border-[var(--color-border)] rounded-lg bg-[var(--color-surface)]/50 overflow-hidden text-sm animate-in fade-in slide-in-from-left-2 duration-500">
      <button
        type="button"
        onClick={handleToggleExpanded}
        aria-expanded={isExpanded}
        aria-label={isExpanded ? "Collapse thinking trace" : "Expand thinking trace"}
        className="w-full flex items-center px-3 py-2 text-[var(--color-text-muted)] hover:bg-[var(--color-surface-elevated)] transition-colors hover:text-[var(--color-text-primary)]">
        {isExpanded ? (
          <ChevronDown size={14} className="mr-2 shrink-0" />
        ) : (
          <ChevronRight size={14} className="mr-2 shrink-0" />
        )}
        <span className="font-mono text-xs font-semibold tracking-wide flex items-center gap-2">
          <ThinkingElapsedLabel isLive={!!isLive} durationMs={durationMs} />
          {isLive && <Loader2 size={10} className="animate-spin text-[var(--color-accent)]" />}
        </span>
      </button>

      {isExpanded && (
        <div
          ref={scrollContainerRef}
          onScroll={handleTraceScroll}
          className="p-3 pt-1 border-t border-[var(--color-border)] text-[var(--color-text-secondary)] font-mono opacity-80 overflow-auto max-h-[400px]">
          <ThinkingTraceBody content={throttledContent} isLive={Boolean(isLive)} />
        </div>
      )}
    </div>
  );
});
