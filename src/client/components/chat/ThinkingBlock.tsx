/**
 * @packageDocumentation
 * Provides the ThinkingBlock component for rendering language model "thinking" or reasoning steps.
 */

import { ChevronDown, ChevronRight, Loader2 } from "lucide-react";
import { memo, useEffect, useRef, useState } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { thinkingHeaderLabel } from "../../../shared/generationMetrics";
import { normalizeThinkingTrace, THINKING_TRACE_BODY_CLASS } from "../../../shared/thinkingDisplay";

const THINKING_REMARK_PLUGINS = [remarkGfm, remarkMath];
const THINKING_REHYPE_PLUGINS = [rehypeKatex];
const LIVE_THINKING_THROTTLE_MS = 200;

const THINKING_MARKDOWN_COMPONENTS: Components = {
  a: ({ node: _node, ...props }) => <a {...props} target="_blank" rel="noopener noreferrer" />,
  img: ({ node: _node, src, alt, ...props }) => {
    if (typeof src === "string" && src.startsWith("/api/attachments/")) {
      return <img {...props} src={src} alt={alt ?? ""} referrerPolicy="no-referrer" />;
    }
    return (
      <span
        data-testid="blocked-external-image"
        className="inline-block rounded border border-[var(--color-border)] bg-[var(--color-surface-elevated)] px-2 py-0.5 text-xs font-mono text-[var(--color-text-muted)]">
        {alt ? `[External image blocked: ${alt}]` : "[External image blocked]"}
      </span>
    );
  },
};

/**
 * Throttles rapid live thinking updates while streaming and flushes immediately once finished.
 *
 * @param value - Latest thinking trace text.
 * @param intervalMs - Minimum milliseconds between renders while live.
 * @param enabled - Whether throttling is active.
 * @returns Text to feed into the Markdown renderer.
 */
function useThrottledThinking(value: string, intervalMs: number, enabled: boolean): string {
  const [shown, setShown] = useState(value);
  const latest = useRef(value);
  const lastFlush = useRef(0);
  latest.current = value;

  useEffect(() => {
    if (!enabled) {
      setShown(value);
      return;
    }
    const elapsed = Date.now() - lastFlush.current;
    if (lastFlush.current === 0 || elapsed >= intervalMs) {
      lastFlush.current = Date.now();
      setShown(value);
      return;
    }
    const handle = setTimeout(() => {
      lastFlush.current = Date.now();
      setShown(latest.current);
    }, intervalMs - elapsed);
    return () => clearTimeout(handle);
  }, [value, intervalMs, enabled]);

  return enabled ? shown : value;
}

/**
 * Properties for the ThinkingBlock component.
 */
interface ThinkingBlockProps {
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
 * @param props - Markdown source for the trace.
 * @returns The memoized markdown body.
 */
const ThinkingTraceBody = memo(function ThinkingTraceBody({ content }: { content: string }) {
  return (
    <div data-testid="thinking-trace" className={THINKING_TRACE_BODY_CLASS}>
      <ReactMarkdown
        remarkPlugins={THINKING_REMARK_PLUGINS}
        rehypePlugins={THINKING_REHYPE_PLUGINS}
        components={THINKING_MARKDOWN_COMPONENTS}>
        {normalizeThinkingTrace(content)}
      </ReactMarkdown>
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
  content,
  isLive,
  durationMs,
}: ThinkingBlockProps) {
  const [isExpanded, setIsExpanded] = useState(Boolean(isLive));
  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const autoScrollEnabledRef = useRef(true);
  const throttledContent = useThrottledThinking(
    content,
    LIVE_THINKING_THROTTLE_MS,
    Boolean(isLive),
  );

  useEffect(() => {
    setIsExpanded(Boolean(isLive));
    if (isLive) {
      autoScrollEnabledRef.current = true;
    }
  }, [isLive]);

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

  return (
    <div className="mb-2 max-w-[85%] border border-[var(--color-border)] rounded-lg bg-[var(--color-surface)]/50 overflow-hidden text-sm animate-in fade-in slide-in-from-left-2 duration-500">
      <button
        type="button"
        onClick={() => setIsExpanded((prev) => !prev)}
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
          <ThinkingTraceBody content={throttledContent} />
        </div>
      )}
    </div>
  );
});
