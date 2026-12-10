/**
 * @packageDocumentation
 * Shared Markdown rendering primitives with singleton plugin instances,
 * conditional plugin selection, fence-aware block splitting for O(L) streaming,
 * and a single-timer throttling hook.
 */

import React, { useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import rehypeHighlight from "rehype-highlight";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";

/**
 * Custom Markdown element renderers that harden links and prevent offline
 * exfiltration via automatic external image fetches inside LLM output.
 */
export const SAFE_MARKDOWN_COMPONENTS: Components = {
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

let cachedHighlightTransformer: ReturnType<typeof rehypeHighlight> | null = null;
let cachedKatexTransformer: ReturnType<typeof rehypeKatex> | null = null;

/**
 * Rehype plugin wrapper that initializes `rehype-highlight` (and its underlying
 * `lowlight` / `highlight.js` common grammar registry) at most once per page load
 * instead of re-registering all 37 grammars on every Markdown render.
 *
 * @returns Shared stateless HAST syntax-highlighting transformer.
 */
function rehypeHighlightSingleton(): ReturnType<typeof rehypeHighlight> {
  if (!cachedHighlightTransformer) {
    cachedHighlightTransformer = rehypeHighlight();
  }
  return cachedHighlightTransformer;
}

/**
 * Rehype plugin wrapper that reuses a single `rehype-katex` transformer across
 * Markdown renders.
 *
 * @returns Shared stateless HAST KaTeX transformer.
 */
function rehypeKatexSingleton(): ReturnType<typeof rehypeKatex> {
  if (!cachedKatexTransformer) {
    cachedKatexTransformer = rehypeKatex();
  }
  return cachedKatexTransformer;
}

const REMARK_PLUGINS_BASE = [remarkGfm];
const REMARK_PLUGINS_MATH = [remarkGfm, remarkMath];

const REHYPE_PLUGINS_NONE: NonNullable<
  React.ComponentProps<typeof ReactMarkdown>["rehypePlugins"]
> = [];
const REHYPE_PLUGINS_KATEX: NonNullable<
  React.ComponentProps<typeof ReactMarkdown>["rehypePlugins"]
> = [rehypeKatexSingleton];
const REHYPE_PLUGINS_HIGHLIGHT: NonNullable<
  React.ComponentProps<typeof ReactMarkdown>["rehypePlugins"]
> = [rehypeHighlightSingleton];
const REHYPE_PLUGINS_HIGHLIGHT_KATEX: NonNullable<
  React.ComponentProps<typeof ReactMarkdown>["rehypePlugins"]
> = [rehypeHighlightSingleton, rehypeKatexSingleton];

/**
 * Selects stable remark and rehype plugin arrays for a Markdown string,
 * omitting math and syntax-highlighting passes when the text contains no
 * corresponding syntax.
 *
 * @param content - Markdown source text to inspect.
 * @param highlight - Whether syntax highlighting is enabled for fenced code blocks.
 * @returns Stable `remarkPlugins` and `rehypePlugins` arrays.
 */
export function selectMarkdownPlugins(content: string, highlight: boolean) {
  const hasMath = content.includes("$") || content.includes("math") || content.includes("MATH");
  const hasCodeFence = highlight && (content.includes("```") || content.includes("~~~"));

  const remarkPlugins = hasMath ? REMARK_PLUGINS_MATH : REMARK_PLUGINS_BASE;
  const rehypePlugins = hasCodeFence
    ? hasMath
      ? REHYPE_PLUGINS_HIGHLIGHT_KATEX
      : REHYPE_PLUGINS_HIGHLIGHT
    : hasMath
      ? REHYPE_PLUGINS_KATEX
      : REHYPE_PLUGINS_NONE;

  return { remarkPlugins, rehypePlugins };
}

/** Matches an opening or closing CommonMark fenced code block line (up to 3 leading spaces). */
const FENCE_LINE_RE = /^ {0,3}(`{3,}|~{3,})(.*)$/;
/** Matches a display-math fence line (`$$`). */
const MATH_FENCE_LINE_RE = /^ {0,3}\$\$/;
/** Matches a Markdown reference link or footnote definition (`[id]: url` / `[^id]: note`). */
const REFERENCE_DEF_LINE_RE = /^ {0,3}\[[^\]]+\]:/;
/** Matches a list item, blockquote, or indented continuation that may belong to the previous block. */
const CONTINUATION_BLOCK_RE = /^(?: {0,3}(?:[-*+]\s|\d{1,9}[.)]\s|>)|(?: {4}|\t))/;

/**
 * Splits a streaming Markdown document into stable top-level blocks separated by
 * blank lines so earlier blocks stay memoized while tokens stream into the final
 * block.
 *
 * Preserves multi-line fenced code blocks (`` ``` `` / `~~~`), display math blocks
 * (`$$`), loose lists/blockquotes, and documents containing reference link or
 * footnote definitions without breaking CommonMark/GFM semantics.
 *
 * @param markdown - Raw Markdown text.
 * @returns Ordered list of Markdown block strings (empty array for empty input).
 */
export function splitMarkdownBlocks(markdown: string): string[] {
  if (!markdown) return [];

  // Reference link definitions (`[id]: url`) and footnotes (`[^id]: ...`) can be
  // referenced across blocks, so keep documents that declare them intact.
  if (markdown.includes("]:") && REFERENCE_DEF_LINE_RE.test(markdown.replace(/\r\n/g, "\n"))) {
    return [markdown];
  }
  const normalized = markdown.includes("\r") ? markdown.replace(/\r\n/g, "\n") : markdown;
  if (!normalized.includes("\n\n")) {
    return [normalized];
  }

  const lines = normalized.split("\n");
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (line !== undefined && REFERENCE_DEF_LINE_RE.test(line)) {
      return [normalized];
    }
  }

  const blocks: string[] = [];
  let currentLines: string[] = [];
  let fenceChar: "`" | "~" | null = null;
  let fenceLength = 0;
  let inMathBlock = false;
  let pendingBlankLines: string[] = [];

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i] ?? "";
    const isBlank = line.trim().length === 0;

    if (fenceChar !== null) {
      currentLines.push(line);
      const match = FENCE_LINE_RE.exec(line);
      if (
        match?.[1] &&
        match[1][0] === fenceChar &&
        match[1].length >= fenceLength &&
        (match[2]?.trim().length ?? 0) === 0
      ) {
        fenceChar = null;
        fenceLength = 0;
      }
      continue;
    }

    if (inMathBlock) {
      currentLines.push(line);
      if (MATH_FENCE_LINE_RE.test(line)) {
        inMathBlock = false;
      }
      continue;
    }

    if (isBlank) {
      if (currentLines.length > 0) {
        pendingBlankLines.push(line);
      }
      continue;
    }

    if (pendingBlankLines.length > 0) {
      // Keep loose lists, multi-paragraph blockquotes, and indented continuations
      // attached to the preceding block so numbering and nesting stay intact.
      if (CONTINUATION_BLOCK_RE.test(line)) {
        for (const blank of pendingBlankLines) {
          currentLines.push(blank);
        }
        pendingBlankLines = [];
      } else {
        blocks.push(currentLines.join("\n"));
        currentLines = [];
        pendingBlankLines = [];
      }
    }

    // Check for opening code or display-math fences on non-blank lines.
    const fenceMatch = FENCE_LINE_RE.exec(line);
    if (fenceMatch?.[1]) {
      const marker = fenceMatch[1];
      const info = fenceMatch[2] ?? "";
      // Backtick fences cannot contain backticks in the info string per CommonMark.
      if (marker[0] === "~" || !info.includes("`")) {
        fenceChar = marker[0] as "`" | "~";
        fenceLength = marker.length;
      }
    } else if (MATH_FENCE_LINE_RE.test(line)) {
      const trimmed = line.trim();
      // A single-line `$$expr$$` closes on the same line; a lone `$$` opens a multi-line block.
      if (!(trimmed.length > 2 && trimmed.endsWith("$$"))) {
        inMathBlock = true;
      }
    }

    currentLines.push(line);
  }

  if (currentLines.length > 0) {
    blocks.push(currentLines.join("\n"));
  }

  return blocks.length > 0 ? blocks : [normalized];
}

/**
 * Renders a single memoized Markdown block using the shared singleton plugin pipeline.
 *
 * @param props - Block text and whether syntax highlighting should run.
 * @returns Rendered Markdown React element.
 */
const MarkdownBlock = React.memo(function MarkdownBlock({
  content,
  highlight,
}: {
  content: string;
  highlight: boolean;
}) {
  const { remarkPlugins, rehypePlugins } = selectMarkdownPlugins(content, highlight);
  return (
    <ReactMarkdown
      remarkPlugins={remarkPlugins}
      rehypePlugins={rehypePlugins}
      components={SAFE_MARKDOWN_COMPONENTS}>
      {content}
    </ReactMarkdown>
  );
});

/**
 * Renders Markdown using the shared singleton plugin pipeline.
 *
 * While `isStreaming` is `true`, the document is split into top-level blocks so
 * previously completed paragraphs and code blocks stay memoized and only the
 * active trailing block re-parses on each flush (`O(L)` total work instead of `O(L²)`).
 * Once finalized (`isStreaming === false`), renders as a single unified pass with
 * syntax highlighting enabled when requested.
 *
 * @param props - Markdown content, streaming state, and optional syntax highlighting toggle.
 * @returns Rendered Markdown elements.
 */
export const StreamingMarkdown = React.memo(function StreamingMarkdown({
  content,
  isStreaming,
  highlight = true,
}: {
  content: string;
  isStreaming: boolean;
  highlight?: boolean;
}) {
  const blocks = useMemo(
    () => (isStreaming ? splitMarkdownBlocks(content) : null),
    [content, isStreaming],
  );

  if (!content) return null;

  if (blocks && blocks.length > 1) {
    return (
      <>
        {blocks.map((block, index) => (
          <MarkdownBlock key={index} content={block} highlight={false} />
        ))}
      </>
    );
  }

  return <MarkdownBlock content={content} highlight={!isStreaming && highlight} />;
});

/**
 * Publishes `value` immediately, then at most once per `intervalMs` while `enabled`
 * is `true`, using a single pending trailing timer instead of cancelling and
 * rescheduling on every incoming token.
 *
 * Disabling the throttle immediately cancels any pending timer and returns the
 * latest `value` without delay.
 *
 * @param value - Latest source value.
 * @param intervalMs - Minimum milliseconds between published updates while enabled.
 * @param enabled - When `false`, `value` is returned directly without throttling.
 * @returns The throttled (or live, when disabled) value to render.
 */
export function useThrottledValue<T>(value: T, intervalMs: number, enabled: boolean): T {
  const [shown, setShown] = useState(value);
  const latestRef = useRef(value);
  const lastFlushRef = useRef(0);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  latestRef.current = value;

  useEffect(() => {
    if (!enabled) {
      if (timerRef.current !== null) {
        clearTimeout(timerRef.current);
        timerRef.current = null;
      }
      lastFlushRef.current = 0;
      setShown(value);
      return;
    }

    const now = Date.now();
    const elapsed = now - lastFlushRef.current;
    if (lastFlushRef.current === 0 || elapsed >= intervalMs) {
      if (timerRef.current !== null) {
        clearTimeout(timerRef.current);
        timerRef.current = null;
      }
      lastFlushRef.current = now;
      setShown(value);
      return;
    }

    if (timerRef.current !== null) {
      return;
    }

    timerRef.current = setTimeout(() => {
      timerRef.current = null;
      lastFlushRef.current = Date.now();
      setShown(latestRef.current);
    }, intervalMs - elapsed);
  }, [value, intervalMs, enabled]);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        clearTimeout(timerRef.current);
        timerRef.current = null;
      }
    };
  }, []);

  return enabled ? shown : value;
}
