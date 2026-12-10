/**
 * @packageDocumentation
 * Thinking-tag parsing and detection utilities used during streaming.
 */

import { DEFAULT_THINKING_CONFIG, GEMMA4_THINKING_CONFIG } from "../shared/thinkingTags";
import type { ThinkingTagConfig } from "../shared/types";

export {
  DEFAULT_THINKING_CONFIG,
  detectThinkingConfig,
  GEMMA4_THINKING_CONFIG,
} from "../shared/thinkingTags";

/**
 * Whether `endIndex` in `raw` is a valid end-of-open-tag boundary.
 * Rejects word continuations such as `<|channel>thoughtful` when the open tag is `<|channel>thought`,
 * while allowing whitespace, EOF, close tags, punctuation (`:`, `.`), digits, or uppercase starts.
 *
 * @param raw - Accumulated assistant text.
 * @param endIndex - Index immediately after a candidate open tag.
 * @param closeTag - Thinking close delimiter.
 * @returns `true` when the match is a real tag rather than a longer token.
 */
function isOpenTagBoundary(raw: string, endIndex: number, closeTag: string): boolean {
  if (endIndex >= raw.length) return true;
  if (closeTag && raw.startsWith(closeTag, endIndex)) return true;
  const lastTagChar = raw[endIndex - 1];
  // Tags that end in punctuation (`<think>`) may be followed by content immediately.
  if (lastTagChar !== undefined && /[^A-Za-z0-9]/.test(lastTagChar)) return true;
  const next = raw[endIndex];
  if (next === undefined) return true;
  // Tags that end in a letter (`<|channel>thought`) must not match word continuations
  // like `thoughtful` or `thought_2`, while whitespace, punctuation (`:`), digits, or
  // an uppercase sentence start (`The...`) immediately after the tag are valid boundaries.
  return !/[a-z_]/.test(next);
}

/**
 * Finds the next open-tag occurrence that is followed by whitespace, EOF, or the close tag.
 *
 * @param raw - Accumulated assistant text.
 * @param openTag - Thinking open delimiter.
 * @param closeTag - Thinking close delimiter.
 * @param fromIndex - Search start index.
 * @returns Index of a bounded open tag, or `-1` when none remain.
 */
function findBoundedOpenTag(
  raw: string,
  openTag: string,
  closeTag: string,
  fromIndex: number,
): number {
  let searchFrom = fromIndex;
  while (searchFrom < raw.length) {
    const openIdx = raw.indexOf(openTag, searchFrom);
    if (openIdx === -1) return -1;
    if (isOpenTagBoundary(raw, openIdx + openTag.length, closeTag)) return openIdx;
    searchFrom = openIdx + 1;
  }
  return -1;
}

/**
 * Options for {@link parseThinkTags}.
 */
export interface ParseThinkTagsOptions {
  /**
   * When true, a trailing prefix of the open or close tag is real text.
   * Streaming parses leave this unset so a partial tag does not flash.
   */
  final?: boolean;
}

/**
 * Robustly parses content into target final text and thinking trace without stateful chunks.
 * Safeguards against partial trailing tags to prevent flashing until the stream is finished.
 *
 * @param raw - Raw assistant output accumulated so far.
 * @param openTag - Opening delimiter for thinking content.
 * @param closeTag - Closing delimiter for thinking content.
 * @param options - Pass `{ final: true }` once no more tokens will arrive.
 * @returns Split content containing visible text, captured thinking text, and the active parsing state.
 */
export function parseThinkTags(
  raw: string,
  openTag: string,
  closeTag: string,
  options?: ParseThinkTagsOptions,
) {
  let content = "";
  let thinking = "";
  let isThinking = false;
  let curr = 0;
  const final = options?.final === true;

  if (!openTag || !closeTag) {
    return { content: raw, thinking: "", isThinking: false };
  }

  while (curr < raw.length) {
    if (!isThinking) {
      const openIdx = findBoundedOpenTag(raw, openTag, closeTag, curr);
      if (openIdx === -1) {
        let matchLen = 0;
        if (!final) {
          for (let i = openTag.length - 1; i >= 1; i--) {
            if (raw.endsWith(openTag.substring(0, i))) {
              matchLen = i;
              break;
            }
          }
        }
        content += raw.substring(curr, Math.max(curr, raw.length - matchLen));
        break;
      } else {
        content += raw.substring(curr, openIdx);
        isThinking = true;
        curr = openIdx + openTag.length;
        while (curr < raw.length && /\s/.test(raw[curr] ?? "")) curr += 1;
      }
    } else {
      const closeIdx = raw.indexOf(closeTag, curr);
      if (closeIdx === -1) {
        let matchLen = 0;
        if (!final) {
          for (let i = closeTag.length - 1; i >= 1; i--) {
            if (raw.endsWith(closeTag.substring(0, i))) {
              matchLen = i;
              break;
            }
          }
        }
        thinking += raw.substring(curr, Math.max(curr, raw.length - matchLen));
        break;
      } else {
        thinking += raw.substring(curr, closeIdx);
        isThinking = false;
        curr = closeIdx + closeTag.length;
      }
    }
  }
  return { content, thinking, isThinking };
}

/**
 * Computes the longest trailing substring of `raw` that is a strict prefix
 * of any candidate open delimiter so streaming never leaks a partial tag.
 *
 * @param raw - Accumulated assistant text.
 * @param candidateTags - Open delimiters to protect against partial emission.
 * @returns Character count to hold back from the end of `raw`.
 */
function longestTrailingTagPrefix(raw: string, candidateTags: readonly string[]): number {
  let longest = 0;
  for (const tag of candidateTags) {
    if (!tag || tag.length <= 1) continue;
    const maxLen = Math.min(tag.length - 1, raw.length);
    for (let i = maxLen; i > longest; i--) {
      if (raw.endsWith(tag.substring(0, i))) {
        longest = i;
        break;
      }
    }
  }
  return longest;
}

/**
 * Parses thinking tags with the configured delimiters, then the other built-in
 * pair if those delimiters miss a trace that is actually present.
 *
 * Architecture detection and load-preset overrides can disagree with the tokens
 * llama-server actually emitted (Gemma channel tags vs `<think>`). A follow-up
 * generation must still extract the trace or the UI looks like thinking died.
 *
 * @param raw - Accumulated assistant text.
 * @param openTag - Preferred thinking open delimiter.
 * @param closeTag - Preferred thinking close delimiter.
 * @param options - Passed through to each delimiter attempt. `{ final: true }` keeps a trailing tag prefix.
 * @returns Split content using the first delimiter pair that captures a trace.
 */
export function parseThinkTagsWithFallback(
  raw: string,
  openTag: string,
  closeTag: string,
  options?: ParseThinkTagsOptions,
) {
  const primary = parseThinkTags(raw, openTag, closeTag, options);
  if (primary.thinking || primary.isThinking) return primary;

  const fallbackConfigs = [GEMMA4_THINKING_CONFIG, DEFAULT_THINKING_CONFIG];
  for (const alt of fallbackConfigs) {
    if (alt.openTag === openTag && alt.closeTag === closeTag) continue;
    if (!raw.includes(alt.openTag)) continue;
    const parsed = parseThinkTags(raw, alt.openTag, alt.closeTag, options);
    if (parsed.thinking || parsed.isThinking) return parsed;
  }

  if (options?.final !== true && openTag && closeTag) {
    const heldBack = longestTrailingTagPrefix(raw, [
      openTag,
      ...fallbackConfigs.map((cfg) => cfg.openTag),
    ]);
    if (heldBack > 0) {
      const heldContent = raw.substring(0, Math.max(0, raw.length - heldBack));
      if (heldContent.length < primary.content.length) {
        return { content: heldContent, thinking: "", isThinking: false };
      }
    }
  }

  return primary;
}

/**
 * Precompiled thinking delimiter pair with pre-sliced strict prefixes and
 * boundary metadata so the hot per-token loop does zero regex or substring allocations.
 */
interface CompiledTagPair {
  openTag: string;
  closeTag: string;
  needsBoundary: boolean;
  /** Strict non-empty prefixes of `openTag`, ordered longest-first. */
  openPrefixes: readonly string[];
  /** Strict non-empty prefixes of `closeTag`, ordered longest-first. */
  closePrefixes: readonly string[];
}

/**
 * Builds strict non-empty prefixes of `tag` ordered from longest (`length - 1`) down to `1`.
 *
 * @param tag - Thinking open or close delimiter.
 * @returns Ordered prefix array for zero-allocation trailing partial-tag checks.
 */
function buildTagPrefixes(tag: string): readonly string[] {
  if (!tag || tag.length <= 1) return [];
  const prefixes: string[] = [];
  for (let i = tag.length - 1; i >= 1; i--) {
    prefixes.push(tag.substring(0, i));
  }
  return prefixes;
}

/**
 * Compiles one thinking delimiter pair for hot-path streaming scans.
 *
 * @param openTag - Opening delimiter.
 * @param closeTag - Closing delimiter.
 * @returns Precompiled {@link CompiledTagPair}.
 */
function compileTagPair(openTag: string, closeTag: string): CompiledTagPair {
  return {
    openTag,
    closeTag,
    needsBoundary: /[A-Za-z0-9]$/.test(openTag),
    openPrefixes: buildTagPrefixes(openTag),
    closePrefixes: buildTagPrefixes(closeTag),
  };
}

const COMPILED_GEMMA4_PAIR = compileTagPair(
  GEMMA4_THINKING_CONFIG.openTag,
  GEMMA4_THINKING_CONFIG.closeTag,
);
const COMPILED_DEFAULT_PAIR = compileTagPair(
  DEFAULT_THINKING_CONFIG.openTag,
  DEFAULT_THINKING_CONFIG.closeTag,
);
const BUILTIN_COMPILED_PAIRS: readonly CompiledTagPair[] = [
  COMPILED_GEMMA4_PAIR,
  COMPILED_DEFAULT_PAIR,
];

/**
 * Finds the longest trailing substring of `raw` matching a precompiled prefix list.
 *
 * @param raw - Pending text buffer.
 * @param prefixes - Strict prefixes ordered longest-first.
 * @returns Matching prefix length, or `0` when none match.
 */
function longestTrailingSinglePrefix(raw: string, prefixes: readonly string[]): number {
  const rawLen = raw.length;
  for (let i = 0; i < prefixes.length; i++) {
    const prefix = prefixes[i];
    if (prefix && prefix.length <= rawLen && raw.endsWith(prefix)) {
      return prefix.length;
    }
  }
  return 0;
}

/**
 * Finds the longest trailing substring of `raw` matching any precompiled prefix list.
 *
 * @param raw - Pending text buffer.
 * @param prefixLists - Ordered candidate prefix lists.
 * @returns Longest matching prefix length, or `0` when none match.
 */
function longestTrailingCompiledPrefix(
  raw: string,
  prefixLists: readonly (readonly string[])[],
): number {
  let longest = 0;
  const rawLen = raw.length;
  for (let p = 0; p < prefixLists.length; p++) {
    const prefixes = prefixLists[p];
    if (!prefixes) continue;
    for (let i = 0; i < prefixes.length; i++) {
      const prefix = prefixes[i];
      if (!prefix) continue;
      if (prefix.length <= longest) break;
      if (prefix.length <= rawLen && raw.endsWith(prefix)) {
        longest = prefix.length;
        break;
      }
    }
  }
  return longest;
}

/**
 * Incremental cursor state used by {@link applyAssistantStreamDelta} and
 * {@link finalizeAssistantStreamState} to parse thinking tags in O(delta) time
 * instead of re-scanning `fullRawContent` from index 0 on every token.
 */
interface IncrementalTagParserState {
  configuredOpenTag: string;
  configuredCloseTag: string;
  candidatePairs: readonly CompiledTagPair[];
  candidateOpenPrefixLists: readonly (readonly string[])[];
  activePair: CompiledTagPair | null;
  activePairList: readonly [CompiledTagPair] | null;
  isThinking: boolean;
  skippingOpenWhitespace: boolean;
  pending: string;
  emittedContent: string;
  emittedThinking: string;
  processedLength: number;
  hasScannedTags: boolean;
}

/**
 * Returns the ordered compiled candidate tag pairs (preferred first, then built-in fallbacks).
 *
 * @param openTag - Preferred open delimiter.
 * @param closeTag - Preferred close delimiter.
 * @returns Deduplicated compiled candidate pairs.
 */
function compileCandidateTagPairs(openTag: string, closeTag: string): readonly CompiledTagPair[] {
  const pairs: CompiledTagPair[] = [];
  if (openTag && closeTag) {
    if (openTag === COMPILED_GEMMA4_PAIR.openTag && closeTag === COMPILED_GEMMA4_PAIR.closeTag) {
      pairs.push(COMPILED_GEMMA4_PAIR);
    } else if (
      openTag === COMPILED_DEFAULT_PAIR.openTag &&
      closeTag === COMPILED_DEFAULT_PAIR.closeTag
    ) {
      pairs.push(COMPILED_DEFAULT_PAIR);
    } else {
      pairs.push(compileTagPair(openTag, closeTag));
    }
  }
  for (const alt of BUILTIN_COMPILED_PAIRS) {
    if (alt.openTag === openTag && alt.closeTag === closeTag) continue;
    pairs.push(alt);
  }
  return pairs;
}

/**
 * Advances an incremental tag parser by one incoming text chunk (or flushes on `final`),
 * returning the newly emitted content and thinking fragments directly to avoid slicing
 * the full accumulated reply string on every token.
 *
 * @param parser - Mutable incremental parser cursor.
 * @param chunk - New raw text fragment appended to `pending`.
 * @param final - When `true`, flushes all held-back partial tag prefixes.
 * @returns Newly emitted visible content and thinking deltas for this step.
 */
function advanceIncrementalTagParser(
  parser: IncrementalTagParserState,
  chunk: string,
  final: boolean,
): { contentDelta: string; thinkingDelta: string } {
  if (chunk) {
    parser.pending += chunk;
    parser.processedLength += chunk.length;
  }

  let contentDelta = "";
  let thinkingDelta = "";
  const holdBackEnabled = Boolean(parser.configuredOpenTag && parser.configuredCloseTag);

  while (parser.pending.length > 0) {
    if (parser.isThinking && parser.activePair) {
      const { closeTag, closePrefixes } = parser.activePair;
      if (parser.skippingOpenWhitespace) {
        let wsEnd = 0;
        while (wsEnd < parser.pending.length && /\s/.test(parser.pending[wsEnd] ?? "")) {
          wsEnd += 1;
        }
        if (wsEnd > 0) {
          parser.pending = parser.pending.slice(wsEnd);
        }
        if (parser.pending.length === 0) break;
        parser.skippingOpenWhitespace = false;
      }

      const closeIdx = parser.pending.indexOf(closeTag);
      if (closeIdx !== -1) {
        if (closeIdx > 0) {
          const piece = parser.pending.slice(0, closeIdx);
          parser.emittedThinking += piece;
          thinkingDelta += piece;
        }
        parser.pending = parser.pending.slice(closeIdx + closeTag.length);
        parser.isThinking = false;
        continue;
      }

      if (final) {
        const piece = parser.pending;
        parser.emittedThinking += piece;
        thinkingDelta += piece;
        parser.pending = "";
        break;
      }

      const hold = longestTrailingSinglePrefix(parser.pending, closePrefixes);
      const emitEnd = parser.pending.length - hold;
      if (emitEnd > 0) {
        const piece =
          emitEnd === parser.pending.length ? parser.pending : parser.pending.slice(0, emitEnd);
        parser.emittedThinking += piece;
        thinkingDelta += piece;
        parser.pending = emitEnd === parser.pending.length ? "" : parser.pending.slice(emitEnd);
      }
      break;
    }

    const pairs = parser.activePairList ?? parser.candidatePairs;

    let bestDefiniteIdx = -1;
    let bestDefinitePair: CompiledTagPair | null = null;
    let bestAmbiguousIdx = -1;

    for (let p = 0; p < pairs.length; p++) {
      const pair = pairs[p];
      if (!pair) continue;
      let searchFrom = 0;
      while (searchFrom < parser.pending.length) {
        const idx = parser.pending.indexOf(pair.openTag, searchFrom);
        if (idx === -1) break;
        if (bestDefiniteIdx !== -1 && idx >= bestDefiniteIdx) break;

        if (!pair.needsBoundary) {
          bestDefiniteIdx = idx;
          bestDefinitePair = pair;
          break;
        }

        const endIdx = idx + pair.openTag.length;
        if (endIdx >= parser.pending.length) {
          if (final) {
            bestDefiniteIdx = idx;
            bestDefinitePair = pair;
          } else if (bestAmbiguousIdx === -1 || idx < bestAmbiguousIdx) {
            bestAmbiguousIdx = idx;
          }
          break;
        }

        if (isOpenTagBoundary(parser.pending, endIdx, pair.closeTag)) {
          bestDefiniteIdx = idx;
          bestDefinitePair = pair;
          break;
        }
        if (!final && pair.closeTag && pair.closeTag.startsWith(parser.pending.slice(endIdx))) {
          if (bestAmbiguousIdx === -1 || idx < bestAmbiguousIdx) {
            bestAmbiguousIdx = idx;
          }
          break;
        }
        searchFrom = idx + 1;
      }
    }

    if (
      bestDefinitePair !== null &&
      (bestAmbiguousIdx === -1 || bestDefiniteIdx <= bestAmbiguousIdx)
    ) {
      if (bestDefiniteIdx > 0) {
        const piece = parser.pending.slice(0, bestDefiniteIdx);
        parser.emittedContent += piece;
        contentDelta += piece;
      }
      if (parser.activePair !== bestDefinitePair) {
        parser.activePair = bestDefinitePair;
        parser.activePairList = [bestDefinitePair];
      }
      parser.isThinking = true;
      parser.skippingOpenWhitespace = true;
      parser.pending = parser.pending.slice(bestDefiniteIdx + bestDefinitePair.openTag.length);
      continue;
    }

    if (bestAmbiguousIdx !== -1) {
      if (bestAmbiguousIdx > 0) {
        const piece = parser.pending.slice(0, bestAmbiguousIdx);
        parser.emittedContent += piece;
        contentDelta += piece;
        parser.pending = parser.pending.slice(bestAmbiguousIdx);
      }
      break;
    }

    if (final || !holdBackEnabled) {
      const piece = parser.pending;
      parser.emittedContent += piece;
      contentDelta += piece;
      parser.pending = "";
      break;
    }

    const hold = parser.activePair
      ? longestTrailingSinglePrefix(parser.pending, parser.activePair.openPrefixes)
      : longestTrailingCompiledPrefix(parser.pending, parser.candidateOpenPrefixLists);
    const emitEnd = parser.pending.length - hold;
    if (emitEnd > 0) {
      const piece =
        emitEnd === parser.pending.length ? parser.pending : parser.pending.slice(0, emitEnd);
      parser.emittedContent += piece;
      contentDelta += piece;
      parser.pending = emitEnd === parser.pending.length ? "" : parser.pending.slice(emitEnd);
    }
    break;
  }

  return { contentDelta, thinkingDelta };
}

/**
 * Creates or returns an up-to-date incremental tag parser bound to `state`.
 *
 * When `state.fullRawContent` was pre-populated before streaming began (e.g.,
 * when continuing an existing assistant message), the pre-existing prefix is
 * ingested once and all subsequent token chunks advance in O(delta) time.
 *
 * @param state - Mutable assistant stream state.
 * @param openTag - Preferred thinking open delimiter.
 * @param closeTag - Preferred thinking close delimiter.
 * @returns Synchronized incremental parser cursor.
 */
function ensureIncrementalTagParser(
  state: AssistantStreamState,
  openTag: string,
  closeTag: string,
): IncrementalTagParserState {
  const existing = state._tagParser;
  if (
    existing &&
    existing.configuredOpenTag === openTag &&
    existing.configuredCloseTag === closeTag &&
    existing.processedLength <= state.fullRawContent.length
  ) {
    if (existing.processedLength < state.fullRawContent.length) {
      advanceIncrementalTagParser(
        existing,
        state.fullRawContent.slice(existing.processedLength),
        false,
      );
    }
    return existing;
  }

  const candidatePairs = compileCandidateTagPairs(openTag, closeTag);
  const parser: IncrementalTagParserState = {
    configuredOpenTag: openTag,
    configuredCloseTag: closeTag,
    candidatePairs,
    candidateOpenPrefixLists: candidatePairs.map((pair) => pair.openPrefixes),
    activePair: null,
    activePairList: null,
    isThinking: false,
    skippingOpenWhitespace: false,
    pending: "",
    emittedContent: "",
    emittedThinking: "",
    processedLength: 0,
    hasScannedTags: false,
  };
  if (state.fullRawContent.length > 0) {
    advanceIncrementalTagParser(parser, state.fullRawContent, false);
  }
  state._tagParser = parser;
  return parser;
}

/**
 * Accumulated assistant text while a chat-completion SSE stream is in flight.
 */
export type AssistantStreamState = {
  /** Concatenated `delta.content` pieces received so far. */
  fullRawContent: string;
  /** Visible assistant text after thinking extraction. */
  prevContent: string;
  /** Thinking trace extracted so far. */
  prevThinking: string;
  /**
   * Once llama-server emits `reasoning_content`, later `content` pieces are the
   * visible answer and must not be tag-scanned (the server already split them).
   */
  usedNativeReasoning: boolean;
  /** Internal incremental tag-parser cursor maintained by {@link applyAssistantStreamDelta}. */
  _tagParser?: IncrementalTagParserState | undefined;
};

/**
 * Folds one SSE token delta into assistant stream state in O(delta) time.
 *
 * llama-server `reasoning_content` (when present before tag scanning begins) is
 * treated as the native thinking trace. Otherwise an incremental tag parser
 * splits in-content delimiters so the visible answer streams as soon as the
 * close tag arrives. Once tag scanning has begun on a stream, `usedNativeReasoning`
 * is locked to `false` so a stray late `reasoning_content` piece cannot flip
 * modes mid-stream and leak literal close tags into visible content.
 *
 * @param state - Mutable accumulation for the current assistant message.
 * @param contentPiece - `choices[0].delta.content`, or an empty string.
 * @param reasoningPiece - `choices[0].delta.reasoning_content`, or an empty string.
 * @param openTag - Thinking open delimiter (model default or user override).
 * @param closeTag - Thinking close delimiter (model default or user override).
 * @returns Incremental visible/thinking text and whether a think block is still open.
 */
export function applyAssistantStreamDelta(
  state: AssistantStreamState,
  contentPiece: string,
  reasoningPiece: string,
  openTag: string,
  closeTag: string,
): { contentDelta: string; thinkingDelta: string; isThinking: boolean } {
  const contentBeforeLen = state.prevContent.length;
  const thinkingBeforeLen = state.prevThinking.length;
  const tagModeLocked =
    !state.usedNativeReasoning &&
    (Boolean(state._tagParser?.hasScannedTags) || state.fullRawContent.length > 0);
  let isThinking = state._tagParser?.isThinking ?? false;
  let contentDelta = "";
  let thinkingDelta = "";

  if (reasoningPiece) {
    if (!tagModeLocked) {
      state.usedNativeReasoning = true;
      state.prevThinking += reasoningPiece;
      thinkingDelta = reasoningPiece;
      isThinking = true;
    }
  }

  if (contentPiece) {
    if (state.usedNativeReasoning) {
      state.fullRawContent += contentPiece;
      state.prevContent += contentPiece;
      contentDelta = contentPiece;
      isThinking = false;
    } else {
      const parser = ensureIncrementalTagParser(state, openTag, closeTag);
      parser.hasScannedTags = true;
      const emittedContentBeforeLen = parser.emittedContent.length;
      const emittedThinkingBeforeLen = parser.emittedThinking.length;
      state.fullRawContent += contentPiece;
      const stepDelta = advanceIncrementalTagParser(parser, contentPiece, false);
      state.prevContent = parser.emittedContent;
      state.prevThinking = parser.emittedThinking;
      isThinking = parser.isThinking;
      contentDelta =
        emittedContentBeforeLen === contentBeforeLen
          ? stepDelta.contentDelta
          : state.prevContent.substring(contentBeforeLen);
      thinkingDelta =
        emittedThinkingBeforeLen === thinkingBeforeLen
          ? stepDelta.thinkingDelta
          : state.prevThinking.substring(thinkingBeforeLen);
    }
  }

  return {
    contentDelta,
    thinkingDelta,
    isThinking,
  };
}

/**
 * Flushes a held-back tag suffix once the assistant stream has ended.
 *
 * Streaming parses hide a trailing prefix of the open or close tag so it does not
 * flash before the rest of the tag arrives. A finished reply has no further tokens,
 * so that suffix is visible text, or thinking text when a think block is still open.
 * Native `reasoning_content` streams are already split and are left unchanged.
 *
 * @param state - Mutable accumulation for the assistant message.
 * @param openTag - Thinking open delimiter.
 * @param closeTag - Thinking close delimiter.
 * @returns No return value. Updates `prevContent` and `prevThinking` when tags were scanned.
 */
export function finalizeAssistantStreamState(
  state: AssistantStreamState,
  openTag: string,
  closeTag: string,
): void {
  if (state.usedNativeReasoning) return;
  const parser = state._tagParser;
  if (
    parser &&
    parser.configuredOpenTag === openTag &&
    parser.configuredCloseTag === closeTag &&
    parser.processedLength === state.fullRawContent.length
  ) {
    advanceIncrementalTagParser(parser, "", true);
    state.prevContent = parser.emittedContent;
    state.prevThinking = parser.emittedThinking;
    return;
  }
  const parsed = parseThinkTagsWithFallback(state.fullRawContent, openTag, closeTag, {
    final: true,
  });
  state.prevContent = parsed.content;
  state.prevThinking = parsed.thinking;
}

/**
 * Decides whether a continued assistant row should keep using llama-server's
 * native `reasoning_content` split instead of scanning `rawContent` for tags.
 *
 * Persisted `thinkingSource` wins. Otherwise a saved thinking trace whose raw
 * text does not actually contain a thinking block is treated as native, so an
 * incidental open-tag string in the visible answer cannot wipe the trace.
 *
 * @param thinkingContent - Previously saved thinking trace, if any.
 * @param rawContent - Previously saved raw assistant text.
 * @param openTag - Thinking open delimiter (model default or user override).
 * @param closeTag - Thinking close delimiter (model default or user override).
 * @param storedSource - Persisted extraction source from the last generation.
 * @returns `true` when continue should treat later `content` as already split.
 */
export function inferNativeReasoningReuse(
  thinkingContent: string | undefined,
  rawContent: string,
  openTag: string,
  closeTag: string,
  storedSource?: "native" | "tags",
): boolean {
  if (storedSource === "native") return true;
  if (storedSource === "tags") return false;
  if (!thinkingContent) return false;
  return (
    parseThinkTagsWithFallback(rawContent, openTag, closeTag, { final: true }).thinking.length === 0
  );
}

/**
 * Whether an assistant turn should carry OpenAI `reasoning_content` on the
 * llama-server request.
 *
 * llama.cpp treats that field as native reasoning already present on the slot.
 * Ordinary historical traces (before the last user) therefore must not use it:
 * sending them with `preserve_thinking` made Gemma skip follow-up thinking and
 * left Qwen stuck in a think-only parse with no visible answer. Continue
 * (assistant after the last user) still needs the field for prefill. Gemma 4
 * Jinja also replays traces on tool-call assistants when preserve is on.
 *
 * @param options.messageIndex - Index of this message in the outbound history.
 * @param options.lastUserIndex - Index of the last user message, or `-1`.
 * @param options.preserveThinking - Load-preset `preserve_thinking` kwarg.
 * @param options.hasToolCalls - Whether this assistant row has tool calls.
 * @returns `true` when `reasoning_content` should be attached.
 */
export function shouldSendAssistantReasoningContent(options: {
  messageIndex: number;
  lastUserIndex: number;
  preserveThinking: boolean;
  hasToolCalls: boolean;
}): boolean {
  if (options.messageIndex > options.lastUserIndex) return true;
  return options.preserveThinking && options.hasToolCalls;
}

/**
 * Whether historical thinking should be inlined as tagged `content`.
 *
 * Qwen-style templates split `<think>` out of `content` when preserve is on.
 * Gemma 4 always runs `strip_thinking` on historical model text and only
 * replays `reasoning_content` for continue/tool-calls, so channel tags in
 * `content` are stripped (or pollute the prompt if the wrong tags are used).
 *
 * @param options.preserveThinking - Load-preset `preserve_thinking` kwarg.
 * @param options.sendReasoningContent - Whether this row already uses `reasoning_content`.
 * @param options.openTag - Thinking open delimiter for the loaded model.
 * @returns `true` when tagged `content` should carry the trace.
 */
export function shouldReconstructPreservedAssistantContent(options: {
  preserveThinking: boolean;
  sendReasoningContent: boolean;
  openTag: string;
}): boolean {
  if (!options.preserveThinking || options.sendReasoningContent) return false;
  const trimmed = options.openTag.trim();
  if (!trimmed) return false;
  return !trimmed.startsWith("<|channel>");
}

/**
 * Rebuilds tagged assistant text so templates that extract thinking from
 * `content` (Qwen / froggeric / custom tags) can replay traces when `preserve_thinking`
 * is on, without setting `reasoning_content` on historical turns.
 *
 * Prefers persisted `rawContent` only when thinking was extracted from tags and
 * `rawContent` actually parses a non-empty thinking block; native traces whose
 * prose incidentally mentions the open tag are always wrapped so reasoning is
 * never lost.
 *
 * @param message - Persisted assistant fields used to rebuild the body.
 * @param thinkingConfig - Open/close tags for the loaded model.
 * @returns Tagged assistant text for the `content` field.
 */
export function reconstructPreservedAssistantContent(
  message: {
    content: string;
    rawContent: string;
    thinkingContent?: string | undefined;
    thinkingSource?: "native" | "tags" | undefined;
  },
  thinkingConfig: Pick<ThinkingTagConfig, "openTag" | "closeTag">,
): string {
  const { openTag, closeTag } = thinkingConfig;
  if (
    message.thinkingSource !== "native" &&
    openTag &&
    closeTag &&
    parseThinkTags(message.rawContent, openTag, closeTag, { final: true }).thinking.length > 0
  ) {
    return message.rawContent;
  }
  if (message.thinkingContent && openTag && closeTag) {
    return `${openTag}\n${message.thinkingContent}\n${closeTag}\n${message.content}`;
  }
  return message.rawContent || message.content;
}
