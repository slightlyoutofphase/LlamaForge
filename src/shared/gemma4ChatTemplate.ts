/**
 * @packageDocumentation
 * Surgical Gemma 4 Jinja template adjustments for thinking mode reliability.
 *
 * 1. **Follow-up thought open:** Canonical Gemma 4 templates inject `<|think|>`
 *    once on the first system turn, then start later model turns with only
 *    `<|turn>model`. Historical thoughts are stripped from `content`, and
 *    `reasoning_content` is not replayed for ordinary chat. The model therefore
 *    sees a thoughtless previous reply and often skips CoT after turn 1.
 *    Opening `<|channel>thought\n` when `enable_thinking` is set keeps CoT
 *    active on follow-up turns without rewriting tool-calling or `strip_thinking`.
 * 2. **Edge-model empty-thought guard:** Google's 12B/26B/31B templates prefill
 *    an empty `<|channel>thought\n<channel|>` when `enable_thinking` is false,
 *    matching how those larger checkpoints were post-trained. Gemma 4 E2B/E4B
 *    edge checkpoints (identifiable by positive `embedding_length_per_layer_input`
 *    or `attention.shared_kv_layers`) were trained *without* that empty channel
 *    prefix; prefilling it triggers chain-of-thought immediately after
 *    `<channel|>`, leaking reasoning into visible `content`. Stripping that
 *    non-thinking prefill for edge checkpoints prevents accidental leakage when
 *    a 12B/26B/31B template is pasted onto an E2B/E4B load preset.
 */

import { isGemma4Architecture } from "./thinkingTags";
import type { GgufDisplayMetadata } from "./types";

/** Marker inserted so the generation-prompt patch is idempotent. */
export const GEMMA4_FOLLOWUP_THOUGHT_MARKER = "{#- llamaforge-gemma4-followup-thought -#}";

/**
 * Options controlling {@link ensureGemma4GenerationOpensThought}.
 */
export interface Gemma4TemplatePatchOptions {
  /**
   * When `true`, removes non-thinking `<|channel>thought\n<channel|>` prefills
   * from the `add_generation_prompt` block. Enable for Gemma 4 E2B/E4B edge
   * checkpoints so a pasted 12B/26B/31B template cannot trigger leaked CoT
   * when `enable_thinking` is `false`.
   */
  stripEmptyThoughtPrefill?: boolean | undefined;
}

/**
 * Jinja inserted immediately after the generation-prompt `<|turn>model` emit.
 * The thought channel is left open so the model continues inside reasoning.
 */
const OPEN_THOUGHT_WHEN_ENABLED = [
  GEMMA4_FOLLOWUP_THOUGHT_MARKER,
  "{%- if enable_thinking -%}",
  "{{- '<|channel>thought\\n' -}}",
  "{%- endif -%}",
].join("\n");

const TURN_MODEL_EMIT = /\{\{-?\s*(['"])<\|turn>model\\n\1\s*-?\}\}/;
const EMPTY_THOUGHT_RE = /^<\|channel>thought\s*<channel\|>\s*$/;
const JINJA_STRING_LITERAL_RE = /(['"])((?:\\.|(?!\1)[^\\])*)\1/g;

/**
 * Detects whether GGUF metadata belongs to a Gemma 4 E-series edge checkpoint
 * (E2B/E4B and finetunes derived from them).
 *
 * Unlike 12B/26B-A4B/31B, Gemma 4 E2B and E4B use Per-Layer Embeddings
 * (`gemma4.embedding_length_per_layer_input > 0`) and KV-shared layers
 * (`gemma4.attention.shared_kv_layers > 0`), and their post-training format
 * omits `<|channel>thought\n<channel|>` on non-thinking turns.
 *
 * @param metadata - Parsed GGUF architecture and layer metadata.
 * @returns `true` when the checkpoint is a Gemma 4 E2B/E4B edge model.
 */
export function isGemma4EdgeModel(
  metadata:
    | Pick<GgufDisplayMetadata, "architecture" | "perLayerInputEmbeddingLength" | "sharedKvLayers">
    | null
    | undefined,
): boolean {
  if (!metadata || !isGemma4Architecture(metadata.architecture)) return false;
  const ple = metadata.perLayerInputEmbeddingLength ?? 0;
  const sharedKv = metadata.sharedKvLayers ?? 0;
  return (Number.isFinite(ple) && ple > 0) || (Number.isFinite(sharedKv) && sharedKv > 0);
}

/**
 * Unescapes common escape sequences inside a Jinja string literal.
 *
 * @param raw - Raw characters between quotes in a Jinja string literal.
 * @returns Interpreted string value.
 */
function unescapeJinjaString(raw: string): string {
  return raw.replace(/\\(.)/g, (_match, ch: string) => {
    switch (ch) {
      case "n":
        return "\n";
      case "r":
        return "\r";
      case "t":
        return "\t";
      default:
        return ch;
    }
  });
}

/**
 * Locates the start of the last active `add_generation_prompt` conditional tag,
 * ignoring Jinja comments.
 *
 * @param template - Full Jinja template source.
 * @returns Character index in `template`, or `-1` when no generation prompt exists.
 */
function findGenerationPromptStart(template: string): number {
  const tagOrComment = /\{#[\s\S]*?#\}|\{%-?\s*(?:if|elif)\b([\s\S]*?)-?%\}/g;
  let lastIdx = -1;
  for (const match of template.matchAll(tagOrComment)) {
    if (match[0].startsWith("{#")) continue;
    if (/\badd_generation_prompt\b/.test(match[1] ?? "")) {
      lastIdx = match.index ?? -1;
    }
  }
  if (lastIdx !== -1) return lastIdx;
  return template.lastIndexOf("add_generation_prompt");
}

/**
 * Checks whether a Jinja branch body emits exclusively an empty Gemma 4
 * thought channel (`<|channel>thought\n<channel|>`), with no control flow or
 * dynamic expressions.
 *
 * @param body - Raw Jinja slice inside a conditional branch.
 * @returns `true` when the branch evaluates solely to an empty closed thought channel.
 */
function isEmptyThoughtOnlyBody(body: string): boolean {
  const withoutComments = body.replace(/\{#[\s\S]*?#\}/g, "").trim();
  if (!withoutComments) return false;
  if (withoutComments.includes("{%") || withoutComments.includes("%}")) return false;

  const exprToken = /\{\{-?\s*(['"])((?:\\.|(?!\1)[^\\])*)\1\s*-?\}\}/g;
  let emitted = "";
  let cursor = 0;
  for (const match of withoutComments.matchAll(exprToken)) {
    const start = match.index ?? 0;
    const rawBetween = withoutComments.slice(cursor, start);
    if (rawBetween.includes("{{") || rawBetween.includes("}}")) return false;
    emitted += rawBetween;
    emitted += unescapeJinjaString(match[2] ?? "");
    cursor = start + match[0].length;
  }
  const trailing = withoutComments.slice(cursor);
  if (trailing.includes("{{") || trailing.includes("}}")) return false;
  emitted += trailing;

  return EMPTY_THOUGHT_RE.test(emitted.trim());
}

/**
 * Extracts the Jinja slice belonging to the same conditional branch immediately
 * following the `<|turn>model\n` emit (stopping at a sibling `elif`/`else` or
 * the closing `endif` of that enclosing block).
 *
 * @param afterTurnModel - Template text immediately following `<|turn>model\n`.
 * @returns Slice of the same branch before any sibling or closing control tag.
 */
function sliceTurnModelBranch(afterTurnModel: string): string {
  const controlTag = /\{%-?\s*(if\b|elif\b|else\b|endif\b)[\s\S]*?-?%\}/g;
  let depth = 0;
  for (const match of afterTurnModel.matchAll(controlTag)) {
    const keyword = match[1];
    if (keyword === "if") {
      depth += 1;
    } else if (depth === 0) {
      return afterTurnModel.slice(0, match.index);
    } else if (keyword === "endif") {
      depth -= 1;
    }
  }
  return afterTurnModel;
}

/**
 * Checks whether a generation-prompt branch already emits an unclosed
 * `<|channel>thought` open sequence (distinct from `<|channel>thought\n<channel|>`
 * which opens and immediately closes an empty thought when thinking is disabled).
 *
 * @param branchBody - Jinja source inside the `<|turn>model\n` branch.
 * @returns `true` if the branch already opens a thought channel.
 */
function branchAlreadyOpensThought(branchBody: string): boolean {
  const withoutComments = branchBody.replace(/\{#[\s\S]*?#\}/g, "");
  const thoughtEmit = /<\|channel>thought/g;
  for (const match of withoutComments.matchAll(thoughtEmit)) {
    const start = match.index ?? 0;
    const afterThought = withoutComments.slice(start + match[0].length);
    const nextControlIdx = afterThought.search(/\{%-?/);
    const sameSegment =
      nextControlIdx === -1 ? afterThought : afterThought.slice(0, nextControlIdx);
    if (!sameSegment.includes("<channel|>")) {
      return true;
    }
  }
  return false;
}

/**
 * Expands a deleted span backward over same-line indentation and one preceding
 * newline when the removed block sat on its own line(s).
 *
 * @param text - Surrounding template slice.
 * @param start - Start offset of the deleted Jinja tag.
 * @param end - End offset of the deleted Jinja tag.
 * @returns Adjusted start offset preserving clean indentation.
 */
function expandLineRemovalStart(text: string, start: number, end: number): number {
  let cursor = start;
  while (cursor > 0 && (text[cursor - 1] === " " || text[cursor - 1] === "\t")) {
    cursor -= 1;
  }
  const atLineStart = cursor === 0 || text[cursor - 1] === "\n";
  const nextChar = text[end];
  const atLineEnd = nextChar === undefined || nextChar === "\n" || nextChar === "\r";
  if (atLineStart && atLineEnd && cursor > 0 && text[cursor - 1] === "\n") {
    cursor -= 1;
    if (cursor > 0 && text[cursor - 1] === "\r") {
      cursor -= 1;
    }
  }
  return cursor;
}

/**
 * Replaces empty-thought string literals inside inline `enable_thinking` Jinja
 * ternary expressions (for example `{{ '<|channel>thought\n' if enable_thinking else '<|channel>thought\n<channel|>' }}`)
 * with an empty string literal.
 *
 * @param tail - `add_generation_prompt` template slice.
 * @returns Updated slice with empty-thought ternary branches neutralized.
 */
function stripInlineEmptyThoughtTernaries(tail: string): string {
  const exprOrComment = /\{#[\s\S]*?#\}|\{\{-?[\s\S]*?-?\}\}/g;
  return tail.replace(exprOrComment, (segment) => {
    if (segment.startsWith("{#")) return segment;
    if (!/\benable_thinking\b/.test(segment)) return segment;
    return segment.replace(JINJA_STRING_LITERAL_RE, (literal, quote: string, inner: string) => {
      if (EMPTY_THOUGHT_RE.test(unescapeJinjaString(inner).trim())) {
        return `${quote}${quote}`;
      }
      return literal;
    });
  });
}

/**
 * Whether a Jinja body is a Gemma 4 chat template that can receive the patch.
 *
 * @param template - Chat template source.
 * @returns `true` when the template uses Gemma 4 thought tokens and a generation prompt.
 */
export function isGemma4ChatTemplate(template: string): boolean {
  return (
    template.includes("<|channel>thought") &&
    template.includes("<|think|>") &&
    template.includes("add_generation_prompt")
  );
}

/**
 * Removes non-thinking `<|channel>thought\n<channel|>` prefill blocks inside
 * Gemma 4's `add_generation_prompt` section.
 *
 * Handles standalone `{% if not enable_thinking ... %}`, `{% elif %}` /
 * `{% else %}` branches inside an `enable_thinking` conditional, and inline
 * `enable_thinking` ternary expressions, without touching message-history loops
 * or thinking-enabled channel opens.
 *
 * @param template - Gemma 4 Jinja template source.
 * @returns The same template when unchanged, or a copy with the empty-thought prefill removed.
 */
export function stripGemma4EmptyThoughtPrefill(template: string): string {
  if (!isGemma4ChatTemplate(template)) return template;

  const genIdx = findGenerationPromptStart(template);
  if (genIdx === -1) return template;

  const head = template.slice(0, genIdx);
  let tail = template.slice(genIdx);

  interface Branch {
    keyword: "if" | "elif" | "else";
    condition: string;
    tagStart: number;
    tagEnd: number;
    bodyStart: number;
    bodyEnd: number;
  }

  interface IfBlock {
    branches: Branch[];
    endifStart: number;
    endifEnd: number;
  }

  const stack: Array<{ branches: Branch[] }> = [];
  const blocks: IfBlock[] = [];
  const tagOrComment = /\{#[\s\S]*?#\}|\{%-?\s*(if|elif|else|endif)\b([\s\S]*?)-?%\}/g;

  for (const match of tail.matchAll(tagOrComment)) {
    if (match[0].startsWith("{#")) continue;
    const keyword = match[1] as "if" | "elif" | "else" | "endif";
    const condition = match[2] ?? "";
    const tagStart = match.index ?? 0;
    const tagEnd = tagStart + match[0].length;

    if (keyword === "if") {
      stack.push({
        branches: [{ keyword, condition, tagStart, tagEnd, bodyStart: tagEnd, bodyEnd: tagEnd }],
      });
    } else if (keyword === "elif" || keyword === "else") {
      const current = stack.at(-1);
      if (!current) continue;
      const prev = current.branches.at(-1);
      if (prev) prev.bodyEnd = tagStart;
      current.branches.push({
        keyword,
        condition,
        tagStart,
        tagEnd,
        bodyStart: tagEnd,
        bodyEnd: tagEnd,
      });
    } else if (keyword === "endif") {
      const finished = stack.pop();
      if (!finished) continue;
      const last = finished.branches.at(-1);
      if (last) last.bodyEnd = tagStart;
      blocks.push({
        branches: finished.branches,
        endifStart: tagStart,
        endifEnd: tagEnd,
      });
    }
  }

  const removals: Array<{ start: number; end: number }> = [];

  for (const block of blocks) {
    if (block.branches.length === 1) {
      const only = block.branches[0];
      if (
        only &&
        /\benable_thinking\b/.test(only.condition) &&
        isEmptyThoughtOnlyBody(tail.slice(only.bodyStart, only.bodyEnd))
      ) {
        removals.push({
          start: expandLineRemovalStart(tail, only.tagStart, block.endifEnd),
          end: block.endifEnd,
        });
      }
      continue;
    }

    let seenEnableThinking = false;
    for (const branch of block.branches) {
      const mentionsThinking = /\benable_thinking\b/.test(branch.condition);
      const guardedByThinking =
        mentionsThinking || (branch.keyword === "else" && seenEnableThinking);
      if (mentionsThinking) seenEnableThinking = true;
      if (!guardedByThinking) continue;
      if (!isEmptyThoughtOnlyBody(tail.slice(branch.bodyStart, branch.bodyEnd))) continue;

      if (branch.keyword === "if") {
        removals.push({ start: branch.bodyStart, end: branch.bodyEnd });
      } else {
        removals.push({
          start: expandLineRemovalStart(tail, branch.tagStart, branch.bodyEnd),
          end: branch.bodyEnd,
        });
      }
    }
  }

  if (removals.length > 0) {
    removals.sort((a, b) => b.start - a.start || b.end - a.end);
    let lastStart = Number.POSITIVE_INFINITY;
    for (const range of removals) {
      if (range.end > lastStart) continue;
      tail = `${tail.slice(0, range.start)}${tail.slice(range.end)}`;
      lastStart = range.start;
    }
  }

  tail = stripInlineEmptyThoughtTernaries(tail);

  const next = `${head}${tail}`;
  return next === template ? template : next;
}

/**
 * Opens `<|channel>thought` on Gemma 4's generation prompt when thinking is on,
 * and optionally strips mismatched non-thinking empty-thought prefills for
 * Gemma 4 E2B/E4B edge checkpoints.
 *
 * Applied only inside the last `add_generation_prompt` block, after the
 * `<|turn>model` emit, so tool-response turns that already open thought are
 * unchanged. Templates that already contain {@link GEMMA4_FOLLOWUP_THOUGHT_MARKER}
 * or already emit an unclosed `<|channel>thought` in the `<|turn>model` branch
 * do not receive a duplicate open, while still honoring `stripEmptyThoughtPrefill`.
 *
 * @param template - GGUF or load-preset Jinja source.
 * @param options - Optional edge-model guard flags.
 * @returns The same template, or a copy with the requested Gemma 4 patches applied.
 */
export function ensureGemma4GenerationOpensThought(
  template: string,
  options?: Gemma4TemplatePatchOptions,
): string {
  if (!isGemma4ChatTemplate(template)) return template;

  const working = options?.stripEmptyThoughtPrefill
    ? stripGemma4EmptyThoughtPrefill(template)
    : template;

  if (working.includes(GEMMA4_FOLLOWUP_THOUGHT_MARKER)) return working;

  const genIdx = findGenerationPromptStart(working);
  if (genIdx === -1) return working;

  const head = working.slice(0, genIdx);
  const tail = working.slice(genIdx);
  const match = TURN_MODEL_EMIT.exec(tail);
  if (!match || match.index === undefined) return working;

  const insertAt = match.index + match[0].length;
  const branchBody = sliceTurnModelBranch(tail.slice(insertAt));
  if (branchAlreadyOpensThought(branchBody)) return working;

  return `${head}${tail.slice(0, insertAt)}\n${OPEN_THOUGHT_WHEN_ENABLED}${tail.slice(insertAt)}`;
}
