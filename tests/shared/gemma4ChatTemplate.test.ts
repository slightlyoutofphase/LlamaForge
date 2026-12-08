/**
 * @packageDocumentation
 * Tests for Gemma 4 follow-up thinking and edge-checkpoint empty-thought-prefill template patches.
 */

import { describe, expect, it } from "bun:test";
import { Template } from "@huggingface/jinja";
import {
  ensureGemma4GenerationOpensThought,
  GEMMA4_FOLLOWUP_THOUGHT_MARKER,
  isGemma4ChatTemplate,
  isGemma4EdgeModel,
  stripGemma4EmptyThoughtPrefill,
} from "../../src/shared/gemma4ChatTemplate";

const GOOGLE_GENERATION_PROMPT = `{%- if add_generation_prompt -%}
 {%- if ns.prev_message_type != 'tool_response' and ns.prev_message_type != 'tool_call' -%}
 {{- '<|turn>model\\n' -}}
 {%- elif ns.prev_message_type == 'tool_response' and enable_thinking -%}
 {{- '<|channel>thought\\n' -}}
 {%- endif -%}
{%- endif -%}`;

const LLAMACPP_31B_GENERATION_PROMPT = `{%- if add_generation_prompt -%}
 {%- if ns.prev_message_type != 'tool_response' and ns.prev_message_type != 'tool_call' -%}
 {{- '<|turn>model\\n' -}}
 {%- if not enable_thinking | default(false) -%}
 {{- '<|channel>thought\\n<channel|>' -}}
 {%- endif -%}
 {%- endif -%}
{%- endif -%}`;

const CANONICAL_31B_2026_07_09_GENERATION_PROMPT = `{%- if add_generation_prompt -%}
    {%- if ns.prev_message_type != 'tool_response' and ns.prev_message_type != 'tool_call' -%}
        {{- '<|turn>model\\n' -}}
        {%- if not enable_thinking -%}
            {{- '<|channel>thought\\n<channel|>' -}}
        {%- endif -%}
    {%- elif ns.prev_message_type == 'tool_response' and enable_thinking -%}
        {{- '<|channel>thought\\n' -}}
    {%- endif -%}
{%- endif -%}`;

const INITIAL_31B_SIBLING_GENERATION_PROMPT = `{%- if add_generation_prompt -%}
    {%- if ns.prev_message_type != 'tool_response' -%}
        {{- '<|turn>model\\n' -}}
    {%- endif -%}
    {%- if not enable_thinking | default(false) -%}
        {{- '<|channel>thought\\n<channel|>' -}}
    {%- endif -%}
{%- endif -%}`;

/**
 * Minimal executable Gemma 4-shaped template wrapping a generation-prompt fragment.
 *
 * @param generationPrompt - The `add_generation_prompt` block to embed.
 * @returns A template that {@link isGemma4ChatTemplate} accepts and `@huggingface/jinja` can render.
 */
function wrapGemma4(generationPrompt: string): string {
  return `{%- set ns = namespace(prev_message_type=prev_type | default(none)) -%}
{%- set enable_thinking = enable_thinking | default(false) -%}
{%- if enable_thinking -%}{{- '<|turn>system\\n<|think|>\\n<turn|>\\n' -}}{%- endif -%}
{%- for message in messages -%}
{{- '<|turn>' + message['role'] + '\\n' -}}
{%- if message.get('reasoning_content') -%}{{- '<|channel>thought\\n' + message['reasoning_content'] + '\\n<channel|>' -}}{%- endif -%}
{{- message['content'] + '<turn|>\\n' -}}
{%- endfor -%}
${generationPrompt}`;
}

/**
 * Renders a wrapped Gemma 4 template with `@huggingface/jinja`.
 *
 * @param source - Jinja template source.
 * @param vars - Template context variables.
 * @returns Rendered prompt text.
 */
function renderTemplate(source: string, vars: Record<string, unknown>): string {
  return new Template(source).render({
    messages: [{ role: "user", content: "Hello" }],
    add_generation_prompt: true,
    ...vars,
  });
}

describe("gemma4ChatTemplate", () => {
  it("detects Gemma 4 templates by thought tokens and generation prompt", () => {
    expect(isGemma4ChatTemplate(wrapGemma4(GOOGLE_GENERATION_PROMPT))).toBe(true);
    expect(
      isGemma4ChatTemplate("{%- if add_generation_prompt -%}{{ bos_token }}{%- endif -%}"),
    ).toBe(false);
  });

  it("identifies Gemma 4 E2B/E4B edge checkpoints from PLE and shared-KV metadata", () => {
    expect(
      isGemma4EdgeModel({
        architecture: "gemma4",
        perLayerInputEmbeddingLength: 256,
        sharedKvLayers: 18,
      }),
    ).toBe(true);
    expect(
      isGemma4EdgeModel({
        architecture: "gemma-4",
        perLayerInputEmbeddingLength: 256,
        sharedKvLayers: undefined,
      }),
    ).toBe(true);
    expect(
      isGemma4EdgeModel({
        architecture: "gemma4",
        perLayerInputEmbeddingLength: undefined,
        sharedKvLayers: 20,
      }),
    ).toBe(true);
    expect(
      isGemma4EdgeModel({
        architecture: "gemma4",
        perLayerInputEmbeddingLength: 0,
        sharedKvLayers: 0,
      }),
    ).toBe(false);
    expect(
      isGemma4EdgeModel({
        architecture: "gemma4",
        perLayerInputEmbeddingLength: undefined,
        sharedKvLayers: undefined,
      }),
    ).toBe(false);
    expect(
      isGemma4EdgeModel({
        architecture: "qwen3",
        perLayerInputEmbeddingLength: 256,
        sharedKvLayers: 18,
      }),
    ).toBe(false);
    expect(isGemma4EdgeModel(null)).toBe(false);
    expect(isGemma4EdgeModel(undefined)).toBe(false);
  });

  it("opens a thought channel after <|turn>model when enable_thinking is on", () => {
    const patched = ensureGemma4GenerationOpensThought(wrapGemma4(GOOGLE_GENERATION_PROMPT));
    expect(patched).toContain(GEMMA4_FOLLOWUP_THOUGHT_MARKER);
    expect(patched).toContain("{%- if enable_thinking -%}");
    expect(patched).toContain("{{- '<|channel>thought\\n' -}}");
    expect(patched.indexOf("<|turn>model\\n")).toBeLessThan(
      patched.indexOf(GEMMA4_FOLLOWUP_THOUGHT_MARKER),
    );
    expect(patched).toContain(
      "{%- elif ns.prev_message_type == 'tool_response' and enable_thinking -%}",
    );
  });

  it("keeps the empty thought skip by default for 12B/26B/31B templates", () => {
    const patched = ensureGemma4GenerationOpensThought(wrapGemma4(LLAMACPP_31B_GENERATION_PROMPT));
    expect(patched).toContain("{%- if not enable_thinking | default(false) -%}");
    expect(patched).toContain("{{- '<|channel>thought\\n<channel|>' -}}");
    expect(patched).toContain(GEMMA4_FOLLOWUP_THOUGHT_MARKER);
    expect(renderTemplate(patched, { enable_thinking: false })).toEndWith(
      "<|turn>model\n<|channel>thought\n<channel|>",
    );
    expect(renderTemplate(patched, { enable_thinking: true })).toEndWith(
      "<|turn>model\n<|channel>thought\n",
    );
  });

  it("strips the canonical 31B empty-thought prefill for E2B/E4B edge models while keeping thinking-on and tool-response branches", () => {
    const source = wrapGemma4(CANONICAL_31B_2026_07_09_GENERATION_PROMPT);
    const patched = ensureGemma4GenerationOpensThought(source, {
      stripEmptyThoughtPrefill: true,
    });

    expect(patched).not.toContain("<|channel>thought\\n<channel|>");
    expect(patched).toContain(GEMMA4_FOLLOWUP_THOUGHT_MARKER);
    expect(renderTemplate(patched, { enable_thinking: false })).toBe(
      "<|turn>user\nHello<turn|>\n<|turn>model\n",
    );
    expect(renderTemplate(patched, { enable_thinking: true })).toBe(
      "<|turn>system\n<|think|>\n<turn|>\n<|turn>user\nHello<turn|>\n<|turn>model\n<|channel>thought\n",
    );
    // Tool-response continuation branch stays intact for both thinking states.
    expect(
      renderTemplate(patched, { enable_thinking: true, prev_type: "tool_response" }),
    ).toEndWith("<|channel>thought\n");
    expect(
      renderTemplate(patched, { enable_thinking: false, prev_type: "tool_response" }),
    ).toEndWith("<turn|>\n");
    // Historical reasoning replay in the message loop is untouched.
    expect(
      renderTemplate(patched, {
        enable_thinking: false,
        messages: [
          { role: "user", content: "Hi" },
          { role: "model", content: "Yo", reasoning_content: "plan" },
          { role: "user", content: "Next" },
        ],
      }),
    ).toContain("<|channel>thought\nplan\n<channel|>Yo<turn|>\n");
  });

  it("strips sibling and default(false) empty-thought prefill variants cleanly", () => {
    for (const fragment of [
      LLAMACPP_31B_GENERATION_PROMPT,
      INITIAL_31B_SIBLING_GENERATION_PROMPT,
    ]) {
      const patched = ensureGemma4GenerationOpensThought(wrapGemma4(fragment), {
        stripEmptyThoughtPrefill: true,
      });
      expect(renderTemplate(patched, { enable_thinking: false })).toEndWith("<|turn>model\n");
      expect(renderTemplate(patched, { enable_thinking: true })).toEndWith(
        "<|turn>model\n<|channel>thought\n",
      );
    }
  });

  it("strips empty-thought else/elif branches and inline enable_thinking ternaries without breaking thinking-on", () => {
    const elseVariant = wrapGemma4(`{%- if add_generation_prompt -%}
    {{- '<|turn>model\\n' -}}
    {%- if enable_thinking -%}
        {{- '<|channel>thought\\n' -}}
    {%- else -%}
        {{- '<|channel>thought\\n<channel|>' -}}
    {%- endif -%}
{%- endif -%}`);
    const strippedElse = ensureGemma4GenerationOpensThought(elseVariant, {
      stripEmptyThoughtPrefill: true,
    });
    expect(renderTemplate(strippedElse, { enable_thinking: false })).toEndWith("<|turn>model\n");
    expect(renderTemplate(strippedElse, { enable_thinking: true })).toEndWith(
      "<|turn>model\n<|channel>thought\n",
    );

    const invertedIfElse = wrapGemma4(`{%- if add_generation_prompt -%}
    {{- '<|turn>model\\n' -}}
    {%- if not enable_thinking -%}
        {{- '<|channel>thought\\n<channel|>' -}}
    {%- else -%}
        {{- '<|channel>thought\\n' -}}
    {%- endif -%}
{%- endif -%}`);
    const strippedInverted = ensureGemma4GenerationOpensThought(invertedIfElse, {
      stripEmptyThoughtPrefill: true,
    });
    expect(renderTemplate(strippedInverted, { enable_thinking: false })).toEndWith(
      "<|turn>model\n",
    );
    expect(renderTemplate(strippedInverted, { enable_thinking: true })).toEndWith(
      "<|turn>model\n<|channel>thought\n",
    );

    const ternaryVariant = wrapGemma4(`{%- if add_generation_prompt -%}
    {{- '<|turn>model\\n' -}}
    {{- '<|channel>thought\\n' if enable_thinking else '<|channel>thought\\n<channel|>' -}}
{%- endif -%}`);
    const strippedTernary = ensureGemma4GenerationOpensThought(ternaryVariant, {
      stripEmptyThoughtPrefill: true,
    });
    expect(renderTemplate(strippedTernary, { enable_thinking: false })).toEndWith("<|turn>model\n");
    expect(renderTemplate(strippedTernary, { enable_thinking: true })).toEndWith(
      "<|turn>model\n<|channel>thought\n",
    );
  });

  it("still strips empty-thought prefill on an already-marked template and stays idempotent", () => {
    const marked = ensureGemma4GenerationOpensThought(
      wrapGemma4(CANONICAL_31B_2026_07_09_GENERATION_PROMPT),
    );
    const stripped = ensureGemma4GenerationOpensThought(marked, {
      stripEmptyThoughtPrefill: true,
    });
    expect(stripped).not.toContain("<|channel>thought\\n<channel|>");
    expect(stripped.split(GEMMA4_FOLLOWUP_THOUGHT_MARKER).length - 1).toBe(1);
    expect(ensureGemma4GenerationOpensThought(stripped, { stripEmptyThoughtPrefill: true })).toBe(
      stripped,
    );
    expect(stripGemma4EmptyThoughtPrefill(stripped)).toBe(stripped);
  });

  it("does not patch twice", () => {
    const once = ensureGemma4GenerationOpensThought(wrapGemma4(GOOGLE_GENERATION_PROMPT));
    const twice = ensureGemma4GenerationOpensThought(once);
    expect(twice).toBe(once);
    expect(twice.split(GEMMA4_FOLLOWUP_THOUGHT_MARKER).length - 1).toBe(1);
  });

  it("leaves non-Gemma templates unchanged", () => {
    const qwen = "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}";
    expect(ensureGemma4GenerationOpensThought(qwen)).toBe(qwen);
    expect(ensureGemma4GenerationOpensThought(qwen, { stripEmptyThoughtPrefill: true })).toBe(qwen);
    expect(stripGemma4EmptyThoughtPrefill(qwen)).toBe(qwen);
  });

  it("does not inject a duplicate thought open when the template already opens thought without LlamaForge's marker", () => {
    const alreadyOpen = wrapGemma4(`{%- if add_generation_prompt -%}
 {%- if ns.prev_message_type != 'tool_response' -%}
 {{- '<|turn>model\\n' -}}
 {%- if enable_thinking -%}
 {{- '<|channel>thought\\n' -}}
 {%- endif -%}
 {%- endif -%}
{%- endif -%}`);
    expect(ensureGemma4GenerationOpensThought(alreadyOpen)).toBe(alreadyOpen);

    const directOpen = wrapGemma4(`{%- if add_generation_prompt -%}
 {{- '<|turn>model\\n' -}}
 {{- '<|channel>thought\\n' -}}
{%- endif -%}`);
    expect(ensureGemma4GenerationOpensThought(directOpen)).toBe(directOpen);
  });
});
