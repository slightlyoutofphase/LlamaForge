/**
 * @packageDocumentation
 * Regression tests for the singleton Markdown pipeline, block-splitting streaming
 * renderer, store streaming-tail isolation, token frame compaction, and unread-ID
 * referential stability.
 */

import { afterEach, describe, expect, it } from "bun:test";
import type { ChatMessage, WsTokenFrame } from "@shared/types";
import { cleanup, render } from "@testing-library/react";
import {
  selectMarkdownPlugins,
  splitMarkdownBlocks,
  StreamingMarkdown,
} from "../../src/client/components/chat/markdownPipeline";
import {
  addUnreadChatId,
  compactTokenFrame,
  createStoreRuntime,
  removeUnreadChatId,
  selectHistoricalMessages,
  selectStreamingTailMessage,
} from "../../src/client/store/runtime";
import type { AppState } from "../../src/client/store/types";

describe("markdownPipeline", () => {
  afterEach(() => {
    cleanup();
  });

  it("splits paragraphs on blank lines while keeping fenced code and math blocks intact", () => {
    expect(splitMarkdownBlocks("")).toEqual([]);
    expect(splitMarkdownBlocks("Single paragraph")).toEqual(["Single paragraph"]);

    const doc = [
      "First paragraph.",
      "",
      "```ts",
      "const a = 1;",
      "",
      "const b = 2;",
      "```",
      "",
      "$$",
      "x = 1",
      "",
      "y = 2",
      "$$",
      "",
      "Trailing paragraph.",
    ].join("\n");

    expect(splitMarkdownBlocks(doc)).toEqual([
      "First paragraph.",
      "```ts\nconst a = 1;\n\nconst b = 2;\n```",
      "$$\nx = 1\n\ny = 2\n$$",
      "Trailing paragraph.",
    ]);
  });

  it("keeps unclosed streaming fences, loose lists, and reference-link docs unsplit where needed", () => {
    const unclosedFence = "Intro\n\n```py\ndef f():\n\n    return 1";
    expect(splitMarkdownBlocks(unclosedFence)).toEqual([
      "Intro",
      "```py\ndef f():\n\n    return 1",
    ]);

    const looseList = "1. First\n\n2. Second\n\n3. Third";
    expect(splitMarkdownBlocks(looseList)).toEqual([looseList]);

    const refDoc = "Read [the guide][1].\n\n[1]: https://example.com";
    expect(splitMarkdownBlocks(refDoc)).toEqual([refDoc]);
  });

  it("omits math and highlight plugins for plain prose and reuses singleton plugins for code/math", () => {
    const prose = selectMarkdownPlugins("Just **bold** text", true);
    expect(prose.remarkPlugins).toHaveLength(1);
    expect(prose.rehypePlugins).toHaveLength(0);

    const streamingCode = selectMarkdownPlugins("```js\nconst x = 1;\n```", false);
    expect(streamingCode.rehypePlugins).toHaveLength(0);

    const finalCodeA = selectMarkdownPlugins("```js\nconst x = 1;\n```", true);
    const finalCodeB = selectMarkdownPlugins("~~~py\nx = 2\n~~~", true);
    expect(finalCodeA.rehypePlugins).toHaveLength(1);
    expect(finalCodeA.rehypePlugins).toBe(finalCodeB.rehypePlugins);

    const mathAndCode = selectMarkdownPlugins("Inline $x^2$\n\n```js\n1\n```", true);
    expect(mathAndCode.remarkPlugins).toHaveLength(2);
    expect(mathAndCode.rehypePlugins).toHaveLength(2);
  });

  it("renders multi-block streaming Markdown without highlighting and highlights once finalized", () => {
    const md = "First block.\n\n```js\nconst answer = 42;\n```\n\nThird block.";
    const streaming = render(<StreamingMarkdown content={md} isStreaming={true} />);
    expect(streaming.container.querySelector(".hljs")).toBeNull();
    expect(streaming.container.textContent).toContain("First block.");
    expect(streaming.container.textContent).toContain("const answer = 42;");
    expect(streaming.container.textContent).toContain("Third block.");
    streaming.unmount();

    const finalized = render(<StreamingMarkdown content={md} isStreaming={false} />);
    expect(finalized.container.querySelector(".hljs")).toBeTruthy();
    finalized.unmount();
  });
});

describe("store streaming performance helpers", () => {
  it("preserves unreadChatIds referential identity on no-op add and remove", () => {
    const initial = ["chat-1", "chat-2"];
    expect(addUnreadChatId(initial, "chat-1")).toBe(initial);
    expect(addUnreadChatId(initial, undefined)).toBe(initial);

    const added = addUnreadChatId(initial, "chat-3");
    expect(added).toEqual(["chat-1", "chat-2", "chat-3"]);
    expect(added).not.toBe(initial);

    expect(removeUnreadChatId(added, "chat-missing")).toBe(added);
    expect(removeUnreadChatId(added, "chat-2")).toEqual(["chat-1", "chat-3"]);
  });

  it("compacts adjacent token frames without dropping timing or cache counters", () => {
    const first: WsTokenFrame = {
      type: "token",
      chatId: "c1",
      messageId: "m1",
      delta: "Hello",
      contentOffset: 0,
      tokensCached: 128,
      promptTokens: 512,
      contextSize: 8192,
      predictedTokens: 1,
    };
    const second: WsTokenFrame = {
      type: "token",
      chatId: "c1",
      messageId: "m1",
      delta: " world",
      thinkingDelta: "",
      contentOffset: 5,
      predictedTokens: 2,
      tokensPerSecond: 42.5,
      thinkingDurationMs: 900,
    };

    const merged = compactTokenFrame(first, second);
    expect(merged.delta).toBe("Hello world");
    expect(merged.contentOffset).toBe(0);
    expect(merged.tokensCached).toBe(128);
    expect(merged.promptTokens).toBe(512);
    expect(merged.contextSize).toBe(8192);
    expect(merged.predictedTokens).toBe(2);
    expect(merged.tokensPerSecond).toBe(42.5);
    expect(merged.thinkingDurationMs).toBe(900);
  });

  it("keeps historicalMessages referentially identical across streamed tail token frames", () => {
    const userMsg: ChatMessage = {
      id: "u1",
      chatId: "c1",
      role: "user",
      content: "Hi",
      rawContent: "Hi",
      position: 0,
      createdAt: 1,
    };
    const baseState = {
      currentChatId: "c1",
      messages: [userMsg],
      historicalMessages: [userMsg],
      streamingTailMessage: null,
      totalMessages: 1,
      generationStats: null,
      isGenerating: true,
    } as unknown as AppState;

    const runtime = createStoreRuntime();
    const afterToken1 = {
      ...baseState,
      ...runtime.reduceLiveTokenFrame(baseState, {
        type: "token",
        chatId: "c1",
        messageId: "a1",
        delta: "Hello",
        contentOffset: 0,
      }),
    } as AppState;

    const historicalAfter1 = selectHistoricalMessages(afterToken1);
    expect(historicalAfter1).toHaveLength(1);
    expect(historicalAfter1[0]?.id).toBe("u1");
    expect(selectStreamingTailMessage(afterToken1)?.content).toBe("Hello");

    const afterToken2 = {
      ...afterToken1,
      ...runtime.reduceLiveTokenFrame(afterToken1, {
        type: "token",
        chatId: "c1",
        messageId: "a1",
        delta: " there!",
        contentOffset: 5,
      }),
    } as AppState;

    expect(selectHistoricalMessages(afterToken2)).toBe(historicalAfter1);
    expect(selectStreamingTailMessage(afterToken2)?.content).toBe("Hello there!");
  });
});
