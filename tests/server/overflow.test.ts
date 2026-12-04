/**
 * @packageDocumentation
 * Tests for token overflow detection and truncation behavior.
 */

import { afterEach, beforeEach, describe, expect, it, mock } from "bun:test";
import type { Attachment, ChatMessage } from "@shared/types";
import {
  ContextOverflowError,
  countTemplatedPromptTokens,
  getTokenizerEpoch,
  getTokens,
  resetTokenCountCache,
  truncateMessages,
} from "../../src/server/overflow";
import { asFetch } from "../fixtures";

const originalFetch = globalThis.fetch;

describe("overflow logic", () => {
  beforeEach(() => {
    resetTokenCountCache();
    globalThis.fetch = asFetch(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const body = JSON.parse(String(init?.body ?? "{}")) as {
        content?: string;
        messages?: unknown;
      };
      if (url.includes("/v1/chat/completions/input_tokens")) {
        const serialized = JSON.stringify(body);
        const tokenCount = Math.max(1, Math.ceil(serialized.length / 3.5));
        return new Response(
          JSON.stringify({ object: "response.input_tokens", input_tokens: tokenCount }),
          {
            status: 200,
            headers: { "Content-Type": "application/json" },
          },
        );
      }
      if (url.includes("/apply-template")) {
        return new Response(JSON.stringify({ prompt: JSON.stringify(body) }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      const content = body.content ?? "";
      const tokenCount = Math.max(1, Math.ceil(content.length / 3.5));
      return new Response(JSON.stringify({ tokens: new Array(tokenCount).fill(1) }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
    resetTokenCountCache();
  });

  const mockMsg = (role: ChatMessage["role"], content: string): ChatMessage => ({
    id: Math.random().toString(),
    chatId: "1",
    role,
    content,
    rawContent: content,
    position: 0,
    createdAt: Date.now(),
  });

  const mockAttachment = (mimeType: string): Attachment => ({
    id: `att-${mimeType}`,
    messageId: "1",
    mimeType,
    filePath: `attachments/${mimeType.replace("/", "-")}`,
    fileName: "file",
    createdAt: Date.now(),
  });

  it("TruncateMiddle protects system and first closed user/assistant turn while preserving role alternation", async () => {
    const msgs = [
      mockMsg("system", "SYS ".repeat(20)),
      mockMsg("user", "FIRST USER"),
      mockMsg("assistant", "FIRST REPLY"),
      mockMsg("user", "MIDDLE USER ".repeat(400)),
      mockMsg("assistant", "MIDDLE REPLY ".repeat(400)),
      mockMsg("user", "LATEST QUERY"),
    ];

    // ctxSize 1024, maxTokens 512 -> maxPrompt 512 tokens.
    // TruncateMiddle keeps [system, first user, first reply, latest query] with strict alternation.
    const result = await truncateMessages([...msgs], "TruncateMiddle", 1024, 512, 8080);

    expect(result.map((m) => m.role)).toEqual(["system", "user", "assistant", "user"]);
    expect(result[1]?.content).toBe("FIRST USER");
    expect(result[2]?.content).toBe("FIRST REPLY");
    expect(result[3]?.content).toBe("LATEST QUERY");
  });

  it("RollingWindow removes oldest complete user/assistant turns so history starts with user", async () => {
    const msgs = [
      mockMsg("system", "SYS"),
      mockMsg("user", "OLD 1 ".repeat(400)),
      mockMsg("assistant", "OLD 2"),
      mockMsg("user", "LATEST"),
    ];

    // Dropping the oldest turn removes [OLD 1, OLD 2] together rather than leaving
    // a leading assistant message after system.
    const result = await truncateMessages([...msgs], "RollingWindow", 1024, 512, 8080);

    expect(result.map((m) => m.role)).toEqual(["system", "user"]);
    expect(result[0]?.role).toBe("system");
    expect(result[1]?.content).toBe("LATEST");
  });

  it("throws when the only message still exceeds the window", async () => {
    const msgs = [mockMsg("user", "A".repeat(10000))];
    await expect(
      truncateMessages([...msgs], "RollingWindow", 1024, 512, 8080),
    ).rejects.toBeInstanceOf(ContextOverflowError);
  });

  it("adds stored virBudget values to the tokenized template string", async () => {
    const msgs = [
      {
        ...mockMsg("user", "Hello"),
        attachments: [
          { ...mockAttachment("image/png"), virBudget: 560 },
          { ...mockAttachment("audio/wav"), virBudget: 256 },
        ],
      },
    ];

    const tokens = await getTokens(msgs, 8080);
    const applied = JSON.stringify({
      messages: [{ role: "user", content: "Hello", tool_call_id: undefined }].map((message) => ({
        role: message.role,
        content: message.content,
        ...(message.tool_call_id ? { tool_call_id: message.tool_call_id } : {}),
      })),
    });
    // The mock tokenizes JSON.stringify of the apply-template body.
    const textTokens = Math.max(
      1,
      Math.ceil(
        JSON.stringify({
          messages: [{ role: "user", content: "Hello" }],
        }).length / 3.5,
      ),
    );
    expect(tokens).toBe(textTokens + 560 + 256);
    expect(applied.length).toBeGreaterThan(0);
  });

  it("tokenizes the serialized prompt payload once and reuses the cached count", async () => {
    const msgs = [mockMsg("system", "SYS"), mockMsg("user", "One"), mockMsg("assistant", "Two")];
    const fetchMock = mock().mockImplementation(
      async (input: RequestInfo | URL, init?: RequestInit) => {
        const body = JSON.parse(String(init?.body ?? "{}")) as { content?: string };
        if (String(input).includes("/v1/chat/completions/input_tokens")) {
          const tokenCount = Math.max(1, Math.ceil(JSON.stringify(body).length / 4));
          return new Response(
            JSON.stringify({ object: "response.input_tokens", input_tokens: tokenCount }),
            {
              status: 200,
              headers: { "Content-Type": "application/json" },
            },
          );
        }
        if (String(input).includes("/apply-template")) {
          return new Response(JSON.stringify({ prompt: JSON.stringify(body) }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        }
        const tokenCount = Math.max(1, Math.ceil((body.content?.length ?? 0) / 4));
        return new Response(JSON.stringify({ tokens: new Array(tokenCount).fill(1) }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      },
    );
    globalThis.fetch = asFetch(fetchMock);

    const first = await getTokens(msgs, 8080);
    const second = await getTokens(msgs, 8080);

    expect(first).toBe(second);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("tokenizes again after the token-count cache is reset", async () => {
    const msgs = [mockMsg("user", "reset me")];
    const fetchMock = mock().mockImplementation(async (input: RequestInfo | URL) => {
      if (String(input).includes("/v1/chat/completions/input_tokens")) {
        return new Response(JSON.stringify({ object: "response.input_tokens", input_tokens: 3 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (String(input).includes("/apply-template")) {
        return new Response(JSON.stringify({ prompt: "reset me" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify({ tokens: [1, 1, 1] }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });
    globalThis.fetch = asFetch(fetchMock);
    const epoch = getTokenizerEpoch();

    const first = await getTokens(msgs, 8080);
    resetTokenCountCache();
    const second = await getTokens(msgs, 8080);

    expect(first).toBe(second);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(getTokenizerEpoch()).toBe(epoch + 1);
  });

  it("truncates based on tool and schema overhead in the assembled request payload", async () => {
    const msgs = [
      mockMsg("system", "SYS".repeat(20)),
      mockMsg("assistant", "OLD ".repeat(2500)),
      mockMsg("user", "LATEST QUESTION".repeat(8)),
    ];

    const result = await truncateMessages([...msgs], "RollingWindow", 1024, 512, 8080, true, {
      tools: [
        {
          type: "function",
          function: {
            name: "tool",
            description: "T".repeat(80),
            parameters: {
              type: "object",
              properties: { value: { type: "string" } },
            },
          },
        },
      ],
      responseFormat: {
        type: "json_schema",
        schema: {
          type: "object",
          properties: {
            result: { type: "string", description: "S".repeat(40) },
          },
        },
      },
    });

    expect(result).toHaveLength(2);
    expect(result[0]?.role).toBe("system");
    expect(result[1]?.role).toBe("user");
    expect(result[1]?.content).toContain("LATEST QUESTION");
  });

  it("drops another group when the character estimate still exceeds the exact token count", async () => {
    const msgs = [
      mockMsg("system", "SYS"),
      mockMsg("user", "A".repeat(400)),
      mockMsg("assistant", "B".repeat(400)),
      mockMsg("user", "LATEST"),
    ];
    const fetchMock = mock().mockImplementation(
      async (input: RequestInfo | URL, init?: RequestInit) => {
        const body = JSON.parse(String(init?.body ?? "{}")) as { content?: string };
        if (String(input).includes("/v1/chat/completions/input_tokens")) {
          const tokenCount = Math.max(1, JSON.stringify(body).length * 2);
          return new Response(
            JSON.stringify({ object: "response.input_tokens", input_tokens: tokenCount }),
            {
              status: 200,
              headers: { "Content-Type": "application/json" },
            },
          );
        }
        if (String(input).includes("/apply-template")) {
          return new Response(JSON.stringify({ prompt: JSON.stringify(body) }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        }
        const tokenCount = Math.max(1, (body.content?.length ?? 0) * 2);
        return new Response(JSON.stringify({ tokens: new Array(tokenCount).fill(1) }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      },
    );
    globalThis.fetch = asFetch(fetchMock);
    resetTokenCountCache();

    const result = await truncateMessages([...msgs], "RollingWindow", 1024, 512, 8080);

    expect(result.map((message) => message.role)).toEqual(["system", "user"]);
    expect(result.at(-1)?.content).toBe("LATEST");
    expect(fetchMock.mock.calls.length).toBeGreaterThan(0);
    expect(fetchMock.mock.calls.length).toBeLessThanOrEqual(12);
  });

  it("TruncateMiddle removes assistant tool-call groups atomically", async () => {
    const toolCallsJson = JSON.stringify([
      {
        id: "call_1",
        type: "function",
        function: { name: "calculate", arguments: '{"expression":"2+2"}' },
      },
    ]);
    const msgs: ChatMessage[] = [
      mockMsg("system", "SYS ".repeat(100)),
      mockMsg("user", "FIRST USER ".repeat(100)),
      {
        ...mockMsg("assistant", "CALL ".repeat(1000)),
        toolCallsJson,
      },
      { ...mockMsg("tool", "RESULT ".repeat(200)), toolCallId: "call_1" },
      mockMsg("user", "LATEST QUERY"),
    ];

    const result = await truncateMessages([...msgs], "TruncateMiddle", 1024, 512, 8080);
    const roles = result.map((message) => message.role);
    const toolIndex = roles.indexOf("tool");
    if (toolIndex !== -1) {
      expect(roles[toolIndex - 1]).toBe("assistant");
      expect(result[toolIndex - 1]?.toolCallsJson).toBeTruthy();
    }
    expect(result.some((message) => message.role === "tool" && !roles.includes("assistant"))).toBe(
      false,
    );
    expect(result.at(-1)?.content).toBe("LATEST QUERY");
    expect(result.find((message) => message.toolCallsJson)).toBeUndefined();
    expect(result.find((message) => message.role === "tool")).toBeUndefined();
  });

  it("StopAtLimit throws before returning an oversized history", async () => {
    const msgs = [
      mockMsg("system", "SYS ".repeat(100)),
      mockMsg("user", "FIRST USER ".repeat(100)),
      mockMsg("assistant", "MIDDLE ".repeat(1000)),
      mockMsg("user", "LATEST QUERY"),
    ];
    await expect(
      truncateMessages([...msgs], "StopAtLimit", 1024, 512, 8080),
    ).rejects.toBeInstanceOf(ContextOverflowError);
  });

  it("enforces overflow limits even when maxTokens meets or exceeds ctxSize", async () => {
    const msgs = [
      mockMsg("system", "SYS"),
      mockMsg("user", "OLD ".repeat(400)),
      mockMsg("assistant", "REPLY ".repeat(400)),
      mockMsg("user", "LATEST"),
    ];

    await expect(
      truncateMessages([...msgs], "StopAtLimit", 1024, 4096, 8080),
    ).rejects.toBeInstanceOf(ContextOverflowError);

    const truncated = await truncateMessages([...msgs], "RollingWindow", 1024, 4096, 8080);
    expect(truncated.length).toBeLessThan(msgs.length);
    expect(truncated.at(-1)?.content).toBe("LATEST");
  });

  it("reports the active policy label in overflow errors instead of hardcoding Stop At Limit", async () => {
    const msgs = [mockMsg("user", "A".repeat(10000))];
    await expect(truncateMessages([...msgs], "RollingWindow", 1024, 512, 8080)).rejects.toThrow(
      "Rolling Window",
    );
    await expect(truncateMessages([...msgs], "TruncateMiddle", 1024, 512, 8080)).rejects.toThrow(
      "Truncate Middle",
    );
  });

  it("drops only the minimum number of complete turns required via exact binary search", async () => {
    const msgs = [
      mockMsg("system", "SYS"),
      mockMsg("user", "1".repeat(800)),
      mockMsg("assistant", "2".repeat(800)),
      mockMsg("user", "3".repeat(800)),
      mockMsg("assistant", "4".repeat(800)),
      mockMsg("user", "LATEST"),
    ];
    globalThis.fetch = asFetch(async (input: RequestInfo | URL, init?: RequestInit) => {
      const body = JSON.parse(String(init?.body ?? "{}")) as {
        content?: string;
        messages?: Array<{ content?: string }>;
      };
      if (String(input).includes("/v1/chat/completions/input_tokens")) {
        const joined = (body.messages ?? []).map((m) => m.content ?? "").join("|");
        const tokens = Math.max(1, Math.ceil(joined.length / 8));
        return new Response(
          JSON.stringify({ object: "response.input_tokens", input_tokens: tokens }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (String(input).includes("/apply-template")) {
        return new Response(
          JSON.stringify({ prompt: (body.messages ?? []).map((m) => m.content ?? "").join("|") }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      // 8 chars per token so each 800-char message is 100 tokens; each turn is ~200 tokens.
      const tokens = Math.max(1, Math.ceil((body.content?.length ?? 0) / 8));
      return new Response(JSON.stringify({ tokens: new Array(tokens).fill(1) }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });
    resetTokenCountCache();

    // ctxSize 600, maxTokens 512 -> smooth 50% cap reserves 300 -> maxPromptTokens = 300.
    // Two turns (~402 tokens) exceed 300; dropping only the first turn leaves turn 2 (~202 tokens <= 300).
    const result = await truncateMessages([...msgs], "RollingWindow", 600, 512, 8080);
    expect(result.map((m) => m.role)).toEqual(["system", "user", "assistant", "user"]);
    expect(result[1]?.content).toBe("3".repeat(800));
    expect(result[2]?.content).toBe("4".repeat(800));
    expect(result.at(-1)?.content).toBe("LATEST");
  });

  it("caps reserved completion tokens smoothly at 50% of ctxSize without a cliff at maxTokens = ctxSize - 1", async () => {
    // 1000-token prompt on 4096 ctxSize: must fit for BOTH maxTokens=4095 and maxTokens=4096
    // because smooth capping reserves at most 2048 (leaving 2048 prompt tokens), never 4095 (leaving 1).
    globalThis.fetch = asFetch(async (input: RequestInfo | URL) => {
      if (String(input).includes("/v1/chat/completions/input_tokens")) {
        return new Response(
          JSON.stringify({ object: "response.input_tokens", input_tokens: 1000 }),
          { status: 200 },
        );
      }
      if (String(input).includes("/apply-template")) {
        return new Response(JSON.stringify({ prompt: "fixed" }), { status: 200 });
      }
      return new Response(JSON.stringify({ tokens: new Array(1000).fill(1) }), { status: 200 });
    });
    resetTokenCountCache();

    const msgs = [mockMsg("user", "hello")];
    const at4095 = await truncateMessages([...msgs], "StopAtLimit", 4096, 4095, 8080);
    const at4096 = await truncateMessages([...msgs], "StopAtLimit", 4096, 4096, 8080);
    expect(at4095).toHaveLength(1);
    expect(at4096).toHaveLength(1);
  });

  it("never leaves a trailing [system, assistant, tool] sequence on tool-recursion overflow", async () => {
    const toolCallsJson = JSON.stringify([
      {
        id: "call_active",
        type: "function",
        function: { name: "calculate", arguments: '{"expression":"1+1"}' },
      },
    ]);
    const msgs: ChatMessage[] = [
      mockMsg("system", "SYS"),
      mockMsg("user", "OLD USER ".repeat(400)),
      mockMsg("assistant", "OLD ASSISTANT ".repeat(400)),
      mockMsg("user", "ACTIVE USER"),
      { ...mockMsg("assistant", ""), toolCallsJson },
      { ...mockMsg("tool", "2"), toolCallId: "call_active" },
    ];

    const result = await truncateMessages([...msgs], "RollingWindow", 1024, 512, 8080);
    expect(result.map((m) => m.role)).toEqual(["system", "user", "assistant", "tool"]);
    expect(result[1]?.content).toBe("ACTIVE USER");
  });

  it("strips media parts during text-only input_tokens counting when mediaTokens are pre-measured", async () => {
    const capturedBodies: Array<{ messages?: Array<{ role: string; content: unknown }> }> = [];
    globalThis.fetch = asFetch(async (input: RequestInfo | URL, init?: RequestInit) => {
      expect(String(input)).toContain("/v1/chat/completions/input_tokens");
      capturedBodies.push(
        JSON.parse(String(init?.body ?? "{}")) as {
          messages?: Array<{ role: string; content: unknown }>;
        },
      );
      return new Response(JSON.stringify({ object: "response.input_tokens", input_tokens: 24 }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });
    resetTokenCountCache();

    const total = await countTemplatedPromptTokens({
      port: 8080,
      messages: [
        {
          role: "user",
          content: [
            { type: "input_audio", input_audio: { url: "file://a.wav" } },
            { type: "input_video", input_video: { url: "file://v.mp4" } },
            { type: "image_url", image_url: { url: "file://i.png" } },
            { type: "text", text: "describe this clip" },
          ],
        },
      ],
      mediaTokens: 12680,
      stripMediaParts: true,
    });

    expect(total).toBe(24 + 12680);
    expect(capturedBodies.at(-1)?.messages).toEqual([
      {
        role: "user",
        content: "describe this clip",
      },
    ]);
  });

  it("falls back to /apply-template and /tokenize when /v1/chat/completions/input_tokens returns 404", async () => {
    const calledPaths: string[] = [];
    globalThis.fetch = asFetch(async (input: RequestInfo | URL) => {
      const url = String(input);
      calledPaths.push(new URL(url).pathname);
      if (url.includes("/v1/chat/completions/input_tokens")) {
        return new Response("Not Found", { status: 404 });
      }
      if (url.includes("/apply-template")) {
        return new Response(JSON.stringify({ prompt: "rendered fallback prompt" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify({ tokens: [1, 2, 3, 4, 5] }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });
    resetTokenCountCache();

    const tokens = await countTemplatedPromptTokens({
      port: 8080,
      messages: [{ role: "user", content: "legacy server" }],
      mediaTokens: 560,
    });
    expect(tokens).toBe(565);
    expect(calledPaths).toEqual([
      "/v1/chat/completions/input_tokens",
      "/apply-template",
      "/tokenize",
    ]);
  });
});
