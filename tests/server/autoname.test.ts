/**
 * @packageDocumentation
 * Tests for automatic chat naming behavior.
 */

import { afterEach, beforeEach, describe, expect, it, spyOn } from "bun:test";
import * as autoname from "../../src/server/autoname";
import {
  __setAutonameStartDelayMs,
  AutonameError,
  cancelActiveAutoname,
  cleanAutonameTitle,
  triggerAutoname,
} from "../../src/server/autoname";
import { getActiveGenerations } from "../../src/server/generationRegistry";
import * as llamaServer from "../../src/server/llamaServer";
import * as logger from "../../src/server/logger";
import { addMessage, createChat, getChat, updateChat } from "../../src/server/persistence/chatRepo";
import { initDb, resetDb } from "../../src/server/persistence/db";
import { proxyCompletion } from "../../src/server/streamProxy";
import * as wsHub from "../../src/server/wsHub";
import { asFetch } from "../fixtures";

describe("autoname", () => {
  beforeEach(async () => {
    await initDb(":memory:");
    __setAutonameStartDelayMs(0);
    getActiveGenerations().clear();
  });

  afterEach(() => {
    __setAutonameStartDelayMs(2000);
    resetDb();
  });

  it("strips a title label without requiring a second space", () => {
    expect(cleanAutonameTitle("Title: Recipe notes")).toBe("Recipe notes");
    expect(cleanAutonameTitle("Summary of cakes")).toBe("cakes");
    expect(cleanAutonameTitle("Python array sorting")).toBe("Python array sorting");
    expect(cleanAutonameTitle("A Guide to Rust")).toBe("A Guide to Rust");
    expect(cleanAutonameTitle("Topic: Rust ownership")).toBe("Rust ownership");
    expect(cleanAutonameTitle("Topicality")).toBe("Topicality");
  });

  it("ignores invalid or short chats", async () => {
    // If we call triggerAutoname with a nonexistent ID, it should gracefully return null without throwing
    await expect(triggerAutoname("nonexistent_id")).resolves.toBeNull();
  });

  it("posts to chat completions with thinking disabled and strips leftover think tags", async () => {
    const chat = await createChat("New Chat");
    await addMessage({
      id: "u1",
      chatId: chat.id,
      role: "user",
      content: "How do I sort a Python list?",
      rawContent: "How do I sort a Python list?",
      position: 0,
      createdAt: Date.now(),
    });
    await addMessage({
      id: "a1",
      chatId: chat.id,
      role: "assistant",
      content: "Use list.sort() or sorted().",
      rawContent: "Use list.sort() or sorted().",
      position: 1,
      createdAt: Date.now(),
    });

    const statusSpy = spyOn(llamaServer, "getServerStatus").mockReturnValue({
      status: "running",
      port: 8080,
      config: null,
    });
    let capturedUrl = "";
    let capturedBody: unknown = null;
    const originalFetch = globalThis.fetch;
    globalThis.fetch = asFetch(async (input: RequestInfo | URL, init?: RequestInit) => {
      capturedUrl = String(input);
      capturedBody = init?.body ? JSON.parse(String(init.body)) : null;
      return new Response(
        JSON.stringify({
          choices: [{ message: { content: "<think>\nplan\n</think>Python list sorting" } }],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    });

    try {
      await triggerAutoname(chat.id);
      expect(capturedUrl).toContain("/v1/chat/completions");
      expect(capturedBody).toEqual(
        expect.objectContaining({
          n_predict: 24,
          reasoning_format: "none",
          reasoning_budget: 0,
          chat_template_kwargs: expect.objectContaining({ enable_thinking: false }),
        }),
      );
      const renamed = await getChat(chat.id);
      expect(renamed?.name).toBe("Python list sorting");
    } finally {
      globalThis.fetch = originalFetch;
      statusSpy.mockRestore();
    }
  });

  it("a send during autoname aborts it and leaves the chat name unchanged", async () => {
    const chat = await createChat("New Chat");
    await addMessage({
      id: "u1",
      chatId: chat.id,
      role: "user",
      content: "How do I sort a Python list?",
      rawContent: "How do I sort a Python list?",
      position: 0,
      createdAt: Date.now(),
    });
    await addMessage({
      id: "a1",
      chatId: chat.id,
      role: "assistant",
      content: "Use list.sort() or sorted().",
      rawContent: "Use list.sort() or sorted().",
      position: 1,
      createdAt: Date.now(),
    });

    const statusSpy = spyOn(llamaServer, "getServerStatus").mockReturnValue({
      status: "running",
      port: 8080,
      config: null,
    });
    const logSpy = spyOn(logger, "logError").mockImplementation(() => {});
    let fetchStarted: (() => void) | undefined;
    const started = new Promise<void>((resolve) => {
      fetchStarted = resolve;
    });
    const originalFetch = globalThis.fetch;
    globalThis.fetch = asFetch((_input: RequestInfo | URL, init?: RequestInit) => {
      fetchStarted?.();
      return new Promise((_resolve, reject) => {
        const abort = () => reject(new DOMException("The operation was aborted.", "AbortError"));
        if (init?.signal?.aborted) {
          abort();
          return;
        }
        init?.signal?.addEventListener("abort", abort, { once: true });
      });
    });

    try {
      const pending = triggerAutoname(chat.id);
      await started;
      cancelActiveAutoname();
      await pending;
      expect((await getChat(chat.id))?.name).toBe("New Chat");
      expect(logSpy).not.toHaveBeenCalled();
    } finally {
      globalThis.fetch = originalFetch;
      statusSpy.mockRestore();
      logSpy.mockRestore();
    }
  });

  it("cancels autoname on a user send and leaves a tool follow-up alone", async () => {
    const statusSpy = spyOn(llamaServer, "getServerStatus").mockReturnValue({
      status: "idle",
      port: null,
      config: null,
    });
    const cancelSpy = spyOn(autoname, "cancelActiveAutoname").mockImplementation(() => {});
    try {
      await expect(
        proxyCompletion({ chatId: "missing-chat", content: "hello", attachments: [] }),
      ).rejects.toThrow("Llama-server is not running.");
      expect(cancelSpy).toHaveBeenCalledTimes(1);
      cancelSpy.mockClear();
      await expect(
        proxyCompletion({
          chatId: "missing-chat",
          content: "hello",
          attachments: [],
          isToolRecurse: true,
        }),
      ).rejects.toThrow("Llama-server is not running.");
      expect(cancelSpy).not.toHaveBeenCalled();
    } finally {
      cancelSpy.mockRestore();
      statusSpy.mockRestore();
    }
  });

  it("does not overwrite a manual user rename or use raw unclosed thinking prose as the title", async () => {
    const chat = await createChat("New Chat");
    await addMessage({
      id: "u1",
      chatId: chat.id,
      role: "user",
      content: "Explain Rust lifetimes",
      rawContent: "Explain Rust lifetimes",
      position: 0,
      createdAt: Date.now(),
    });
    await addMessage({
      id: "a1",
      chatId: chat.id,
      role: "assistant",
      content: "Lifetimes ensure references remain valid.",
      rawContent: "Lifetimes ensure references remain valid.",
      position: 1,
      createdAt: Date.now(),
    });

    const statusSpy = spyOn(llamaServer, "getServerStatus").mockReturnValue({
      status: "running",
      port: 8080,
      config: null,
    });
    const originalFetch = globalThis.fetch;
    try {
      // Case 1: unclosed thinking block with no visible text leaves chat as "New Chat".
      globalThis.fetch = asFetch(
        async () =>
          new Response(
            JSON.stringify({
              choices: [{ message: { content: "<think>Still thinking about a title..." } }],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
      );
      await triggerAutoname(chat.id);
      expect((await getChat(chat.id))?.name).toBe("New Chat");

      // Case 2: manual rename while fetch is in flight is preserved.
      const { updateChat } = await import("../../src/server/persistence/chatRepo");
      globalThis.fetch = asFetch(async () => {
        await updateChat(chat.id, { name: "My Custom Title" });
        return new Response(
          JSON.stringify({
            choices: [{ message: { content: "Rust Lifetimes Overview" } }],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      });
      await triggerAutoname(chat.id);
      expect((await getChat(chat.id))?.name).toBe("My Custom Title");
    } finally {
      globalThis.fetch = originalFetch;
      statusSpy.mockRestore();
    }
  });

  it("strips active thinkingTagOverride delimiters, skips empty tool-call assistant turns, and serializes concurrent autonames", async () => {
    const chat1 = await createChat("New Chat");
    await addMessage({
      id: "u1-tool",
      chatId: chat1.id,
      role: "user",
      content: "Calculate 2+2",
      rawContent: "Calculate 2+2",
      position: 0,
      createdAt: Date.now(),
    });
    await addMessage({
      id: "a1-empty-tool",
      chatId: chat1.id,
      role: "assistant",
      content: "",
      rawContent: "",
      toolCallsJson: JSON.stringify([
        { id: "c1", type: "function", function: { name: "calculate", arguments: "{}" } },
      ]),
      position: 1,
      createdAt: Date.now(),
    });
    await addMessage({
      id: "a2-real",
      chatId: chat1.id,
      role: "assistant",
      content: "The sum of 2 and 2 is 4.",
      rawContent: "The sum of 2 and 2 is 4.",
      position: 2,
      createdAt: Date.now(),
    });

    const chat2 = await createChat("New Chat");
    await addMessage({
      id: "u2-conc",
      chatId: chat2.id,
      role: "user",
      content: "Explain TypeScript generics",
      rawContent: "Explain TypeScript generics",
      position: 0,
      createdAt: Date.now(),
    });
    await addMessage({
      id: "a2-conc",
      chatId: chat2.id,
      role: "assistant",
      content: "Generics parameterize types.",
      rawContent: "Generics parameterize types.",
      position: 1,
      createdAt: Date.now(),
    });

    const statusSpy = spyOn(llamaServer, "getServerStatus").mockReturnValue({
      status: "running",
      port: 8080,
      config: null,
    });
    const overrideSpy = spyOn(llamaServer, "getActiveThinkingTagOverride").mockReturnValue({
      openTag: "<reason>",
      closeTag: "</reason>",
      enableToken: undefined,
    });

    let activeFetches = 0;
    let maxConcurrentFetches = 0;
    const capturedPrompts: string[] = [];
    const originalFetch = globalThis.fetch;
    globalThis.fetch = asFetch(async (_input: RequestInfo | URL, init?: RequestInit) => {
      activeFetches += 1;
      maxConcurrentFetches = Math.max(maxConcurrentFetches, activeFetches);
      const body = JSON.parse(String(init?.body ?? "{}")) as {
        messages?: Array<{ content?: string }>;
      };
      capturedPrompts.push(body.messages?.[0]?.content ?? "");
      await Bun.sleep(25);
      activeFetches -= 1;
      return new Response(
        JSON.stringify({
          choices: [{ message: { content: "<reason>internal</reason>Simple Math Addition" } }],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    });

    try {
      await Promise.all([triggerAutoname(chat1.id), triggerAutoname(chat2.id)]);
      expect(maxConcurrentFetches).toBe(1);
      expect(capturedPrompts[0]).toContain("<transcript>");
      expect(capturedPrompts[0]).toContain("The sum of 2 and 2 is 4.");
      expect((await getChat(chat1.id))?.name).toBe("Simple Math Addition");
      expect((await getChat(chat2.id))?.name).toBe("Simple Math Addition");
    } finally {
      globalThis.fetch = originalFetch;
      overrideSpy.mockRestore();
      statusSpy.mockRestore();
    }
  });

  it("strips Gemma 4 channel thought prefixes without whitespace and orphaned closing tags", async () => {
    const statusSpy = spyOn(llamaServer, "getServerStatus").mockReturnValue({
      status: "running",
      port: 8080,
      config: null,
    });
    const originalFetch = globalThis.fetch;

    const makeTwoTurnChat = async () => {
      const chat = await createChat("New Chat");
      await addMessage({
        id: Bun.randomUUIDv7(),
        chatId: chat.id,
        role: "user",
        content: "Describe this video clip",
        rawContent: "Describe this video clip",
        position: 0,
        createdAt: Date.now(),
      });
      await addMessage({
        id: Bun.randomUUIDv7(),
        chatId: chat.id,
        role: "assistant",
        content: "The clip shows a mountain trail with birds singing.",
        rawContent: "The clip shows a mountain trail with birds singing.",
        position: 1,
        createdAt: Date.now(),
      });
      return chat;
    };

    try {
      // Unclosed Gemma thought channel with immediate uppercase/punctuation/lowercase stays "New Chat".
      for (const rawOutput of [
        "<|channel>thoughtThe user wants a concise title",
        "<|channel>thought: summarize the clip",
        "<|channel>thoughtthinking about the clip",
      ]) {
        const chat = await makeTwoTurnChat();
        globalThis.fetch = asFetch(
          async () =>
            new Response(JSON.stringify({ choices: [{ message: { content: rawOutput } }] }), {
              status: 200,
              headers: { "Content-Type": "application/json" },
            }),
        );
        await triggerAutoname(chat.id);
        expect((await getChat(chat.id))?.name).toBe("New Chat");
      }

      // Closed Gemma channel without whitespace and orphaned close tags still extract the title.
      for (const [rawOutput, expectedTitle] of [
        [
          "<|channel>thought: analyze video<channel|>\nMountain Trail Clip\nExtra line",
          "Mountain Trail Clip",
        ],
        [
          "<|channel>thoughtThe user wants a title<channel|>Video Audio Description",
          "Video Audio Description",
        ],
        ["<channel|>\nBirds on Trail", "Birds on Trail"],
        ["</think>\n\nTrail Video Summary", "Trail Video Summary"],
      ] as const) {
        const chat = await makeTwoTurnChat();
        globalThis.fetch = asFetch(
          async () =>
            new Response(JSON.stringify({ choices: [{ message: { content: rawOutput } }] }), {
              status: 200,
              headers: { "Content-Type": "application/json" },
            }),
        );
        await triggerAutoname(chat.id);
        expect((await getChat(chat.id))?.name).toBe(expectedTitle);
      }
    } finally {
      globalThis.fetch = originalFetch;
      statusSpy.mockRestore();
    }
  });

  it("manual autoname regenerates an existing custom title immediately, broadcasts, and preserves concurrent manual edits", async () => {
    // Keep the automatic startup delay very high to prove manual mode bypasses it.
    __setAutonameStartDelayMs(5_000);
    const chat = await createChat("Old Custom Title");
    await addMessage({
      id: "m-u1",
      chatId: chat.id,
      role: "user",
      content: "Explain SQLite WAL mode",
      rawContent: "Explain SQLite WAL mode",
      position: 0,
      createdAt: Date.now(),
    });
    await addMessage({
      id: "m-a1",
      chatId: chat.id,
      role: "assistant",
      content: "WAL allows concurrent readers with one writer.",
      rawContent: "WAL allows concurrent readers with one writer.",
      position: 1,
      createdAt: Date.now(),
    });

    const statusSpy = spyOn(llamaServer, "getServerStatus").mockReturnValue({
      status: "running",
      port: 8080,
      config: null,
    });
    const broadcastSpy = spyOn(wsHub, "broadcast").mockImplementation(() => {});
    const originalFetch = globalThis.fetch;

    try {
      globalThis.fetch = asFetch(
        async () =>
          new Response(
            JSON.stringify({
              choices: [{ message: { content: "SQLite WAL Mode Overview" } }],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
      );

      const startedAt = Date.now();
      const title = await triggerAutoname(chat.id, { manual: true });
      expect(Date.now() - startedAt).toBeLessThan(1_000);
      expect(title).toBe("SQLite WAL Mode Overview");
      expect((await getChat(chat.id))?.name).toBe("SQLite WAL Mode Overview");
      expect(broadcastSpy).toHaveBeenCalledWith({
        type: "autoname_result",
        chatId: chat.id,
        name: "SQLite WAL Mode Overview",
      });

      // Concurrent user rename while manual autoname is in flight must not be clobbered.
      broadcastSpy.mockClear();
      globalThis.fetch = asFetch(async () => {
        await updateChat(chat.id, { name: "User Renamed Midflight" });
        return new Response(
          JSON.stringify({
            choices: [{ message: { content: "Stale Model Title" } }],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      });
      const concurrentResult = await triggerAutoname(chat.id, { manual: true });
      expect(concurrentResult).toBeNull();
      expect((await getChat(chat.id))?.name).toBe("User Renamed Midflight");
      expect(broadcastSpy).not.toHaveBeenCalled();
    } finally {
      globalThis.fetch = originalFetch;
      broadcastSpy.mockRestore();
      statusSpy.mockRestore();
    }
  });

  it("manual autoname rejects missing chats, empty chats, busy or idle server, unusable output, and model errors with typed status codes", async () => {
    const expectAutonameError = async (
      promise: Promise<unknown>,
      statusCode: number,
      pattern: RegExp,
    ) => {
      try {
        await promise;
        throw new Error(`Expected AutonameError(${statusCode}) but promise resolved`);
      } catch (err) {
        expect(err).toBeInstanceOf(AutonameError);
        const autoErr = err as AutonameError;
        expect(autoErr.statusCode).toBe(statusCode);
        expect(autoErr.message).toMatch(pattern);
      }
    };

    // 404: missing chat
    await expectAutonameError(
      triggerAutoname("does-not-exist", { manual: true }),
      404,
      /not found/i,
    );

    // 400: chat without user + non-empty assistant exchange
    const emptyChat = await createChat("Empty Chat");
    await expectAutonameError(
      triggerAutoname(emptyChat.id, { manual: true }),
      400,
      /receive a reply/i,
    );
    await addMessage({
      id: "only-user",
      chatId: emptyChat.id,
      role: "user",
      content: "Hello",
      rawContent: "Hello",
      position: 0,
      createdAt: Date.now(),
    });
    await addMessage({
      id: "empty-asst",
      chatId: emptyChat.id,
      role: "assistant",
      content: "   ",
      rawContent: "   ",
      position: 1,
      createdAt: Date.now(),
    });
    await expectAutonameError(
      triggerAutoname(emptyChat.id, { manual: true }),
      400,
      /receive a reply/i,
    );

    // Add a real assistant reply so remaining checks pass message validation.
    await addMessage({
      id: "real-asst",
      chatId: emptyChat.id,
      role: "assistant",
      content: "Hi there!",
      rawContent: "Hi there!",
      position: 2,
      createdAt: Date.now(),
    });

    const statusSpy = spyOn(llamaServer, "getServerStatus").mockReturnValue({
      status: "idle",
      port: null,
      config: null,
    });
    const logSpy = spyOn(logger, "logError").mockImplementation(() => {});
    const originalFetch = globalThis.fetch;

    try {
      // 409: server not running
      await expectAutonameError(
        triggerAutoname(emptyChat.id, { manual: true }),
        409,
        /load a model/i,
      );

      // 409: active generation running
      statusSpy.mockReturnValue({ status: "running", port: 8080, config: null });
      getActiveGenerations().set("gen-busy", {
        chatId: emptyChat.id,
        controller: new AbortController(),
        messageId: "msg-busy",
        startedAt: Date.now(),
      });
      await expectAutonameError(
        triggerAutoname(emptyChat.id, { manual: true }),
        409,
        /current response to finish/i,
      );
      getActiveGenerations().clear();

      // 409: already in progress for the same chat
      let releaseFetch!: () => void;
      const blockingFetch = new Promise<void>((resolve) => {
        releaseFetch = resolve;
      });
      let fetchEntered!: () => void;
      const enteredPromise = new Promise<void>((resolve) => {
        fetchEntered = resolve;
      });
      globalThis.fetch = asFetch(async () => {
        fetchEntered();
        await blockingFetch;
        return new Response(
          JSON.stringify({ choices: [{ message: { content: "Greeting Exchange" } }] }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      });
      const firstRun = triggerAutoname(emptyChat.id, { manual: true });
      await enteredPromise;
      await expectAutonameError(
        triggerAutoname(emptyChat.id, { manual: true }),
        409,
        /already in progress/i,
      );
      releaseFetch();
      expect(await firstRun).toBe("Greeting Exchange");

      // 422: model emitted only an unclosed thinking block
      globalThis.fetch = asFetch(
        async () =>
          new Response(
            JSON.stringify({ choices: [{ message: { content: "<think>still deciding..." } }] }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
      );
      await expectAutonameError(
        triggerAutoname(emptyChat.id, { manual: true }),
        422,
        /usable title/i,
      );

      // 502: model server returned HTTP 500
      globalThis.fetch = asFetch(async () => new Response("internal error", { status: 500 }));
      await expectAutonameError(
        triggerAutoname(emptyChat.id, { manual: true }),
        502,
        /returned 500/i,
      );
    } finally {
      getActiveGenerations().clear();
      globalThis.fetch = originalFetch;
      logSpy.mockRestore();
      statusSpy.mockRestore();
    }
  });
});
