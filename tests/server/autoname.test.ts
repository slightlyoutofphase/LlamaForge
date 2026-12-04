/**
 * @packageDocumentation
 * Tests for automatic chat naming behavior.
 */

import { afterEach, beforeEach, describe, expect, it, spyOn } from "bun:test";
import * as autoname from "../../src/server/autoname";
import {
  __setAutonameStartDelayMs,
  cancelActiveAutoname,
  cleanAutonameTitle,
  triggerAutoname,
} from "../../src/server/autoname";
import { getActiveGenerations } from "../../src/server/generationRegistry";
import * as llamaServer from "../../src/server/llamaServer";
import * as logger from "../../src/server/logger";
import { addMessage, createChat, getChat } from "../../src/server/persistence/chatRepo";
import { initDb, resetDb } from "../../src/server/persistence/db";
import { proxyCompletion } from "../../src/server/streamProxy";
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
    // If we call triggerAutoname with a nonexistent ID, it should gracefully return without throwing
    await expect(triggerAutoname("nonexistent_id")).resolves.toBeUndefined();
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
});
