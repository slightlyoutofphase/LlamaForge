/**
 * @packageDocumentation
 * Tests for conversation context occupancy accounting.
 */

import { afterEach, beforeEach, describe, expect, it, spyOn } from "bun:test";
import { __resetContextUsageCache, getChatContextUsage } from "../../src/server/contextUsage";
import * as llamaServer from "../../src/server/llamaServer";
import * as overflow from "../../src/server/overflow";
import { addMessage, createChat } from "../../src/server/persistence/chatRepo";
import { initDb, resetDb } from "../../src/server/persistence/db";
import { testLoadConfig } from "../fixtures";

describe("contextUsage", () => {
  beforeEach(async () => {
    __resetContextUsageCache();
    await initDb(":memory:");
  });

  afterEach(() => {
    resetDb();
  });

  it("returns zero tokens for an empty chat", async () => {
    const chat = await createChat("Empty");
    const usage = await getChatContextUsage(chat.id);
    expect(usage).not.toBeNull();
    expect(usage?.usedTokens).toBe(0);
    expect(usage?.contextSize).toBeNull();
  });

  it("reports zero occupancy before any completion and returns persisted metrics occupancy per chat", async () => {
    const first = await createChat("First");
    const second = await createChat("Second");

    await addMessage({
      id: "m1",
      chatId: first.id,
      role: "user",
      content: "hello from first conversation",
      rawContent: "hello from first conversation",
      position: 0,
      createdAt: Date.now(),
    });
    await addMessage({
      id: "m1-reply",
      chatId: first.id,
      role: "assistant",
      content: "hi there",
      rawContent: "hi there",
      position: 1,
      createdAt: Date.now(),
      metrics: {
        predictedTokens: 42,
        tokensPerSecond: 35,
        promptTokens: 1200,
        promptTokensPerSecond: 180,
        cachedPromptTokens: 200,
        evaluatedPromptTokens: 1200,
      },
    });
    await addMessage({
      id: "m2",
      chatId: second.id,
      role: "user",
      content: "no reply yet",
      rawContent: "no reply yet",
      position: 0,
      createdAt: Date.now(),
    });

    const firstUsage = await getChatContextUsage(first.id);
    const secondUsage = await getChatContextUsage(second.id);
    // evaluatedPromptTokens (1200, already including 200 cached) + predictedTokens (42) = 1242
    expect(firstUsage?.usedTokens).toBe(1242);
    expect(secondUsage?.usedTokens).toBe(0);
    expect(await getChatContextUsage("missing")).toBeNull();
  });

  it("includes the running model contextSize alongside persisted occupancy", async () => {
    const statusSpy = spyOn(llamaServer, "getServerStatus").mockReturnValue({
      status: "running",
      port: 8080,
      config: testLoadConfig("/models/test.gguf", { contextSize: 32768 }),
    });
    try {
      const chat = await createChat("Running Context");
      await addMessage({
        id: "r1",
        chatId: chat.id,
        role: "assistant",
        content: "done",
        rawContent: "done",
        position: 0,
        createdAt: 1,
        metrics: {
          predictedTokens: 100,
          tokensPerSecond: 40,
          promptTokens: 8000,
          promptTokensPerSecond: 200,
          cachedPromptTokens: 0,
          evaluatedPromptTokens: 8000,
        },
      });
      const usage = await getChatContextUsage(chat.id);
      expect(usage).toEqual({ usedTokens: 8100, contextSize: 32768 });
    } finally {
      statusSpy.mockRestore();
    }
  });

  it("reuses a context-usage result until the transcript changes", async () => {
    const chat = await createChat("Cached usage");
    await addMessage({
      id: "usage-1",
      chatId: chat.id,
      role: "user",
      content: "hello",
      rawContent: "hello",
      position: 0,
      createdAt: 1,
    });
    const tokenSpy = spyOn(overflow, "getTokens");
    const first = await getChatContextUsage(chat.id);
    const second = await getChatContextUsage(chat.id);
    expect(second).toEqual(first);
    expect(tokenSpy).not.toHaveBeenCalled();

    await addMessage({
      id: "usage-2",
      chatId: chat.id,
      role: "assistant",
      content: "more",
      rawContent: "more",
      position: 1,
      createdAt: 2,
      metrics: {
        predictedTokens: 4,
        tokensPerSecond: 1,
        promptTokens: 10,
        promptTokensPerSecond: 1,
        cachedPromptTokens: 0,
        evaluatedPromptTokens: 20,
      },
    });
    const third = await getChatContextUsage(chat.id);
    expect(third?.usedTokens).toBe(24);
    expect(tokenSpy).not.toHaveBeenCalled();
    tokenSpy.mockRestore();
  });

  it("invalidates cached occupancy when messages are edited or deleted", async () => {
    const { recordChatOccupancy } = await import("../../src/server/contextUsage");
    const { deleteMessageAndSubsequent, updateMessage } =
      await import("../../src/server/persistence/chatRepo");
    const chat = await createChat("Invalidation");
    await addMessage({
      id: "inv-1",
      chatId: chat.id,
      role: "user",
      content: "hi",
      rawContent: "hi",
      position: 0,
      createdAt: 1,
    });
    recordChatOccupancy(chat.id, 1234);
    expect((await getChatContextUsage(chat.id))?.usedTokens).toBe(1234);

    await updateMessage("inv-1", "edited", "edited", undefined, chat.id);
    expect((await getChatContextUsage(chat.id))?.usedTokens).toBe(0);

    recordChatOccupancy(chat.id, 999);
    expect((await getChatContextUsage(chat.id))?.usedTokens).toBe(999);

    await deleteMessageAndSubsequent(chat.id, "inv-1");
    expect((await getChatContextUsage(chat.id))?.usedTokens).toBe(0);
  });

  it("ignores non-positive occupancy values so missing timings do not clobber cached occupancy", async () => {
    const { recordChatOccupancy } = await import("../../src/server/contextUsage");
    const chat = await createChat("Zero Occupancy Guard");
    recordChatOccupancy(chat.id, 777);
    expect((await getChatContextUsage(chat.id))?.usedTokens).toBe(777);

    recordChatOccupancy(chat.id, 0);
    recordChatOccupancy(chat.id, -5);
    expect((await getChatContextUsage(chat.id))?.usedTokens).toBe(777);
  });
});
