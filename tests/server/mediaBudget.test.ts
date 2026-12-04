/**
 * @packageDocumentation
 * Tests for exact multimodal token counting via `/v1/chat/completions/input_tokens`,
 * per-attachment SQLite caching (`vir_budget` / `vir_key`), cache key invalidation,
 * legacy 404 fallback, and stale-budget zeroing on unsent attachments.
 */

import { afterEach, beforeEach, describe, expect, it, mock } from "bun:test";
import fs from "node:fs/promises";
import path from "node:path";
import type { ChatMessage } from "@shared/types";
import {
  assignOutgoingVirBudgets,
  countChatInputTokens,
  MediaBudgetError,
  type MediaBudgetFactors,
  resetMediaBaselineCache,
  sumMessageVirBudget,
  virBudgetCacheKey,
} from "../../src/server/mediaBudget";
import { addMessage, createChat } from "../../src/server/persistence/chatRepo";
import { getAppDataDir, getDb, initDb, resetDb } from "../../src/server/persistence/db";
import { asFetch } from "../fixtures";

const originalFetch = globalThis.fetch;

function makeBaseFactors(overrides: Partial<MediaBudgetFactors> = {}): MediaBudgetFactors {
  return {
    port: 8080,
    modelPath: "/models/model.gguf",
    modelMtime: 1_700_000_000_000,
    mmprojPath: "/models/mmproj.gguf",
    mmprojMtime: 1_700_000_001_000,
    imageMinTokens: 70,
    imageMaxTokens: 560,
    videoFps: 1,
    architecture: "qwen35",
    hasVisionEncoder: true,
    hasAudioEncoder: true,
    includeVideoAudio: true,
    ...overrides,
  };
}

describe("mediaBudget", () => {
  const createdDirs: string[] = [];

  beforeEach(async () => {
    resetMediaBaselineCache();
    await initDb(":memory:");
  });

  afterEach(async () => {
    globalThis.fetch = originalFetch;
    resetMediaBaselineCache();
    resetDb();
    while (createdDirs.length > 0) {
      const dir = createdDirs.pop();
      if (dir) {
        await fs.rm(dir, { recursive: true, force: true });
      }
    }
  });

  async function writeAttachmentFixture(
    chatId: string,
    messageId: string,
    fileName: string,
    bytes: Uint8Array = new Uint8Array([1, 2, 3, 4]),
  ): Promise<string> {
    const relPath = `attachments/${chatId}/${messageId}/${fileName}`;
    const absPath = path.join(getAppDataDir(), relPath);
    const chatDir = path.join(getAppDataDir(), "attachments", chatId);
    createdDirs.push(chatDir);
    await fs.mkdir(path.dirname(absPath), { recursive: true });
    await Bun.write(absPath, bytes);
    return relPath;
  }

  it("countChatInputTokens returns exact tokens, handles 404/405/501 fallback, and rejects bad responses", async () => {
    globalThis.fetch = asFetch(
      async () =>
        new Response(JSON.stringify({ object: "response.input_tokens", input_tokens: 12696 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
    );
    const ok = await countChatInputTokens({
      port: 8080,
      messages: [{ role: "user", content: "hello" }],
    });
    expect(ok).toEqual({ supported: true, tokens: 12696 });

    for (const status of [404, 405, 501]) {
      globalThis.fetch = asFetch(async () => new Response("Not Found", { status }));
      const unsupported = await countChatInputTokens({
        port: 8080,
        messages: [{ role: "user", content: "hello" }],
      });
      expect(unsupported).toEqual({ supported: false });
    }

    globalThis.fetch = asFetch(async () => new Response("Internal Error", { status: 500 }));
    await expect(
      countChatInputTokens({ port: 8080, messages: [{ role: "user", content: "hello" }] }),
    ).rejects.toBeInstanceOf(MediaBudgetError);

    globalThis.fetch = asFetch(
      async () =>
        new Response(JSON.stringify({ object: "response.input_tokens", input_tokens: "bad" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
    );
    await expect(
      countChatInputTokens({ port: 8080, messages: [{ role: "user", content: "hello" }] }),
    ).rejects.toBeInstanceOf(MediaBudgetError);

    await expect(
      countChatInputTokens({ port: 0, messages: [{ role: "user", content: "hello" }] }),
    ).rejects.toBeInstanceOf(MediaBudgetError);
  });

  it("zeroes stale virBudget on unsent attachments and disabled extracted video audio", async () => {
    const fetchSpy = mock();
    globalThis.fetch = asFetch(fetchSpy);

    const messages: ChatMessage[] = [
      {
        id: "m1",
        chatId: "c1",
        role: "user",
        content: "check",
        rawContent: "check",
        position: 1,
        createdAt: Date.now(),
        attachments: [
          {
            id: "img1",
            messageId: "m1",
            mimeType: "image/png",
            filePath: "attachments/c1/m1/pic.png",
            fileName: "pic.png",
            createdAt: Date.now(),
            virBudget: 560,
          },
          {
            id: "aud1",
            messageId: "m1",
            mimeType: "audio/wav",
            filePath: "attachments/c1/m1/clip.extracted-audio.wav",
            fileName: "clip.extracted-audio.wav",
            createdAt: Date.now(),
            virBudget: 400,
          },
        ],
      },
    ];

    await assignOutgoingVirBudgets(
      messages,
      makeBaseFactors({
        hasVisionEncoder: false,
        hasAudioEncoder: true,
        includeVideoAudio: false,
      }),
    );

    const firstMessage = messages[0];
    expect(firstMessage?.attachments?.[0]?.virBudget).toBe(0);
    expect(firstMessage?.attachments?.[1]?.virBudget).toBe(0);
    if (!firstMessage) throw new Error("expected first message");
    expect(sumMessageVirBudget(firstMessage)).toBe(0);
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("measures uncached attachments via input_tokens, persists in SQLite, reuses cache, and re-measures when load settings change", async () => {
    const chat = await createChat("Media Cache Chat");
    const relImg = await writeAttachmentFixture(chat.id, "msg-img", "frame.png");
    await addMessage({
      id: "msg-img",
      chatId: chat.id,
      role: "user",
      content: "describe this",
      rawContent: "describe this",
      position: 0,
      createdAt: Date.now(),
    });
    getDb()
      .prepare(
        "INSERT INTO attachments (id, message_id, mime_type, file_path, file_name, created_at) VALUES (?, ?, ?, ?, ?, ?)",
      )
      .run("att-img-1", "msg-img", "image/png", relImg, "frame.png", Date.now());

    let imageDelta = 623;
    const fetchMock = mock().mockImplementation(
      async (_input: RequestInfo | URL, init?: RequestInit) => {
        const body = JSON.parse(String(init?.body ?? "{}")) as {
          messages?: Array<{ content?: Array<{ type?: string }> }>;
        };
        const parts = body.messages?.[0]?.content ?? [];
        const hasImage = parts.some((part) => part.type === "image_url");
        const tokens = hasImage ? 16 + imageDelta : 16;
        return new Response(
          JSON.stringify({ object: "response.input_tokens", input_tokens: tokens }),
          {
            status: 200,
            headers: { "Content-Type": "application/json" },
          },
        );
      },
    );
    globalThis.fetch = asFetch(fetchMock);

    const makeMessages = (): ChatMessage[] => [
      {
        id: "msg-img",
        chatId: chat.id,
        role: "user",
        content: "describe this",
        rawContent: "describe this",
        position: 0,
        createdAt: Date.now(),
        attachments: [
          {
            id: "att-img-1",
            messageId: "msg-img",
            mimeType: "image/png",
            filePath: relImg,
            fileName: "frame.png",
            createdAt: Date.now(),
          },
        ],
      },
    ];

    const factors = makeBaseFactors();
    const firstBatch = makeMessages();
    await assignOutgoingVirBudgets(firstBatch, factors);
    expect(firstBatch[0]?.attachments?.[0]?.virBudget).toBe(623);
    // 1 baseline call + 1 media call.
    expect(fetchMock).toHaveBeenCalledTimes(2);

    const cachedRow = getDb()
      .query<{ vir_budget: number | null; vir_key: string | null }, [string]>(
        "SELECT vir_budget, vir_key FROM attachments WHERE id = ?",
      )
      .get("att-img-1");
    expect(cachedRow?.vir_budget).toBe(623);
    expect(cachedRow?.vir_key).toBe(virBudgetCacheKey(factors));

    // Second send with identical factors hits SQLite cache without calling llama-server.
    const secondBatch = makeMessages();
    await assignOutgoingVirBudgets(secondBatch, factors);
    expect(secondBatch[0]?.attachments?.[0]?.virBudget).toBe(623);
    expect(fetchMock).toHaveBeenCalledTimes(2);

    // Changing imageMaxTokens invalidates vir_key and re-measures via input_tokens (reusing baseline).
    imageDelta = 1120;
    const thirdBatch = makeMessages();
    await assignOutgoingVirBudgets(thirdBatch, makeBaseFactors({ imageMaxTokens: 1120 }));
    expect(thirdBatch[0]?.attachments?.[0]?.virBudget).toBe(1120);
    expect(fetchMock).toHaveBeenCalledTimes(3);
  });

  it("falls back conservatively when an older llama-server returns 404 for input_tokens", async () => {
    const chat = await createChat("Legacy Fallback Chat");
    const relVid = await writeAttachmentFixture(chat.id, "msg-vid", "clip.mp4");
    globalThis.fetch = asFetch(async () => new Response("Not Found", { status: 404 }));

    const messages: ChatMessage[] = [
      {
        id: "msg-vid",
        chatId: chat.id,
        role: "user",
        content: "watch",
        rawContent: "watch",
        position: 0,
        createdAt: Date.now(),
        attachments: [
          {
            id: "att-vid-1",
            messageId: "msg-vid",
            mimeType: "video/mp4",
            filePath: relVid,
            fileName: "clip.mp4",
            createdAt: Date.now(),
          },
        ],
      },
    ];

    await assignOutgoingVirBudgets(messages, makeBaseFactors({ imageMaxTokens: 560 }));
    expect(messages[0]?.attachments?.[0]?.virBudget).toBe(560 * 4);
  });

  it("includes version, model, projector, media flags, and architecture in virBudgetCacheKey", () => {
    const base = virBudgetCacheKey(makeBaseFactors());
    expect(base.startsWith("input_tokens_v1\0")).toBe(true);
    expect(virBudgetCacheKey(makeBaseFactors({ modelPath: "/models/other.gguf" }))).not.toBe(base);
    expect(virBudgetCacheKey(makeBaseFactors({ modelMtime: 999 }))).not.toBe(base);
    expect(virBudgetCacheKey(makeBaseFactors({ mmprojPath: "/models/other-mm.gguf" }))).not.toBe(
      base,
    );
    expect(virBudgetCacheKey(makeBaseFactors({ mmprojMtime: 999 }))).not.toBe(base);
    expect(virBudgetCacheKey(makeBaseFactors({ imageMinTokens: 140 }))).not.toBe(base);
    expect(virBudgetCacheKey(makeBaseFactors({ imageMaxTokens: 1120 }))).not.toBe(base);
    expect(virBudgetCacheKey(makeBaseFactors({ videoFps: 2 }))).not.toBe(base);
    expect(virBudgetCacheKey(makeBaseFactors({ architecture: "lfm3" }))).not.toBe(base);
  });
});
