/**
 * @packageDocumentation
 * Tests for disk-backed llama-server slot 0 KV prompt cache persistence,
 * fingerprinting, restore/save lifecycle, stale file cleanup, and LRU eviction.
 */

import { afterEach, beforeEach, describe, expect, it, mock } from "bun:test";
import fs from "node:fs/promises";
import path from "node:path";
import { initDb, resetDb } from "../../src/server/persistence/db";
import {
  buildSlotCacheFilename,
  computeSlotCacheFingerprint,
  deleteSlotCacheForChat,
  ensureSlotRestoredForChat,
  evictOldSlotCacheFiles,
  getSlotCacheDir,
  MIN_SLOT_CACHE_TOKENS,
  resetActiveSlotState,
  saveSlotCacheForChat,
  scheduleSlotCacheSaveForChat,
} from "../../src/server/slotCache";
import { createDefaultLoadConfig } from "../../src/shared/defaults";
import { asFetch } from "../fixtures";

describe("slotCache", () => {
  const originalFetch = globalThis.fetch;

  beforeEach(async () => {
    await initDb(":memory:");
    resetActiveSlotState();
    await fs.rm(getSlotCacheDir(), { recursive: true, force: true }).catch(() => {});
  });

  afterEach(async () => {
    globalThis.fetch = originalFetch;
    resetActiveSlotState();
    await fs.rm(getSlotCacheDir(), { recursive: true, force: true }).catch(() => {});
    resetDb();
  });

  it("produces distinct fingerprints when model, KV layout, projector, or LoRA scales change", () => {
    const base = {
      ...createDefaultLoadConfig("/models/gemma4-12b.gguf"),
      contextSize: 8192,
      kvCacheTypeK: "q8_0" as const,
      kvCacheTypeV: "q8_0" as const,
    };
    const fpBase = computeSlotCacheFingerprint(base);
    expect(fpBase).toHaveLength(16);
    expect(computeSlotCacheFingerprint({ ...base })).toBe(fpBase);
    expect(computeSlotCacheFingerprint({ ...base, contextSize: 16384 })).not.toBe(fpBase);
    expect(computeSlotCacheFingerprint({ ...base, kvCacheTypeK: "f16" })).not.toBe(fpBase);
    expect(
      computeSlotCacheFingerprint({
        ...base,
        mmProjPath: "/models/mmproj.gguf",
        loadMmproj: true,
      }),
    ).not.toBe(fpBase);
    expect(
      computeSlotCacheFingerprint({
        ...base,
        mmProjPath: "/models/mmproj.gguf",
        loadMmproj: false,
      }),
    ).toBe(fpBase);
    expect(
      computeSlotCacheFingerprint({
        ...base,
        loraAdapters: [{ path: "/models/rp.gguf", scale: 0.8, enabled: true }],
      }),
    ).not.toBe(fpBase);
  });

  it("sanitizes chat IDs into strict basenames without traversal characters", () => {
    const name = buildSlotCacheFilename("../../etc/passwd:evil", "0123456789abcdef");
    expect(name).not.toContain("/");
    expect(name).not.toContain("\\");
    expect(name).not.toContain("..");
    expect(name).not.toContain(":");
    expect(name.startsWith("slot-")).toBe(true);
    expect(name.endsWith(".bin")).toBe(true);
  });

  it("skips save below token threshold and when disabled by default, and saves/restores when opted in", async () => {
    const defaultConfig = {
      ...createDefaultLoadConfig("/models/gemma4.gguf"),
      contextSize: 8192,
    };
    const config = {
      ...defaultConfig,
      slotCacheEnabled: true,
    };
    const fp = computeSlotCacheFingerprint(config);
    const filename = buildSlotCacheFilename("chat-alpha", fp);
    const calls: Array<{ url: string; body: unknown }> = [];

    globalThis.fetch = asFetch(
      mock(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url =
          typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
        const body = init?.body ? JSON.parse(String(init.body)) : null;
        calls.push({ url, body });
        if (url.includes("action=save")) {
          await fs.mkdir(getSlotCacheDir(), { recursive: true });
          await Bun.write(path.join(getSlotCacheDir(), filename), "kv-bytes");
          return new Response(JSON.stringify({ id_slot: 0, filename, n_saved: 1024 }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        }
        if (url.includes("action=restore")) {
          return new Response(JSON.stringify({ id_slot: 0, filename, n_restored: 1024 }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        }
        return new Response("not found", { status: 404 });
      }),
    );

    // Default config (slotCacheEnabled: false) and omitted flag -> skipped.
    expect(
      await saveSlotCacheForChat({
        chatId: "chat-alpha",
        port: 12000,
        serverConfig: defaultConfig,
        totalTokens: 2048,
      }),
    ).toBe(false);
    const { slotCacheEnabled: _omitted, ...omittedConfig } = config;
    expect(
      await saveSlotCacheForChat({
        chatId: "chat-alpha",
        port: 12000,
        serverConfig: omittedConfig,
        totalTokens: 2048,
      }),
    ).toBe(false);
    expect(calls).toHaveLength(0);

    // Below threshold -> skipped.
    expect(
      await saveSlotCacheForChat({
        chatId: "chat-alpha",
        port: 12000,
        serverConfig: config,
        totalTokens: MIN_SLOT_CACHE_TOKENS - 1,
      }),
    ).toBe(false);
    expect(calls).toHaveLength(0);

    // Above threshold -> saves slot 0.
    expect(
      await saveSlotCacheForChat({
        chatId: "chat-alpha",
        port: 12000,
        serverConfig: config,
        totalTokens: 1024,
      }),
    ).toBe(true);
    expect(calls).toHaveLength(1);
    expect(calls[0]?.url).toBe("http://127.0.0.1:12000/slots/0?action=save");
    expect(calls[0]?.body).toEqual({ filename });

    // Same chat already resident in slot 0 -> restore is skipped.
    expect(
      await ensureSlotRestoredForChat({
        chatId: "chat-alpha",
        port: 12000,
        serverConfig: config,
      }),
    ).toBe(false);
    expect(calls).toHaveLength(1);

    // After model reload (resetActiveSlotState), returning to chat-alpha restores from disk.
    resetActiveSlotState();
    expect(
      await ensureSlotRestoredForChat({
        chatId: "chat-alpha",
        port: 12001,
        serverConfig: config,
      }),
    ).toBe(true);
    expect(calls).toHaveLength(2);
    expect(calls[1]?.url).toBe("http://127.0.0.1:12001/slots/0?action=restore");
    expect(calls[1]?.body).toEqual({ filename });
  });

  it("removes rejected corrupt slot cache files gracefully without failing", async () => {
    const config = { ...createDefaultLoadConfig("/models/gemma4.gguf"), slotCacheEnabled: true };
    const fp = computeSlotCacheFingerprint(config);
    const filename = buildSlotCacheFilename("chat-bad", fp);
    const fullPath = path.join(getSlotCacheDir(), filename);
    await fs.mkdir(getSlotCacheDir(), { recursive: true });
    await Bun.write(fullPath, "corrupt-bytes");

    globalThis.fetch = asFetch(
      mock(async () => new Response("incompatible slot cache", { status: 400 })),
    );

    const restored = await ensureSlotRestoredForChat({
      chatId: "chat-bad",
      port: 12000,
      serverConfig: config,
    });
    expect(restored).toBe(false);
    expect(await Bun.file(fullPath).exists()).toBe(false);
  });

  it("evicts oldest slot cache files when exceeding file count or byte limits and deletes per chat", async () => {
    const cacheDir = getSlotCacheDir();
    await fs.mkdir(cacheDir, { recursive: true });

    const files = ["slot-c1-aaaa.bin", "slot-c2-bbbb.bin", "slot-c3-cccc.bin"];
    for (let i = 0; i < files.length; i++) {
      const name = files[i] as string;
      const fp = path.join(cacheDir, name);
      await Bun.write(fp, "x".repeat(100));
      const ts = new Date(Date.now() - (files.length - i) * 60_000);
      await fs.utimes(fp, ts, ts);
    }

    const evicted = await evictOldSlotCacheFiles("slot-c3-cccc.bin", 2, 10_000);
    expect(evicted).toBe(1);
    expect(await Bun.file(path.join(cacheDir, "slot-c1-aaaa.bin")).exists()).toBe(false);
    expect(await Bun.file(path.join(cacheDir, "slot-c2-bbbb.bin")).exists()).toBe(true);
    expect(await Bun.file(path.join(cacheDir, "slot-c3-cccc.bin")).exists()).toBe(true);

    await deleteSlotCacheForChat("c2");
    expect(await Bun.file(path.join(cacheDir, "slot-c2-bbbb.bin")).exists()).toBe(false);
    expect(await Bun.file(path.join(cacheDir, "slot-c3-cccc.bin")).exists()).toBe(true);
  });

  it("cancels debounced saves on same-chat follow-ups and flushes them when switching chats", async () => {
    const config = { ...createDefaultLoadConfig("/models/gemma4.gguf"), slotCacheEnabled: true };
    const savedBodies: Array<{ filename?: string }> = [];

    globalThis.fetch = asFetch(
      mock(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url =
          typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
        if (url.includes("action=save")) {
          const parsed = init?.body ? (JSON.parse(String(init.body)) as { filename?: string }) : {};
          savedBodies.push(parsed);
          return new Response(JSON.stringify({ id_slot: 0, n_saved: 512 }), { status: 200 });
        }
        return new Response(JSON.stringify({ id_slot: 0 }), { status: 200 });
      }),
    );

    // First turn in chat-a schedules a debounced save; immediate follow-up in chat-a cancels it.
    scheduleSlotCacheSaveForChat(
      { chatId: "chat-a", port: 12000, serverConfig: config, totalTokens: 512 },
      5_000,
    );
    await ensureSlotRestoredForChat({ chatId: "chat-a", port: 12000, serverConfig: config });
    expect(savedBodies).toHaveLength(0);

    // Scheduling a save for chat-a then switching to chat-b flushes chat-a's save immediately.
    scheduleSlotCacheSaveForChat(
      { chatId: "chat-a", port: 12000, serverConfig: config, totalTokens: 1024 },
      5_000,
    );
    await ensureSlotRestoredForChat({ chatId: "chat-b", port: 12000, serverConfig: config });
    expect(savedBodies).toHaveLength(1);
    expect(savedBodies[0]?.filename).toBe(
      buildSlotCacheFilename("chat-a", computeSlotCacheFingerprint(config)),
    );
  });
});
