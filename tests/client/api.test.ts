/**
 * @packageDocumentation
 * Regression tests for REST API client wrappers: path parameter encoding,
 * AbortSignal forwarding, and server error message preservation.
 */

import { afterEach, describe, expect, it, mock } from "bun:test";
import * as api from "../../src/client/api";
import { asFetch } from "../fixtures";

const nativeFetch = globalThis.fetch;

describe("client API wrappers", () => {
  afterEach(() => {
    globalThis.fetch = nativeFetch;
  });

  it("percent-encodes path parameters across chat, message, and preset endpoints", async () => {
    const requestedUrls: string[] = [];
    globalThis.fetch = asFetch(
      mock(async (input: RequestInfo | URL) => {
        requestedUrls.push(typeof input === "string" ? input : input.toString());
        return new Response(JSON.stringify({ id: "ok", messageId: "m1" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }),
    );

    await api.updateChat("chat/a?b#c", { name: "x" });
    await api.updateMessage("chat/1", "msg/2#3", "body");
    await api.deleteChat("chat/a?b");
    await api.branchChat("chat/a", "m1");
    await api.regenerateChat("chat/a");
    await api.continueChat("chat/a");
    await api.autonameChat("chat/a");
    await api.updateLoadPreset("preset/1#2", { name: "p" });
    await api.deleteLoadPreset("preset/1#2");
    await api.updateInferencePreset("inf/1#2", { name: "p" });
    await api.deleteInferencePreset("inf/1#2");
    await api.updateSystemPreset("sys/1#2", { name: "p" });
    await api.deleteSystemPreset("sys/1#2");

    expect(requestedUrls).toEqual([
      "/api/chats/chat%2Fa%3Fb%23c",
      "/api/chats/chat%2F1/messages/msg%2F2%233",
      "/api/chats/chat%2Fa%3Fb",
      "/api/chats/chat%2Fa/branch",
      "/api/chats/chat%2Fa/regenerate",
      "/api/chats/chat%2Fa/continue",
      "/api/autoname",
      "/api/presets/load/preset%2F1%232",
      "/api/presets/load/preset%2F1%232",
      "/api/presets/inference/inf%2F1%232",
      "/api/presets/inference/inf%2F1%232",
      "/api/presets/system/sys%2F1%232",
      "/api/presets/system/sys%2F1%232",
    ]);
  });

  it("posts chatId to /api/autoname and returns the generated name", async () => {
    let capturedBody: unknown = null;
    globalThis.fetch = asFetch(
      mock(async (input: RequestInfo | URL, init?: RequestInit) => {
        expect(typeof input === "string" ? input : input.toString()).toBe("/api/autoname");
        expect(init?.method).toBe("POST");
        capturedBody = init?.body ? JSON.parse(String(init.body)) : null;
        return new Response(JSON.stringify({ success: true, name: "Generated Title" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }),
    );

    const result = await api.autonameChat("chat-42");
    expect(capturedBody).toEqual({ chatId: "chat-42" });
    expect(result).toEqual({ success: true, name: "Generated Title" });
  });

  it("forwards AbortSignal to GET wrappers and surfaces server error text on mutations", async () => {
    const controller = new AbortController();
    controller.abort();
    await expect(api.fetchSettings(controller.signal)).rejects.toMatchObject({
      name: "AbortError",
    });

    globalThis.fetch = asFetch(
      mock(
        async () =>
          new Response(JSON.stringify({ error: "Detailed backend reason" }), {
            status: 400,
            headers: { "Content-Type": "application/json" },
          }),
      ),
    );

    await expect(api.createChat({ name: "x" })).rejects.toThrow("Detailed backend reason");
    await expect(api.updateMessage("c1", "m1", "x")).rejects.toThrow("Detailed backend reason");
    await expect(api.deleteChat("c1")).rejects.toThrow("Detailed backend reason");
    await expect(api.branchChat("c1", "m1")).rejects.toThrow("Detailed backend reason");
    await expect(api.autonameChat("c1")).rejects.toThrow("Detailed backend reason");
    await expect(api.updateSettings({ fontSize: 15 })).rejects.toThrow("Detailed backend reason");
    await expect(api.rescanModels()).rejects.toThrow("Detailed backend reason");
    await expect(api.optimizeHardware("/m.gguf")).rejects.toThrow("Detailed backend reason");
    await expect(api.fetchLoadPresets()).rejects.toThrow("Detailed backend reason");
  });
});
