/**
 * @packageDocumentation
 * Tests for the chat repository persistence layer.
 */

import { afterEach, beforeEach, describe, expect, it, spyOn } from "bun:test";
import fs from "node:fs/promises";
import path from "node:path";
import {
  addMessage,
  createBranch,
  createChat,
  deleteChat,
  deleteMessageAndSubsequent,
  deleteMessagesAfter,
  __setExportAttachmentReadObserver,
  getChat,
  getChatForPrompt,
  getChats,
  getLastMessageId,
  updateChat,
  updateMessage,
} from "../../src/server/persistence/chatRepo";
import {
  getAppDataDir,
  getDb,
  initDb,
  resetDb,
  resolveAppDataPath,
} from "../../src/server/persistence/db";
import { videoAudioSidecarPaths } from "../../src/server/videoAudio";

describe("chatRepo", () => {
  beforeEach(async () => {
    await initDb(":memory:");
  });

  afterEach(() => {
    resetDb();
  });

  it("creates and retrieves a chat", async () => {
    const chat = await createChat("Test Chat");
    expect(chat.id).toBeDefined();
    expect(chat.name).toBe("Test Chat");

    const chats = await getChats();
    expect(chats.length).toBeGreaterThan(0);
    expect(chats.find((c) => c.id === chat.id)).toBeDefined();

    const single = await getChat(chat.id);
    expect(single?.id).toBe(chat.id);
    expect(single?.messages).toEqual([]);
  });

  it("updates and deletes a chat", async () => {
    const chat = await createChat("Update Me");
    await updateChat(chat.id, { name: "Updated Name" });
    const updated = await getChat(chat.id);
    expect(updated?.name).toBe("Updated Name");

    await deleteChat(chat.id);
    const deleted = await getChat(chat.id);
    expect(deleted).toBeNull();
  });

  it("deletes a parent chat and keeps its branches with a null parent", async () => {
    const parent = await createChat("Parent Chat");
    await addMessage({
      id: "branch-point",
      chatId: parent.id,
      role: "user",
      content: "Branch from here",
      rawContent: "Branch from here",
      position: 0,
      createdAt: Date.now(),
    });
    const branchId = await createBranch(parent.id, "branch-point");

    await deleteChat(parent.id);

    expect(await getChat(parent.id)).toBeNull();
    const branch = await getChat(branchId);
    expect(branch).not.toBeNull();
    expect(branch?.parentId).toBeNull();
    expect(branch?.isBranch).toBe(true);
  });

  it("lists chats by creation date instead of last update time", async () => {
    const nowSpy = spyOn(Date, "now");
    let now = 1000;
    nowSpy.mockImplementation(() => now++);

    try {
      const first = await createChat("First Chat");
      const second = await createChat("Second Chat");
      await updateChat(first.id, { name: "First Chat Renamed" });

      const chats = await getChats();
      expect(chats[0]?.id).toBe(second.id);
      expect(chats[1]?.id).toBe(first.id);
    } finally {
      nowSpy.mockRestore();
    }
  });

  it("adds and retrieves messages", async () => {
    const chat = await createChat("Message Test");
    await addMessage({
      id: "msg1",
      chatId: chat.id,
      role: "user",
      content: "Hello",
      rawContent: "Hello",
      position: 0,
      createdAt: Date.now(),
      metrics: {
        predictedTokens: 32,
        tokensPerSecond: 21.5,
        promptTokens: 128,
        promptTokensPerSecond: 450.2,
        cachedPromptTokens: 64,
        evaluatedPromptTokens: 80,
      },
    });

    const retrieved = await getChat(chat.id);
    expect(retrieved?.messages?.length).toBe(1);
    expect(retrieved?.messages?.[0]?.content).toBe("Hello");
    expect(retrieved?.messages?.[0]?.metrics?.tokensPerSecond).toBe(21.5);
  });

  it("loads the same prompt messages as getChat, including attachments and omitting metrics", async () => {
    const chat = await createChat("Prompt Load");
    await addMessage({
      id: "prompt-user",
      chatId: chat.id,
      role: "user",
      content: "See the file",
      rawContent: "See the file",
      position: 0,
      createdAt: 1,
    });
    await addMessage({
      id: "prompt-plain",
      chatId: chat.id,
      role: "assistant",
      content: "No file",
      rawContent: "No file",
      position: 1,
      createdAt: 2,
    });
    getDb()
      .prepare(
        "INSERT INTO attachments (id, message_id, mime_type, file_path, file_name, created_at) VALUES (?, ?, ?, ?, ?, ?)",
      )
      .run("att-prompt", "prompt-user", "text/plain", "attachments/prompt.txt", "notes.txt", 3);

    const full = await getChat(chat.id);
    const prompt = await getChatForPrompt(chat.id);
    expect(prompt?.messages?.map((message) => message.content)).toEqual(
      full?.messages?.map((message) => message.content),
    );
    expect(prompt?.messages?.[0]?.attachments?.[0]?.fileName).toBe("notes.txt");
    expect(prompt?.messages?.[1]?.attachments).toEqual([]);
    expect(full?.messages?.[0]?.attachments?.[0]?.fileName).toBe("notes.txt");
    expect(prompt?.messages?.[0]?.metrics).toBeUndefined();
  });

  it("updates and deletes messages", async () => {
    const chat = await createChat("Message Update Test");
    await addMessage({
      id: "msg2",
      chatId: chat.id,
      role: "assistant",
      content: "Hi",
      rawContent: "Hi",
      position: 0,
      createdAt: Date.now(),
    });

    await updateMessage("msg2", "Hello there", "Hello there", "thinking");
    const updated = await getChat(chat.id);
    expect(updated?.messages?.[0]?.content).toBe("Hello there");
    expect(updated?.messages?.[0]?.thinkingContent).toBe("thinking");

    await deleteMessagesAfter(chat.id, -1);
    const empty = await getChat(chat.id);
    expect(empty?.messages?.length).toBe(0);
  });

  it("deletes a message and every subsequent message in the same chat", async () => {
    const chat = await createChat("Delete Subsequent");
    await addMessage({
      id: "keep-user",
      chatId: chat.id,
      role: "user",
      content: "Hello",
      rawContent: "Hello",
      position: 0,
      createdAt: Date.now(),
    });
    await addMessage({
      id: "drop-assistant",
      chatId: chat.id,
      role: "assistant",
      content: "Hi",
      rawContent: "Hi",
      position: 1,
      createdAt: Date.now(),
    });
    await addMessage({
      id: "drop-later",
      chatId: chat.id,
      role: "user",
      content: "Again",
      rawContent: "Again",
      position: 2,
      createdAt: Date.now(),
    });

    await deleteMessageAndSubsequent(chat.id, "drop-assistant");
    const remaining = await getChat(chat.id);
    expect(remaining?.messages?.map((message) => message.id)).toEqual(["keep-user"]);
    expect(getLastMessageId(chat.id)).toBe("keep-user");
    expect(await deleteMessageAndSubsequent(chat.id, "drop-assistant")).toBe(false);
  });

  it("returns false when updating a message that is not in the chat", async () => {
    const chat = await createChat("Missing Update");
    expect(await updateMessage("no-such-message", "x", "x", undefined, chat.id)).toBe(false);
  });

  it("creates a branch", async () => {
    const chat = await createChat("Branch Info");
    await addMessage({
      id: "msg3",
      chatId: chat.id,
      role: "user",
      content: "M1",
      rawContent: "M1",
      position: 0,
      createdAt: Date.now(),
    });
    const branchId = await createBranch(chat.id, "msg3");

    const branch = await getChat(branchId);
    expect(branch).toBeDefined();
    expect(branch?.parentId).toBe(chat.id);
    expect(branch?.isBranch).toBe(true);
    expect(branch?.messages?.length).toBe(1);
  });

  it("copies extracted video audio sidecars when branching a chat", async () => {
    const chat = await createChat("Video Branch");
    const messageId = "vid-msg";
    await addMessage({
      id: messageId,
      chatId: chat.id,
      role: "user",
      content: "Watch this",
      rawContent: "Watch this",
      position: 0,
      createdAt: Date.now(),
    });

    const storedName = "clip.mp4";
    const appDir = resolveAppDataPath("attachments", chat.id, messageId);
    await fs.mkdir(appDir, { recursive: true });
    const videoAbs = path.join(appDir, storedName);
    await Bun.write(videoAbs, "video-bytes");
    const sourceSidecar = videoAudioSidecarPaths(videoAbs);
    await Bun.write(sourceSidecar.audioPath, "wav-bytes");
    await Bun.write(sourceSidecar.markerPath, "");

    const relativePath = path.relative(getAppDataDir(), videoAbs).split(path.sep).join("/");
    getDb()
      .prepare(
        "INSERT INTO attachments (id, message_id, mime_type, file_path, file_name, vir_budget, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
      )
      .run("att-vid", messageId, "video/mp4", relativePath, storedName, null, Date.now());

    const branchId = await createBranch(chat.id, messageId);
    const branch = await getChat(branchId);
    const copied = branch?.messages?.[0]?.attachments?.[0];
    expect(copied).toBeDefined();
    expect(copied?.mimeType).toBe("video/mp4");
    expect(copied?.fileName).toBe(storedName);
    expect(copied?.filePath).not.toBe(relativePath);
    if (!copied) {
      throw new Error("expected the branched message to keep the video attachment");
    }

    const copiedAbs = path.join(getAppDataDir(), copied.filePath);
    const copiedSidecar = videoAudioSidecarPaths(copiedAbs);
    expect(await Bun.file(copiedAbs).text()).toBe("video-bytes");
    expect(await Bun.file(copiedSidecar.audioPath).exists()).toBe(true);
    expect(await Bun.file(copiedSidecar.audioPath).text()).toBe("wav-bytes");
    expect(await Bun.file(copiedSidecar.markerPath).exists()).toBe(true);
  });

  it("keeps branched soundtrack attachment paths paired to the copied video stem", async () => {
    const chat = await createChat("Video Soundtrack Branch");
    const messageId = "vid-snd-msg";
    await addMessage({
      id: messageId,
      chatId: chat.id,
      role: "user",
      content: "Watch this",
      rawContent: "Watch this",
      position: 0,
      createdAt: Date.now(),
    });

    const storedName = "clip.mp4";
    const appDir = resolveAppDataPath("attachments", chat.id, messageId);
    await fs.mkdir(appDir, { recursive: true });
    const videoAbs = path.join(appDir, storedName);
    await Bun.write(videoAbs, "video-bytes");
    const sourceSidecar = videoAudioSidecarPaths(videoAbs);
    await Bun.write(sourceSidecar.audioPath, "wav-bytes");

    const videoRel = path.relative(getAppDataDir(), videoAbs).split(path.sep).join("/");
    const audioRel = path
      .relative(getAppDataDir(), sourceSidecar.audioPath)
      .split(path.sep)
      .join("/");
    const db = getDb();
    db.prepare(
      "INSERT INTO attachments (id, message_id, mime_type, file_path, file_name, vir_budget, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
    ).run("att-vid", messageId, "video/mp4", videoRel, storedName, null, Date.now());
    db.prepare(
      "INSERT INTO attachments (id, message_id, mime_type, file_path, file_name, vir_budget, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
    ).run(
      "att-wav",
      messageId,
      "audio/wav",
      audioRel,
      "clip.extracted-audio.wav",
      null,
      Date.now(),
    );

    const branchId = await createBranch(chat.id, messageId);
    const branch = await getChat(branchId);
    const copied = branch?.messages?.[0]?.attachments ?? [];
    const copiedVideo = copied.find((att) => att.mimeType.startsWith("video/"));
    const copiedAudio = copied.find((att) => att.mimeType.startsWith("audio/"));
    expect(copiedVideo).toBeDefined();
    expect(copiedAudio).toBeDefined();
    if (!copiedVideo || !copiedAudio) {
      throw new Error("expected branched video and soundtrack attachments");
    }

    const copiedVideoAbs = path.join(getAppDataDir(), copiedVideo.filePath);
    const expectedAudio = videoAudioSidecarPaths(copiedVideoAbs).audioPath;
    const copiedAudioAbs = path.join(getAppDataDir(), copiedAudio.filePath);
    expect(copiedAudioAbs).toBe(expectedAudio);
    expect(await Bun.file(copiedAudioAbs).text()).toBe("wav-bytes");
  });

  const { exportChat, importChat } = require("../../src/server/persistence/chatRepo");

  it("exports and imports a chat session", async () => {
    const chat = await createChat("Exchange");
    await addMessage({
      id: "exp1",
      chatId: chat.id,
      role: "user",
      content: "Export test",
      rawContent: "Export test",
      position: 0,
      createdAt: Date.now(),
    });

    const json = await exportChat(chat.id, "json");
    expect(json).toContain("Export test");

    const importedId = await importChat(json);
    const importedChat = await getChat(importedId);
    expect(importedChat?.name).toContain("Exchange");
    expect(importedChat?.messages?.length).toBe(1);
    expect(importedChat?.messages?.[0]?.content).toBe("Export test");
  });

  it("reads export attachments one at a time and round-trips both files", async () => {
    const chat = await createChat("Two files");
    await addMessage({
      id: "file-msg-1",
      chatId: chat.id,
      role: "user",
      content: "first",
      rawContent: "first",
      position: 0,
      createdAt: 1,
    });
    await addMessage({
      id: "file-msg-2",
      chatId: chat.id,
      role: "user",
      content: "second",
      rawContent: "second",
      position: 1,
      createdAt: 2,
    });
    const firstRelative = "attachments/two-files/file-msg-1/one.bin";
    const secondRelative = "attachments/two-files/file-msg-2/two.bin";
    const firstAbsolute = path.join(getAppDataDir(), firstRelative);
    const secondAbsolute = path.join(getAppDataDir(), secondRelative);
    await fs.mkdir(path.dirname(firstAbsolute), { recursive: true });
    await fs.mkdir(path.dirname(secondAbsolute), { recursive: true });
    await Bun.write(firstAbsolute, "one-file");
    await Bun.write(secondAbsolute, "two-file");
    getDb()
      .prepare(
        "INSERT INTO attachments (id, message_id, mime_type, file_path, file_name, created_at) VALUES (?, ?, ?, ?, ?, ?)",
      )
      .run("att-one", "file-msg-1", "application/octet-stream", firstRelative, "one.bin", 1);
    getDb()
      .prepare(
        "INSERT INTO attachments (id, message_id, mime_type, file_path, file_name, created_at) VALUES (?, ?, ?, ?, ?, ?)",
      )
      .run("att-two", "file-msg-2", "application/octet-stream", secondRelative, "two.bin", 2);

    let inFlight = 0;
    let maxInFlight = 0;
    const order: string[] = [];
    __setExportAttachmentReadObserver({
      enter: (filePath) => {
        inFlight += 1;
        maxInFlight = Math.max(maxInFlight, inFlight);
        order.push(filePath);
      },
      leave: () => {
        inFlight -= 1;
      },
    });
    try {
      const json = await exportChat(chat.id, "json");
      expect(maxInFlight).toBe(1);
      expect(order).toEqual([firstAbsolute, secondAbsolute]);
      const importedId = await importChat(json);
      const imported = await getChat(importedId);
      const files = imported?.messages?.flatMap((message) => message.attachments ?? []) ?? [];
      expect(files.map((file) => file.fileName).sort()).toEqual(["one.bin", "two.bin"]);
      const texts = await Promise.all(
        files.map(async (file) => {
          const absolute = path.join(getAppDataDir(), file.filePath);
          return Bun.file(absolute).text();
        }),
      );
      expect(texts.sort()).toEqual(["one-file", "two-file"]);
    } finally {
      __setExportAttachmentReadObserver(null);
    }
  });

  it("imports extracted soundtracks larger than 10MB and keeps them paired to the video", async () => {
    const { importChat } = require("../../src/server/persistence/chatRepo");
    const oversized = new Uint8Array(10 * 1024 * 1024 + 32);
    oversized.fill(9);
    const base64Data = Buffer.from(oversized).toString("base64");
    const importedId = await importChat(
      JSON.stringify({
        name: "Big Soundtrack",
        messages: [
          {
            role: "user",
            content: "Watch this",
            rawContent: "Watch this",
            createdAt: Date.now(),
            attachments: [
              {
                id: "v1",
                mimeType: "video/mp4",
                fileName: "clip.mp4",
                filePath: "attachments/c/m/clip.mp4",
                base64Data: Buffer.from("video-bytes").toString("base64"),
              },
              {
                id: "a1",
                mimeType: "audio/wav",
                fileName: "clip.extracted-audio.wav",
                filePath: "attachments/c/m/clip.extracted-audio.wav",
                base64Data,
              },
            ],
          },
        ],
      }),
    );
    const imported = await getChat(importedId);
    const copied = imported?.messages?.[0]?.attachments ?? [];
    const copiedVideo = copied.find((att) => att.mimeType.startsWith("video/"));
    const copiedAudio = copied.find((att) => att.mimeType.startsWith("audio/"));
    expect(copiedVideo).toBeDefined();
    expect(copiedAudio).toBeDefined();
    if (!copiedVideo || !copiedAudio) {
      throw new Error("expected imported video and soundtrack");
    }
    const copiedVideoAbs = path.join(getAppDataDir(), copiedVideo.filePath);
    expect(path.join(getAppDataDir(), copiedAudio.filePath)).toBe(
      videoAudioSidecarPaths(copiedVideoAbs).audioPath,
    );
    expect(
      (await Bun.file(path.join(getAppDataDir(), copiedAudio.filePath)).bytes()).byteLength,
    ).toBe(oversized.byteLength);
  });

  it("rejects imported tool messages without a toolCallId", async () => {
    const invalidImport = JSON.stringify({
      name: "Broken Tool Chat",
      messages: [
        {
          role: "tool",
          content: "{}",
        },
      ],
    });

    await expect(importChat(invalidImport)).rejects.toThrow("toolCallId");
  });

  it("strips malformed assistant toolCallsJson during import instead of failing the chat", async () => {
    const importedId = await importChat(
      JSON.stringify({
        name: "Malformed Tool Calls",
        messages: [
          {
            role: "assistant",
            content: "Still import this",
            toolCallsJson: "{not valid json",
          },
        ],
      }),
    );

    const importedChat = await getChat(importedId);
    expect(importedChat?.messages?.[0]?.content).toBe("Still import this");
    expect(importedChat?.messages?.[0]?.toolCallsJson).toBeUndefined();
  });

  it("exports a chat to markdown", async () => {
    const chat = await createChat("MD Export");
    await addMessage({
      id: "exp2",
      chatId: chat.id,
      role: "user",
      content: "Test list:\n- item 1",
      rawContent: "Test list:\n- item 1",
      position: 0,
      createdAt: Date.now(),
    });

    const md = await exportChat(chat.id, "markdown");
    expect(md).toContain("# MD Export");
    expect(md).toContain("### USER");
    expect(md).toContain("item 1");

    await addMessage({
      id: "exp3",
      chatId: chat.id,
      role: "assistant",
      content: "Done",
      rawContent: "Done",
      position: 1,
      createdAt: Date.now(),
      toolCallsJson: JSON.stringify([
        {
          id: "call_1",
          type: "function",
          function: { name: "echo", arguments: "{}" },
        },
      ]),
    });
    const withTools = await exportChat(chat.id, "markdown");
    expect(withTools).toContain("*Tool Calls:*\n\n```json");
    expect(withTools).not.toContain("*Tool Calls:* ```json");
  });

  it("omits missing attachment files during JSON export so the archive remains re-importable", async () => {
    const chat = await createChat("Missing Attachment Export");
    await addMessage({
      id: "miss-msg",
      chatId: chat.id,
      role: "user",
      content: "Check missing file",
      rawContent: "Check missing file",
      position: 0,
      createdAt: Date.now(),
    });
    getDb()
      .prepare(
        "INSERT INTO attachments (id, message_id, mime_type, file_path, file_name, created_at) VALUES (?, ?, ?, ?, ?, ?)",
      )
      .run(
        "miss-att",
        "miss-msg",
        "image/png",
        "attachments/missing-chat/miss-msg/gone.png",
        "gone.png",
        Date.now(),
      );

    const exported = await exportChat(chat.id, "json");
    const parsed = JSON.parse(exported) as { messages: Array<{ attachments?: unknown[] }> };
    expect(parsed.messages[0]?.attachments).toEqual([]);

    const reimportedId = await importChat(exported);
    expect(reimportedId).toBeTruthy();
  });

  it("anchors resolveAttachmentPath strictly inside attachments/ and cleans up unpersisted sidecars on delete", async () => {
    const { deleteMessageAndSubsequent, resolveAttachmentPath, updateChat } =
      await import("../../src/server/persistence/chatRepo");

    expect(resolveAttachmentPath("llamaforge.db")).toBeNull();
    expect(resolveAttachmentPath("settings.json")).toBeNull();
    expect(resolveAttachmentPath("")).toBeNull();
    expect(resolveAttachmentPath("attachments")).toBeNull();
    expect(resolveAttachmentPath("/etc/passwd")).toBeNull();
    expect(resolveAttachmentPath("C:\\Windows\\win.ini")).toBeNull();
    expect(resolveAttachmentPath("attachments/c1/m1/ok.png")).not.toBeNull();

    expect(await updateChat("nonexistent-chat-id", { name: "Ghost" })).toBe(false);

    const chat = await createChat("Sidecar Cleanup");
    const msgId = Bun.randomUUIDv7();
    await addMessage({
      id: msgId,
      chatId: chat.id,
      role: "user",
      content: "video",
      rawContent: "video",
      position: 0,
      createdAt: Date.now(),
    });
    const relVideo = `attachments/${chat.id}/${msgId}/clip.mp4`;
    const msgDir = path.join(getAppDataDir(), "attachments", chat.id, msgId);
    await fs.mkdir(msgDir, { recursive: true });
    await Bun.write(path.join(msgDir, "clip.mp4"), "vid");
    await Bun.write(path.join(msgDir, "clip.no-audio"), "");
    await Bun.write(path.join(msgDir, "clip.probe-failed"), "");
    await Bun.write(path.join(msgDir, "clip.extracted-audio.wav"), "wav");
    await Bun.write(path.join(msgDir, "clip.frame-001.jpg"), "jpg");

    getDb()
      .prepare(
        "INSERT INTO attachments (id, message_id, mime_type, file_path, file_name, created_at) VALUES (?, ?, ?, ?, ?, ?)",
      )
      .run(Bun.randomUUIDv7(), msgId, "video/mp4", relVideo, "clip.mp4", Date.now());

    expect(await deleteMessageAndSubsequent(chat.id, msgId)).toBe(true);
    expect(await Bun.file(path.join(msgDir, "clip.mp4")).exists()).toBe(false);
    expect(await Bun.file(path.join(msgDir, "clip.no-audio")).exists()).toBe(false);
    expect(await Bun.file(path.join(msgDir, "clip.probe-failed")).exists()).toBe(false);
    expect(await Bun.file(path.join(msgDir, "clip.extracted-audio.wav")).exists()).toBe(false);
    expect(await Bun.file(path.join(msgDir, "clip.frame-001.jpg")).exists()).toBe(false);
  });

  it("searches chat titles and message bodies via FTS5, handles special characters, and syncs updates/deletes", async () => {
    const { buildFts5MatchQuery, deleteSingleMessage } =
      await import("../../src/server/persistence/chatRepo");

    expect(buildFts5MatchQuery('gemma-4 "OR" NOT:test')).toBe('"gemma-4"* "OR"* "NOT:test"*');
    expect(buildFts5MatchQuery("   ")).toBeNull();

    const c1 = await createChat("General Notes");
    const c2 = await createChat("Another Session");
    await addMessage({
      id: "m-fts-1",
      chatId: c1.id,
      role: "assistant",
      content: "Configure --fit-target 384 and top_n_sigma for better RP flow.",
      rawContent: "Configure --fit-target 384 and top_n_sigma for better RP flow.",
      position: 0,
      createdAt: Date.now(),
    });
    await addMessage({
      id: "m-fts-2",
      chatId: c2.id,
      role: "user",
      content: "Recipe for sourdough bread",
      rawContent: "Recipe for sourdough bread",
      position: 0,
      createdAt: Date.now(),
    });

    // Matches message content even though chat title doesn't contain "sourdough"
    const breadHits = await getChats("sourdough");
    expect(breadHits.map((c) => c.id)).toEqual([c2.id]);

    // Punctuation / flags / FTS5 operators do not throw
    const flagHits = await getChats("--fit-target");
    expect(flagHits.map((c) => c.id)).toEqual([c1.id]);
    const opHits = await getChats('OR NOT "top_n_sigma"');
    expect(Array.isArray(opHits)).toBe(true);

    // Updating a message updates FTS5 immediately
    await updateMessage(
      "m-fts-2",
      "Recipe for matcha cake",
      "Recipe for matcha cake",
      undefined,
      c2.id,
    );
    expect((await getChats("sourdough")).map((c) => c.id)).toEqual([]);
    expect((await getChats("matcha")).map((c) => c.id)).toEqual([c2.id]);

    // Deleting a single message removes it from FTS5
    expect(await deleteSingleMessage(c2.id, "m-fts-2")).toBe(true);
    expect((await getChats("matcha")).map((c) => c.id)).toEqual([]);

    // Deleting a chat clears its FTS5 rows via trigger
    await deleteChat(c1.id);
    const leftover = getDb()
      .query<{ cnt: number }, [string]>(
        "SELECT COUNT(*) as cnt FROM messages_fts WHERE chat_id = ?",
      )
      .get(c1.id);
    expect(leftover?.cnt).toBe(0);
  });

  it("supports single-message delete, assistant swipe lifecycle, rollback, branching, and JSON export/import", async () => {
    const {
      appendAssistantSwipeSlot,
      deleteSingleMessage,
      exportChat,
      importChat,
      rollbackAssistantSwipeSlot,
      switchMessageSwipe,
      syncMessageActiveSwipe,
    } = await import("../../src/server/persistence/chatRepo");

    const chat = await createChat("Swipes & Single Delete");
    await addMessage({
      id: "u1",
      chatId: chat.id,
      role: "user",
      content: "First question",
      rawContent: "First question",
      position: 0,
      createdAt: 100,
    });
    await addMessage({
      id: "a1",
      chatId: chat.id,
      role: "assistant",
      content: "Draft one",
      rawContent: "Draft one",
      thinkingContent: "Thought one",
      position: 1,
      createdAt: 200,
    });
    await addMessage({
      id: "u2",
      chatId: chat.id,
      role: "user",
      content: "Keep me",
      rawContent: "Keep me",
      position: 2,
      createdAt: 300,
    });

    // Single-message delete removes u1 only, preserving a1 and u2.
    expect(await deleteSingleMessage(chat.id, "u1")).toBe(true);
    expect((await getChat(chat.id))?.messages?.map((m) => m.id)).toEqual(["a1", "u2"]);

    // Append swipe slot on a1, populate swipe 2, and switch back/forth.
    const prep = appendAssistantSwipeSlot(chat.id, "a1");
    expect(prep).not.toBeNull();
    expect(prep?.previousSwipeIndex).toBe(0);
    expect(prep?.message.swipes).toHaveLength(2);
    expect(prep?.message.activeSwipeIndex).toBe(1);

    getDb()
      .prepare(
        "UPDATE messages SET content = ?, raw_content = ?, thinking_content = ? WHERE id = ?",
      )
      .run("Draft two", "Draft two", "Thought two", "a1");
    const synced = syncMessageActiveSwipe("a1", {
      content: "Draft two",
      rawContent: "Draft two",
      thinkingContent: "Thought two",
    });
    expect(synced?.swipes[1]?.content).toBe("Draft two");

    // Switching to index 0 restores Draft one and updates activeSwipeIndex.
    const backToOne = switchMessageSwipe(chat.id, "a1", { delta: -1 });
    expect(typeof backToOne).not.toBe("string");
    if (typeof backToOne !== "string") {
      expect(backToOne.content).toBe("Draft one");
      expect(backToOne.thinkingContent).toBe("Thought one");
      expect(backToOne.activeSwipeIndex).toBe(0);
    }

    // Out-of-range swipe switch is rejected cleanly.
    expect(switchMessageSwipe(chat.id, "a1", { delta: -1 })).toBe("out_of_range");
    expect(switchMessageSwipe(chat.id, "a1", { index: 99 })).toBe("out_of_range");

    // Editing active swipe keeps swipes[activeSwipeIndex] in sync.
    await updateMessage("a1", "Draft one edited", "Draft one edited", "Thought one", chat.id);
    const toTwo = switchMessageSwipe(chat.id, "a1", { index: 1 });
    expect(typeof toTwo !== "string" && toTwo.content).toBe("Draft two");
    const backEdited = switchMessageSwipe(chat.id, "a1", { index: 0 });
    expect(typeof backEdited !== "string" && backEdited.content).toBe("Draft one edited");

    // Appending a 3rd swipe and rolling it back restores the prior active swipe (index 0).
    const prep3 = appendAssistantSwipeSlot(chat.id, "a1");
    expect(prep3?.message.swipes).toHaveLength(3);
    const rolledBack = rollbackAssistantSwipeSlot("a1", prep3?.previousSwipeIndex ?? 0);
    expect(rolledBack?.swipes).toHaveLength(2);
    expect(rolledBack?.activeSwipeIndex).toBe(0);
    expect(rolledBack?.content).toBe("Draft one edited");

    // Branching and JSON export/import both preserve swipes.
    const branchId = await createBranch(chat.id, "a1");
    const branched = await getChat(branchId);
    expect(branched?.messages?.[0]?.swipes).toHaveLength(2);
    expect(branched?.messages?.[0]?.activeSwipeIndex).toBe(0);

    const exportedJson = await exportChat(chat.id, "json");
    const reimportedId = await importChat(exportedJson);
    const reimported = await getChat(reimportedId);
    expect(reimported?.messages?.[0]?.swipes).toHaveLength(2);
    expect(reimported?.messages?.[0]?.swipes?.[1]?.content).toBe("Draft two");
  });
});
