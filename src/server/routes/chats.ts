/**
 * @packageDocumentation
 * Chat, message, branching, export/import, and tool-approval route handlers
 * (`/api/chats` and `/api/chats/*`).
 */

import { getChatContextUsage } from "../contextUsage";
import { getActiveGenerations, waitForChatGenerationsToSettle } from "../generationRegistry";
import { logError } from "../logger";
import {
  addMessage,
  appendAssistantSwipeSlot,
  createBranch,
  createChat,
  deleteChat,
  deleteMessageAndSubsequent,
  deleteMessagesAfter,
  deleteSingleMessage,
  exportChat,
  getChat,
  getChats,
  getLastMessageId,
  importChat,
  openChatJsonExport,
  rollbackAssistantSwipeSlot,
  switchMessageSwipe,
  updateChat,
  updateMessage,
} from "../persistence/chatRepo";
import { getPromptCacheStats } from "../promptCache";
import { abortGeneration, proxyCompletion } from "../streamProxy";
import { cancelPendingApprovals, resolveToolApproval } from "../tools";
import { broadcast } from "../wsHub";
import {
  badRequest,
  getStringField,
  isRequestFile,
  jsonResponse,
  MAX_ATTACHMENT_SIZE_BYTES,
  MAX_MESSAGE_ATTACHMENTS,
  MAX_MESSAGE_CONTENT_LENGTH,
  modelServerUnavailableResponse,
  parseQueryInt,
  readJsonObject,
  routeErrorResponse,
} from "./httpHelpers";

const MAX_IMPORT_BYTES = 50 * 1024 * 1024;

/**
 * Best-effort cleanup of a freshly created branch when subsequent edit or
 * generation startup fails, preventing orphaned branch chats in SQLite.
 *
 * @param branchId - Newly created branch chat ID, if creation succeeded.
 * @returns No return value.
 */
async function cleanupFailedBranch(branchId: string | null): Promise<void> {
  if (!branchId) return;
  try {
    await deleteChat(branchId);
  } catch (cleanupErr) {
    logError("Failed to clean up orphaned branch chat", cleanupErr);
  }
}

/**
 * Handles `POST /api/chats/:id/messages` (JSON or multipart form upload).
 *
 * @param req - Incoming HTTP request.
 * @param chatId - Target chat ID.
 * @returns HTTP response with `{ messageId }` or a structured error.
 */
async function handleSendMessage(req: Request, chatId: string): Promise<Response> {
  let content = "";
  const attachments: File[] = [];
  let requestedInferencePresetId: string | undefined;
  let expectedHeadSpecified = false;
  let expectedHeadMessageId: string | null = null;
  const contentType = req.headers.get("content-type")?.toLowerCase() || "";

  if (contentType.includes("multipart/form-data")) {
    try {
      const formData = await req.formData();
      content = formData.get("content")?.toString() || "";
      const formPresetId = formData.get("inferencePresetId")?.toString();
      if (formPresetId) requestedInferencePresetId = formPresetId;
      if (formData.has("expectedHeadMessageId")) {
        expectedHeadSpecified = true;
        const rawHead = formData.get("expectedHeadMessageId")?.toString() ?? "";
        expectedHeadMessageId = rawHead.length > 0 ? rawHead : null;
      }

      for (const [key, value] of formData.entries()) {
        if (key === "file" && isRequestFile(value)) {
          if (attachments.length >= MAX_MESSAGE_ATTACHMENTS) {
            return badRequest(`A maximum of ${MAX_MESSAGE_ATTACHMENTS} attachments is allowed.`);
          }
          if (value.size > MAX_ATTACHMENT_SIZE_BYTES) {
            return badRequest("Each attachment must be 10MB or smaller.");
          }
          attachments.push(value);
        }
      }
    } catch {
      return badRequest("Invalid multipart chat message payload.");
    }
  } else {
    const body = await readJsonObject(req);
    if (body instanceof Response) return body;

    const bodyContent = getStringField(body, "content");
    if (bodyContent !== undefined) {
      content = bodyContent;
    }
    const bodyPresetId = getStringField(body, "inferencePresetId");
    if (bodyPresetId) requestedInferencePresetId = bodyPresetId;
    if (Object.hasOwn(body, "expectedHeadMessageId")) {
      const rawHead = body["expectedHeadMessageId"];
      if (rawHead !== null && typeof rawHead !== "string") {
        return badRequest("expectedHeadMessageId must be a string or null.");
      }
      expectedHeadSpecified = true;
      expectedHeadMessageId = rawHead === null || rawHead === "" ? null : rawHead;
    }
  }

  if (content.length === 0 && attachments.length === 0) {
    return badRequest("chat message content is required when no attachments are provided.");
  }
  if (content.length > MAX_MESSAGE_CONTENT_LENGTH) {
    return badRequest(`Chat messages cannot exceed ${MAX_MESSAGE_CONTENT_LENGTH} characters.`);
  }

  try {
    if (expectedHeadSpecified) {
      const actualHead = getLastMessageId(chatId);
      if (actualHead !== expectedHeadMessageId) {
        return jsonResponse(
          {
            error:
              "Chat history on the server does not match this window. Reloading the transcript.",
            code: "TRANSCRIPT_MISMATCH",
            lastMessageId: actualHead,
          },
          409,
        );
      }
    }
    const messageId = await proxyCompletion({
      chatId,
      content,
      attachments,
      inferencePresetId: requestedInferencePresetId,
    });
    return jsonResponse({ messageId });
  } catch (e: unknown) {
    return routeErrorResponse(e, "Chat message send failed.");
  }
}

/**
 * Handles `POST /api/chats/:id/:action` chat action routes.
 *
 * @param req - Incoming HTTP request.
 * @param id - Target chat ID.
 * @param action - Sub-action segment (`branch`, `export`, `regenerate`, etc.).
 * @returns Response when matched, or `null` for unknown actions.
 */
async function handleChatAction(
  req: Request,
  id: string,
  action: string,
): Promise<Response | null> {
  if (action === "messages") {
    return handleSendMessage(req, id);
  }

  if (action === "branch") {
    const body = await readJsonObject(req);
    if (body instanceof Response) return body;
    const messageId = getStringField(body, "messageId");
    if (!messageId) {
      return badRequest("Branch creation requires a valid messageId.");
    }
    try {
      const newId = await createBranch(id, messageId);
      return jsonResponse({ id: newId });
    } catch (err: unknown) {
      return routeErrorResponse(err, "Failed to branch chat.");
    }
  }

  if (action === "export") {
    const body = await readJsonObject(req);
    if (body instanceof Response) return body;
    const format = getStringField(body, "format") === "markdown" ? "markdown" : "json";
    try {
      if (format === "json") {
        const stream = await openChatJsonExport(id);
        if (!stream) return jsonResponse({ error: "Chat not found" }, 404);
        return new Response(stream, {
          headers: { "Content-Type": "application/json; charset=utf-8" },
        });
      }
      const exported = await exportChat(id, format);
      return new Response(exported, {
        headers: { "Content-Type": "text/markdown; charset=utf-8" },
      });
    } catch (err: unknown) {
      return routeErrorResponse(err, "Failed to export chat.");
    }
  }

  if (action === "regenerate") {
    const unavailable = modelServerUnavailableResponse();
    if (unavailable) return unavailable;
    const chatForRegen = await getChat(id);
    if (!chatForRegen) return jsonResponse({ error: "Chat not found" }, 404);
    const msgs = chatForRegen.messages || [];

    let discardSwipes = false;
    try {
      const rawBody = (await req.text()).trim();
      if (rawBody.length > 0) {
        const parsed = JSON.parse(rawBody) as { discardSwipes?: unknown };
        if (parsed && typeof parsed === "object" && parsed.discardSwipes === true) {
          discardSwipes = true;
        }
      }
    } catch {
      return badRequest("Invalid JSON body for regenerate.");
    }

    let lastUserIdx = msgs.length - 1;
    while (lastUserIdx >= 0 && msgs[lastUserIdx]?.role !== "user") {
      lastUserIdx -= 1;
    }
    if (lastUserIdx === -1) {
      return badRequest("Cannot regenerate because the chat has no user message.");
    }

    try {
      const lastMsg = msgs[msgs.length - 1];
      const canSwipeInPlace =
        !discardSwipes &&
        msgs.length === lastUserIdx + 2 &&
        lastMsg?.role === "assistant" &&
        !lastMsg.toolCallsJson;

      if (canSwipeInPlace && lastMsg) {
        const swipePrep = appendAssistantSwipeSlot(id, lastMsg.id);
        if (swipePrep) {
          broadcast({ type: "message", chatId: id, message: swipePrep.message });
          try {
            const messageId = await proxyCompletion({
              chatId: id,
              content: "",
              attachments: [],
              isRegenerate: true,
              swipeMessageId: lastMsg.id,
              previousSwipeIndex: swipePrep.previousSwipeIndex,
            });
            return jsonResponse({
              messageId,
              swipes: swipePrep.message.swipes,
              activeSwipeIndex: swipePrep.message.activeSwipeIndex,
            });
          } catch (proxyErr: unknown) {
            const restored = rollbackAssistantSwipeSlot(lastMsg.id, swipePrep.previousSwipeIndex);
            if (restored) {
              broadcast({ type: "message", chatId: id, message: restored });
            }
            throw proxyErr;
          }
        }
      }

      if (lastMsg && (lastMsg.role === "assistant" || lastMsg.role === "tool")) {
        const positionToKeep = msgs[lastUserIdx]?.position ?? 0;
        await deleteMessagesAfter(id, positionToKeep);
      }

      const messageId = await proxyCompletion({
        chatId: id,
        content: "",
        attachments: [],
        isRegenerate: true,
      });
      return jsonResponse({ messageId });
    } catch (err: unknown) {
      return routeErrorResponse(err, "Failed to regenerate.");
    }
  }

  if (action === "prefill") {
    const body = await readJsonObject(req);
    if (body instanceof Response) return body;
    const content = getStringField(body, "content");
    if (!content || content.length === 0) {
      return badRequest("Assistant prefill requires a non-empty content string.");
    }
    if (content.length > MAX_MESSAGE_CONTENT_LENGTH) {
      return badRequest(`Chat messages cannot exceed ${MAX_MESSAGE_CONTENT_LENGTH} characters.`);
    }
    const generate = body["generate"] !== false;
    const requestedInferencePresetId = getStringField(body, "inferencePresetId");

    if (generate) {
      const unavailable = modelServerUnavailableResponse();
      if (unavailable) return unavailable;
    }

    const existingChat = await getChat(id);
    if (!existingChat) return jsonResponse({ error: "Chat not found" }, 404);

    const prefillMessage = {
      id: Bun.randomUUIDv7(),
      chatId: id,
      role: "assistant" as const,
      content,
      rawContent: content,
      position: 0,
      createdAt: Date.now(),
    };
    await addMessage(prefillMessage);
    broadcast({ type: "message", chatId: id, message: { ...prefillMessage, attachments: [] } });

    if (!generate) {
      return jsonResponse({ messageId: prefillMessage.id });
    }

    try {
      const messageId = await proxyCompletion({
        chatId: id,
        content: "",
        attachments: [],
        isContinue: true,
        inferencePresetId: requestedInferencePresetId,
      });
      return jsonResponse({ messageId });
    } catch (err: unknown) {
      await deleteSingleMessage(id, prefillMessage.id).catch(() => {});
      return routeErrorResponse(err, "Failed to prefill assistant response.");
    }
  }

  if (action === "continue") {
    try {
      const chatForContinue = await getChat(id);
      if (!chatForContinue) {
        return jsonResponse({ error: "Chat not found" }, 404);
      }
      const lastMsg = chatForContinue.messages?.[chatForContinue.messages.length - 1];
      if (lastMsg?.role !== "assistant") {
        return badRequest("Continue requires the last message to be an assistant response.");
      }
      const unavailable = modelServerUnavailableResponse();
      if (unavailable) return unavailable;
      const messageId = await proxyCompletion({
        chatId: id,
        content: "",
        attachments: [],
        isContinue: true,
      });
      return jsonResponse({ messageId });
    } catch (err: unknown) {
      return routeErrorResponse(err, "Failed to continue.");
    }
  }

  if (action === "branch-and-regenerate") {
    const unavailable = modelServerUnavailableResponse();
    if (unavailable) return unavailable;
    const body = await readJsonObject(req);
    if (body instanceof Response) return body;
    const requestedMessageId = getStringField(body, "messageId");
    if (!requestedMessageId) {
      return badRequest("branch-and-regenerate requires a valid messageId.");
    }

    const chatForRegen = await getChat(id);
    if (!chatForRegen) return jsonResponse({ error: "Chat not found" }, 404);
    const msgs = chatForRegen.messages || [];
    let branchPoint = requestedMessageId;
    const msgIdx = msgs.findIndex((m) => m.id === branchPoint);
    if (msgIdx < 0) {
      return jsonResponse({ error: "Message not found in chat" }, 404);
    }

    const selectedMessage = msgs[msgIdx];
    if (
      selectedMessage &&
      (selectedMessage.role === "assistant" || selectedMessage.role === "tool")
    ) {
      let lastUserIdx = msgIdx;
      while (lastUserIdx >= 0 && msgs[lastUserIdx]?.role !== "user") {
        lastUserIdx -= 1;
      }
      if (lastUserIdx < 0) {
        return badRequest("Cannot regenerate because there is no preceding user message.");
      }
      const branchMessage = msgs[lastUserIdx];
      if (branchMessage) branchPoint = branchMessage.id;
    }

    let createdBranchId: string | null = null;
    try {
      createdBranchId = await createBranch(id, branchPoint);
      const generatedMessageId = await proxyCompletion({
        chatId: createdBranchId,
        content: "",
        attachments: [],
        isRegenerate: true,
      });
      return jsonResponse({ id: createdBranchId, messageId: generatedMessageId });
    } catch (err: unknown) {
      await cleanupFailedBranch(createdBranchId);
      return routeErrorResponse(err, "Failed to branch and regenerate.");
    }
  }

  if (action === "branch-and-edit") {
    const body = await readJsonObject(req);
    if (body instanceof Response) return body;
    const requestedMessageId = getStringField(body, "messageId");
    const newContent = getStringField(body, "newContent");
    if (!requestedMessageId || !newContent || newContent.length === 0) {
      return badRequest("branch-and-edit requires a valid messageId and newContent.");
    }
    if (newContent.length > MAX_MESSAGE_CONTENT_LENGTH) {
      return badRequest(`Chat messages cannot exceed ${MAX_MESSAGE_CONTENT_LENGTH} characters.`);
    }
    const chatForEdit = await getChat(id);
    if (!chatForEdit) return jsonResponse({ error: "Chat not found" }, 404);
    if (!chatForEdit.messages?.some((message) => message.id === requestedMessageId)) {
      return jsonResponse({ error: "Message not found in chat" }, 404);
    }
    const unavailable = modelServerUnavailableResponse();
    if (unavailable) return unavailable;

    let createdBranchId: string | null = null;
    try {
      createdBranchId = await createBranch(id, requestedMessageId);
      const newChat = await getChat(createdBranchId);
      const newMsg = newChat?.messages?.at(-1);
      if (!newMsg) {
        throw new Error("Branched chat is missing its edited message.");
      }

      await updateMessage(newMsg.id, newContent, newContent, undefined);
      const generatedMessageId = await proxyCompletion({
        chatId: createdBranchId,
        content: "",
        attachments: [],
        isRegenerate: true,
      });
      return jsonResponse({ id: createdBranchId, messageId: generatedMessageId });
    } catch (err: unknown) {
      await cleanupFailedBranch(createdBranchId);
      return routeErrorResponse(err, "Failed to branch and edit chat.");
    }
  }

  if (action === "branch-and-continue") {
    const unavailable = modelServerUnavailableResponse();
    if (unavailable) return unavailable;
    const body = await readJsonObject(req);
    if (body instanceof Response) return body;
    const requestedMessageId = getStringField(body, "messageId");
    if (!requestedMessageId) {
      return badRequest("branch-and-continue requires a valid messageId.");
    }

    const chatForBranch = await getChat(id);
    if (!chatForBranch) return jsonResponse({ error: "Chat not found" }, 404);
    const msgs = chatForBranch.messages || [];
    let branchPoint = requestedMessageId;
    const msgIdx = msgs.findIndex((m) => m.id === branchPoint);
    if (msgIdx < 0) {
      return jsonResponse({ error: "Message not found in chat" }, 404);
    }

    const selectedMessage = msgs[msgIdx];
    if (selectedMessage?.role === "assistant") {
      let forwardIdx = msgIdx + 1;
      while (forwardIdx < msgs.length) {
        const forwardMessage = msgs[forwardIdx];
        if (forwardMessage?.role !== "tool") break;
        branchPoint = forwardMessage.id;
        forwardIdx += 1;
      }
    }

    let createdBranchId: string | null = null;
    try {
      createdBranchId = await createBranch(id, branchPoint);
      const generatedMessageId = await proxyCompletion({
        chatId: createdBranchId,
        content: "",
        attachments: [],
        isContinue: true,
      });
      return jsonResponse({ id: createdBranchId, messageId: generatedMessageId });
    } catch (err: unknown) {
      await cleanupFailedBranch(createdBranchId);
      return routeErrorResponse(err, "Failed to branch and continue.");
    }
  }

  return null;
}

/**
 * Handles all `/api/chats` and `/api/chats/*` HTTP endpoints.
 *
 * Matches literal `/api/chats/import` BEFORE parameterized `/api/chats/:id`
 * so route ordering cannot shadow static sub-paths.
 *
 * @param req - Incoming HTTP request.
 * @param url - Parsed request URL.
 * @returns A response when matched, or `null` when the route does not match.
 */
export async function handleChatRoutes(req: Request, url: URL): Promise<Response | null> {
  if (url.pathname === "/api/chats") {
    if (req.method === "GET") {
      const q = url.searchParams.get("q") || undefined;
      const limit = parseQueryInt(url.searchParams.get("limit"), 300, 1, 1000);
      const offset = parseQueryInt(url.searchParams.get("offset"), 0, 0, 1_000_000);
      if (limit === null || offset === null) {
        return badRequest("limit and offset must be finite integers.");
      }
      return jsonResponse(await getChats(q, limit, offset));
    }

    if (req.method === "POST") {
      const body = await readJsonObject(req);
      if (body instanceof Response) return body;
      const name = getStringField(body, "name") || "New Chat";
      const modelPath = getStringField(body, "modelPath");
      return jsonResponse(await createChat(name, modelPath));
    }

    return null;
  }

  if (req.method === "POST" && url.pathname === "/api/chats/import") {
    const contentLength = Number(req.headers.get("content-length") || "0");
    if (contentLength > MAX_IMPORT_BYTES) {
      return jsonResponse({ error: "Import payload exceeds 50MB." }, 413);
    }
    const body = await readJsonObject(req);
    if (body instanceof Response) return body;
    const importContent = getStringField(body, "content");
    if (!importContent) {
      return badRequest("chat import requires a valid content string.");
    }
    if (importContent.length > MAX_IMPORT_BYTES) {
      return jsonResponse({ error: "Import payload exceeds 50MB." }, 413);
    }
    try {
      const newId = await importChat(importContent);
      return jsonResponse({ id: newId });
    } catch (err: unknown) {
      const errorMsg = err instanceof Error ? err.message : String(err);
      return jsonResponse({ error: errorMsg, code: "IMPORT_FAILED" }, 400);
    }
  }

  if (!url.pathname.startsWith("/api/chats/")) {
    return null;
  }

  const parts = url.pathname.split("/");
  const id = parts[3] as string;

  if (parts.length === 4) {
    if (req.method === "GET") {
      const messageLimit = parseQueryInt(url.searchParams.get("messageLimit"), 500, 0, 10_000);
      const messageOffset = parseQueryInt(url.searchParams.get("messageOffset"), 0, 0, 1_000_000);
      const beforeRaw = url.searchParams.get("beforePosition");
      const beforePosition =
        beforeRaw === null || beforeRaw === ""
          ? undefined
          : parseQueryInt(beforeRaw, 0, 0, 1_000_000);
      if (messageLimit === null || messageOffset === null || beforePosition === null) {
        return badRequest(
          "messageLimit, messageOffset, and beforePosition must be finite integers.",
        );
      }
      const chat = await getChat(
        id,
        messageLimit > 0 ? messageLimit : undefined,
        messageOffset > 0 ? messageOffset : undefined,
        beforePosition,
      );
      if (!chat) return new Response("Not Found", { status: 404 });
      return jsonResponse(chat);
    }

    if (req.method === "PUT") {
      const body = await readJsonObject(req);
      if (body instanceof Response) return body;
      try {
        const updated = await updateChat(id, body);
        if (!updated) return jsonResponse({ error: "Chat not found" }, 404);
        return jsonResponse({ success: true });
      } catch (err: unknown) {
        return routeErrorResponse(err, "Failed to update chat.");
      }
    }

    if (req.method === "DELETE") {
      try {
        abortGeneration(id, "cancelled");
        cancelPendingApprovals(id, "cancelled");
        await waitForChatGenerationsToSettle(id, 5_000);
        await deleteChat(id);
        return jsonResponse({ success: true });
      } catch (err: unknown) {
        logError("Failed to delete chat", err);
        return jsonResponse(
          { error: err instanceof Error ? err.message : "Failed to delete chat." },
          500,
        );
      }
    }
  }

  if (parts.length === 5 && req.method === "GET") {
    const subresource = parts[4] as string;
    if (subresource === "prompt-cache") {
      const stats = getPromptCacheStats(id);
      return jsonResponse(stats || { totalEvaluated: 0, totalCached: 0 });
    }
    if (subresource === "context-usage") {
      const usage = await getChatContextUsage(id);
      if (!usage) return new Response("Not Found", { status: 404 });
      return jsonResponse(usage);
    }
  }

  if (parts.length === 5 && req.method === "POST") {
    return handleChatAction(req, id, parts[4] as string);
  }

  if (parts.length === 6 && parts[4] === "messages") {
    const msgId = parts[5] as string;
    if (req.method === "PUT") {
      const body = await readJsonObject(req);
      if (body instanceof Response) return body;
      const content = getStringField(body, "content");
      if (!content) {
        return badRequest("Message update requires a content string.");
      }
      if (content.length > MAX_MESSAGE_CONTENT_LENGTH) {
        return badRequest(`Chat messages cannot exceed ${MAX_MESSAGE_CONTENT_LENGTH} characters.`);
      }
      const updated = await updateMessage(
        msgId,
        content,
        content,
        getStringField(body, "thinkingContent"),
        id,
      );
      if (!updated) return jsonResponse({ error: "Message not found" }, 404);
      return jsonResponse({ success: true });
    }
    if (req.method === "DELETE") {
      const mode = url.searchParams.get("mode");
      const deleted =
        mode === "single"
          ? await deleteSingleMessage(id, msgId)
          : await deleteMessageAndSubsequent(id, msgId);
      if (!deleted) return jsonResponse({ error: "Message not found" }, 404);
      return jsonResponse({ success: true });
    }
  }

  if (
    req.method === "POST" &&
    parts.length === 7 &&
    parts[4] === "messages" &&
    parts[6] === "swipe"
  ) {
    const msgId = parts[5] as string;
    for (const session of getActiveGenerations().values()) {
      if (session.chatId === id) {
        return jsonResponse(
          { error: "Wait for generation to finish before switching swipes." },
          409,
        );
      }
    }
    const body = await readJsonObject(req);
    if (body instanceof Response) return body;
    const rawIndex = body["index"];
    const rawDelta = body["delta"];
    const hasIndex = typeof rawIndex === "number" && Number.isInteger(rawIndex);
    const hasDelta = typeof rawDelta === "number" && Number.isInteger(rawDelta);
    if (!hasIndex && !hasDelta) {
      return badRequest("Swipe switch requires an integer index or delta.");
    }
    const outcome = switchMessageSwipe(id, msgId, {
      ...(hasIndex ? { index: rawIndex } : {}),
      ...(hasDelta ? { delta: rawDelta } : {}),
    });
    if (outcome === "not_found") {
      return jsonResponse({ error: "Message not found" }, 404);
    }
    if (outcome === "out_of_range") {
      return badRequest("Requested swipe index is out of range.");
    }
    return jsonResponse(outcome);
  }

  if (req.method === "POST" && parts.length === 6 && parts[4] === "tool-approvals") {
    const toolCallId = parts[5] as string;
    if (!id || !toolCallId) {
      return badRequest("Tool approval requires both chatId and tool call id.");
    }
    const body = await readJsonObject(req);
    if (body instanceof Response) return body;
    if (typeof body["approved"] !== "boolean") {
      return badRequest("Tool approval requires an approved boolean.");
    }
    const edited = body["editedArguments"];
    if (edited !== undefined && typeof edited !== "string") {
      return badRequest("editedArguments must be a string.");
    }
    const outcome = resolveToolApproval(
      toolCallId,
      body["approved"],
      typeof edited === "string" ? edited : undefined,
      id,
    );
    if (outcome === "not_found") {
      return jsonResponse({ error: "No tool approval is pending." }, 404);
    }
    if (outcome === "chat_mismatch") {
      return jsonResponse({ error: "Tool approval does not belong to this chat." }, 409);
    }
    return jsonResponse({ success: true });
  }

  return null;
}
