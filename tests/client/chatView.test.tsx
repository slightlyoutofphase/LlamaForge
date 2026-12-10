/**
 * @packageDocumentation
 * Tests for the chat view and input bar component rendering.
 */

import { afterEach, beforeEach, describe, expect, it, mock } from "bun:test";
import type { ChatMessage } from "@shared/types";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { StrictMode, type ReactNode } from "react";
import { InputBar } from "../../src/client/components/chat/InputBar";
import { useAppStore } from "../../src/client/store";
import { asFetch, ggufDisplayMetadata } from "../fixtures";

/**
 * Router link stand-in for the chat view tests.
 *
 * @param children - Link contents.
 * @returns An anchor the chat view can render without a router.
 */
function ChatViewLink({ children }: { children?: ReactNode }) {
  return <a href="#test">{children}</a>;
}

/**
 * Router outlet stand-in for the chat view tests.
 *
 * @returns A placeholder outlet.
 */
function ChatViewOutlet() {
  return <div data-testid="outlet">Mock Outlet</div>;
}

mock.module("react-dropzone", () => ({
  useDropzone: () => ({
    getRootProps: () => ({}),
    getInputProps: () => ({}),
    isDragActive: false,
    open: () => {},
  }),
}));

mock.module("@tanstack/react-router", () => ({
  useParams: () => ({ chatId: "chat-loop-1" }),
  useNavigate: () => mock(),
  useLocation: () => ({ pathname: "/chat/chat-loop-1" }),
  Link: ChatViewLink,
  Outlet: ChatViewOutlet,
}));

const inferencePreset = {
  id: "qwen-default",
  name: "Qwen Default",
  sourceModelPath: "/models/qwen.gguf",
  isDefault: true,
  temperature: 0.7,
  topK: 40,
  topP: 0.9,
  minP: 0.05,
  repeatPenalty: 1.1,
  repeatLastN: 64,
  typicalP: 1,
  presencePenalty: 0,
  frequencyPenalty: 0,
  mirostat: 0,
  mirostatTau: 5,
  mirostatEta: 0.1,
  dynaTempRange: 0,
  dynaTempExponent: 1,
  seed: -1,
  maxTokens: -1,
  stopStrings: [],
  toolCallsEnabled: false,
  tools: [],
  structuredOutput: undefined,
  createdAt: 1,
  updatedAt: 1,
};

describe("InputBar component", () => {
  afterEach(() => {
    cleanup();
  });

  it("renders textarea correctly", async () => {
    render(<InputBar onSend={() => {}} onStop={() => {}} isActive={true} isGenerating={false} />);
    const textarea = await screen.findByPlaceholderText("Type your message...");
    expect(textarea).not.toBeNull();
  });
});

describe("ChatView inference preset bind", () => {
  let originalFetch: typeof global.fetch;
  let putCount: number;
  let ChatView: typeof import("../../src/client/components/chat/ChatView").ChatView;

  beforeEach(async () => {
    originalFetch = global.fetch;
    putCount = 0;
    global.fetch = asFetch(
      mock((input, init) => {
        const url = typeof input === "string" ? input : input.url;
        const method = (init?.method ?? "GET").toUpperCase();
        if (method === "PUT" && String(url).includes("/api/chats/")) {
          putCount += 1;
          return new Promise((resolve) => {
            setTimeout(() => {
              resolve(
                new Response(JSON.stringify({ success: true }), {
                  status: 200,
                  headers: { "Content-Type": "application/json" },
                }),
              );
            }, 25);
          });
        }
        if (String(url).includes("/api/presets/inference")) {
          return Promise.resolve(
            new Response(JSON.stringify([inferencePreset]), {
              status: 200,
              headers: { "Content-Type": "application/json" },
            }),
          );
        }
        if (String(url).includes("/api/presets/system") || String(url).includes("/api/settings")) {
          return Promise.resolve(
            new Response(JSON.stringify(String(url).includes("/api/settings") ? {} : []), {
              status: 200,
              headers: { "Content-Type": "application/json" },
            }),
          );
        }
        return Promise.resolve(
          new Response(JSON.stringify({}), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }),
    );

    useAppStore.setState({
      currentChatId: "chat-loop-1",
      currentChatMetadata: {
        name: "New Chat",
        systemPresetId: null,
        inferencePresetId: null,
      },
      messages: [],
      totalMessages: 0,
      isGenerating: false,
      isWaitingForToolApproval: false,
      isConnected: true,
      serverStatus: "running",
      loadedModel: {
        publisher: "test",
        modelName: "Qwen Test",
        primaryPath: "/models/qwen.gguf",
      },
      errorMessage: null,
      loadChat: mock().mockResolvedValue(undefined),
      sendMessage: mock().mockResolvedValue(undefined),
      stopGeneration: mock(),
      unloadChat: mock(),
    });

    const imported = await import("../../src/client/components/chat/ChatView");
    ChatView = imported.ChatView;
  });

  afterEach(() => {
    cleanup();
    global.fetch = originalFetch;
  });

  it("persists the resolved inference preset once for a new chat instead of looping PUTs", async () => {
    const queryClient = new QueryClient({
      defaultOptions: {
        queries: { retry: false },
        mutations: { retry: false },
      },
    });

    await act(async () => {
      render(
        <StrictMode>
          <QueryClientProvider client={queryClient}>
            <ChatView />
          </QueryClientProvider>
        </StrictMode>,
      );
    });

    await waitFor(() => {
      expect(putCount).toBeGreaterThanOrEqual(1);
    });
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 150));
    });

    expect(putCount).toBe(1);
    expect(useAppStore.getState().currentChatMetadata?.inferencePresetId).toBe("qwen-default");
  });
});

/**
 * Builds a minimal chat message for ChatView tests.
 *
 * @param overrides - Fields to apply on top of the default user-message fixture.
 * @returns A complete {@link ChatMessage}.
 */
function testMessage(
  overrides: Partial<ChatMessage> & Pick<ChatMessage, "id" | "role">,
): ChatMessage {
  return {
    chatId: "chat-loop-1",
    content: overrides.content ?? "hello.",
    rawContent: overrides.rawContent ?? overrides.content ?? "hello.",
    position: overrides.position ?? 1,
    createdAt: overrides.createdAt ?? 1,
    ...overrides,
  };
}

/**
 * Renders ChatView and drains the first React Query + effect cycle.
 *
 * Preset and settings queries resolve after the initial paint. Waiting here
 * keeps those ChatView updates inside Testing Library's `act` boundary.
 *
 * @param ChatView - Chat workspace component under test.
 * @returns No return value.
 */
async function renderChatView(
  ChatView: typeof import("../../src/client/components/chat/ChatView").ChatView,
): Promise<void> {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false },
    },
  });
  await act(async () => {
    render(
      <QueryClientProvider client={queryClient}>
        <ChatView />
      </QueryClientProvider>,
    );
    await Promise.resolve();
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
}

/**
 * Drains microtasks and one macrotask inside `act`.
 *
 * ChatView click handlers such as edit-save kick off promises (`onEdit`,
 * mutate, then `setIsEditing(false)`) that otherwise resolve after `act`
 * returns and warn that ChatView/MessageBubble updated without wrapping.
 *
 * @returns No return value.
 */
async function flushReactUpdates(): Promise<void> {
  await act(async () => {
    await Promise.resolve();
    await Promise.resolve();
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
}

describe("pending prompt regeneration helpers", () => {
  let getPendingPromptMessage: typeof import("../../src/client/components/chat/ChatView").getPendingPromptMessage;
  let regenerationRequiresBranch: typeof import("../../src/client/components/chat/ChatView").regenerationRequiresBranch;
  let messagesKeptForInPlaceRegenerate: typeof import("../../src/client/components/chat/ChatView").messagesKeptForInPlaceRegenerate;
  let messagesRemainingAfterDelete: typeof import("../../src/client/components/chat/ChatView").messagesRemainingAfterDelete;
  let totalMessagesAfterDrop: typeof import("../../src/client/components/chat/ChatView").totalMessagesAfterDrop;

  beforeEach(async () => {
    const imported = await import("../../src/client/components/chat/ChatView");
    getPendingPromptMessage = imported.getPendingPromptMessage;
    regenerationRequiresBranch = imported.regenerationRequiresBranch;
    messagesKeptForInPlaceRegenerate = imported.messagesKeptForInPlaceRegenerate;
    messagesRemainingAfterDelete = imported.messagesRemainingAfterDelete;
    totalMessagesAfterDrop = imported.totalMessagesAfterDrop;
  });
  it("treats a trailing user message as a pending prompt", () => {
    const user = testMessage({ id: "u1", role: "user" });
    expect(getPendingPromptMessage([user])?.id).toBe("u1");
  });

  it("ignores a trailing assistant reply", () => {
    expect(
      getPendingPromptMessage([
        testMessage({ id: "u1", role: "user" }),
        testMessage({ id: "a1", role: "assistant", content: "hi", position: 2, createdAt: 2 }),
      ]),
    ).toBeUndefined();
  });

  it("walks back past trailing tool rows to the last non-tool turn", () => {
    const pending = getPendingPromptMessage([
      testMessage({ id: "u1", role: "user" }),
      testMessage({
        id: "t1",
        role: "tool",
        content: "result",
        position: 2,
        createdAt: 2,
        toolCallId: "call-1",
      }),
    ]);
    expect(pending?.id).toBe("u1");
  });

  it("regenerates in place when no later user turn exists", () => {
    const messages = [
      testMessage({ id: "u1", role: "user" }),
      testMessage({ id: "a1", role: "assistant", content: "hi", position: 2, createdAt: 2 }),
    ];
    expect(regenerationRequiresBranch(messages, "u1")).toBe(false);
    expect(regenerationRequiresBranch(messages, "a1")).toBe(false);
    expect(regenerationRequiresBranch([testMessage({ id: "u1", role: "user" })], "u1")).toBe(false);
  });

  it("keeps only the user turn when regenerating in place", () => {
    const messages = [
      testMessage({ id: "u1", role: "user" }),
      testMessage({ id: "a1", role: "assistant", content: "old", position: 2, createdAt: 2 }),
      testMessage({ id: "a2", role: "assistant", content: "also old", position: 3, createdAt: 3 }),
    ];
    expect(messagesKeptForInPlaceRegenerate(messages, "u1").map((message) => message.id)).toEqual([
      "u1",
    ]);
    expect(messagesKeptForInPlaceRegenerate(messages, "a1").map((message) => message.id)).toEqual([
      "u1",
    ]);
    expect(messagesKeptForInPlaceRegenerate(messages, "a2").map((message) => message.id)).toEqual([
      "u1",
    ]);
  });

  it("drops the deleted message and every subsequent row", () => {
    const messages = [
      testMessage({ id: "u1", role: "user" }),
      testMessage({ id: "a1", role: "assistant", content: "hi", position: 2, createdAt: 2 }),
    ];
    expect(messagesRemainingAfterDelete(messages, "a1").map((message) => message.id)).toEqual([
      "u1",
    ]);
    expect(messagesRemainingAfterDelete(messages, "u1")).toEqual([]);
    expect(messagesRemainingAfterDelete(messages, "missing").map((message) => message.id)).toEqual([
      "u1",
      "a1",
    ]);
  });

  it("preserves unloaded older rows when dropping from the visible window", () => {
    expect(totalMessagesAfterDrop(600, 500, 499)).toBe(599);
    expect(totalMessagesAfterDrop(2, 2, 1)).toBe(1);
    expect(totalMessagesAfterDrop(0, 0, 0)).toBe(0);
  });

  it("branches when a later user turn would be discarded", () => {
    const messages = [
      testMessage({ id: "u1", role: "user" }),
      testMessage({ id: "a1", role: "assistant", content: "hi", position: 2, createdAt: 2 }),
      testMessage({ id: "u2", role: "user", content: "again", position: 3, createdAt: 3 }),
    ];
    expect(regenerationRequiresBranch(messages, "u1")).toBe(true);
    expect(regenerationRequiresBranch(messages, "a1")).toBe(true);
    expect(regenerationRequiresBranch(messages, "u2")).toBe(false);
  });
});

describe("ChatView generate response after deleted assistant reply", () => {
  let originalFetch: typeof global.fetch;
  let regenerateUrls: string[];
  let ChatView: typeof import("../../src/client/components/chat/ChatView").ChatView;

  beforeEach(async () => {
    originalFetch = global.fetch;
    regenerateUrls = [];
    global.fetch = asFetch(
      mock((input, init) => {
        const url = typeof input === "string" ? input : input.url;
        const method = (init?.method ?? "GET").toUpperCase();
        if (method === "POST" && String(url).includes("/regenerate")) {
          regenerateUrls.push(String(url));
          return Promise.resolve(
            new Response(JSON.stringify({ messageId: "a-new" }), {
              status: 200,
              headers: { "Content-Type": "application/json" },
            }),
          );
        }
        if (String(url).includes("/api/presets/inference")) {
          return Promise.resolve(
            new Response(JSON.stringify([inferencePreset]), {
              status: 200,
              headers: { "Content-Type": "application/json" },
            }),
          );
        }
        if (String(url).includes("/api/presets/system") || String(url).includes("/api/settings")) {
          return Promise.resolve(
            new Response(JSON.stringify(String(url).includes("/api/settings") ? {} : []), {
              status: 200,
              headers: { "Content-Type": "application/json" },
            }),
          );
        }
        return Promise.resolve(
          new Response(JSON.stringify({}), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }),
    );

    useAppStore.setState({
      currentChatId: "chat-loop-1",
      currentChatMetadata: {
        name: "New Chat",
        systemPresetId: null,
        inferencePresetId: "qwen-default",
      },
      messages: [testMessage({ id: "u1", role: "user", content: "hello." })],
      totalMessages: 1,
      isGenerating: false,
      isWaitingForToolApproval: false,
      isConnected: true,
      serverStatus: "running",
      loadedModel: {
        publisher: "test",
        modelName: "Qwen Test",
        primaryPath: "/models/qwen.gguf",
      },
      errorMessage: null,
      loadChat: mock().mockResolvedValue(undefined),
      sendMessage: mock().mockResolvedValue(undefined),
      stopGeneration: mock(),
      unloadChat: mock(),
    });

    const imported = await import("../../src/client/components/chat/ChatView");
    ChatView = imported.ChatView;
  });

  afterEach(() => {
    cleanup();
    global.fetch = originalFetch;
  });

  it("shows a generate-response control when the last message is a user turn", async () => {
    await renderChatView(ChatView);

    expect(screen.getByTestId("generate-response")).toBeTruthy();
    expect(screen.getByTitle("Generate response")).toBeTruthy();
  });

  it("hides the generate-response control when an assistant reply is already present", async () => {
    useAppStore.setState({
      messages: [
        testMessage({ id: "u1", role: "user", content: "hello." }),
        testMessage({
          id: "a1",
          role: "assistant",
          content: "Hi there.",
          position: 2,
          createdAt: 2,
        }),
      ],
      totalMessages: 2,
    });

    await renderChatView(ChatView);

    expect(screen.queryByTestId("generate-response")).toBeNull();
    expect(screen.getByTitle("Regenerate")).toBeTruthy();
  });

  it("posts an in-place regenerate when the generate-response control is used", async () => {
    await renderChatView(ChatView);

    await act(async () => {
      fireEvent.click(screen.getByTestId("generate-response"));
    });

    await waitFor(() => {
      expect(regenerateUrls.some((url) => url.includes("/api/chats/chat-loop-1/regenerate"))).toBe(
        true,
      );
    });
    expect(regenerateUrls.some((url) => url.includes("branch-and-regenerate"))).toBe(false);
  });
});

describe("ChatView in-place message actions", () => {
  let originalFetch: typeof global.fetch;
  let originalConfirm: typeof window.confirm;
  let regenerateUrls: string[];
  let deleteUrls: string[];
  let ChatView: typeof import("../../src/client/components/chat/ChatView").ChatView;

  beforeEach(async () => {
    originalFetch = global.fetch;
    originalConfirm = window.confirm;
    window.confirm = () => true;
    regenerateUrls = [];
    deleteUrls = [];
    global.fetch = asFetch(
      mock((input, init) => {
        const url = typeof input === "string" ? input : input.url;
        const method = (init?.method ?? "GET").toUpperCase();
        if (method === "POST" && String(url).includes("/regenerate")) {
          regenerateUrls.push(String(url));
          return Promise.resolve(
            new Response(JSON.stringify({ messageId: "a-new" }), {
              status: 200,
              headers: { "Content-Type": "application/json" },
            }),
          );
        }
        if (method === "DELETE" && String(url).includes("/messages/")) {
          deleteUrls.push(String(url));
          return Promise.resolve(
            new Response(JSON.stringify({ success: true }), {
              status: 200,
              headers: { "Content-Type": "application/json" },
            }),
          );
        }
        if (String(url).includes("/api/presets/inference")) {
          return Promise.resolve(
            new Response(JSON.stringify([inferencePreset]), {
              status: 200,
              headers: { "Content-Type": "application/json" },
            }),
          );
        }
        if (String(url).includes("/api/presets/system") || String(url).includes("/api/settings")) {
          return Promise.resolve(
            new Response(JSON.stringify(String(url).includes("/api/settings") ? {} : []), {
              status: 200,
              headers: { "Content-Type": "application/json" },
            }),
          );
        }
        if (method === "GET" && String(url).includes("/api/chats/chat-loop-1")) {
          return Promise.resolve(
            new Response(
              JSON.stringify({
                id: "chat-loop-1",
                name: "New Chat",
                messages: [testMessage({ id: "u1", role: "user", content: "hello." })],
                totalMessages: 1,
              }),
              { status: 200, headers: { "Content-Type": "application/json" } },
            ),
          );
        }
        return Promise.resolve(
          new Response(JSON.stringify({}), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }),
    );

    useAppStore.setState({
      currentChatId: "chat-loop-1",
      currentChatMetadata: {
        name: "New Chat",
        systemPresetId: null,
        inferencePresetId: "qwen-default",
      },
      messages: [
        testMessage({ id: "u1", role: "user", content: "hello." }),
        testMessage({
          id: "a1",
          role: "assistant",
          content: "Hi there.",
          position: 2,
          createdAt: 2,
        }),
      ],
      totalMessages: 2,
      isGenerating: false,
      isWaitingForToolApproval: false,
      isConnected: true,
      serverStatus: "running",
      loadedModel: {
        publisher: "test",
        modelName: "Qwen Test",
        primaryPath: "/models/qwen.gguf",
      },
      errorMessage: null,
      loadChat: mock().mockResolvedValue(undefined),
      sendMessage: mock().mockResolvedValue(undefined),
      stopGeneration: mock(),
      unloadChat: mock(),
    });

    const imported = await import("../../src/client/components/chat/ChatView");
    ChatView = imported.ChatView;
  });

  afterEach(() => {
    cleanup();
    global.fetch = originalFetch;
    window.confirm = originalConfirm;
  });

  it("keeps the existing assistant in place for swipe regeneration before posting regenerate", async () => {
    await renderChatView(ChatView);

    await act(async () => {
      fireEvent.click(screen.getByTitle("Regenerate"));
    });

    await waitFor(() => {
      expect(regenerateUrls.some((url) => url.includes("/api/chats/chat-loop-1/regenerate"))).toBe(
        true,
      );
    });
    expect(regenerateUrls.some((url) => url.includes("branch-and-regenerate"))).toBe(false);
    expect(useAppStore.getState().messages.map((message) => message.id)).toEqual(["u1", "a1"]);
    expect(useAppStore.getState().isGenerating).toBe(true);
  });

  it("drops an assistant locally when its delete action is used", async () => {
    await renderChatView(ChatView);

    await act(async () => {
      const deleteButtons = screen.getAllByTitle("Delete this and subsequent");
      const assistantDelete = deleteButtons[deleteButtons.length - 1];
      if (!assistantDelete) throw new Error("expected an assistant delete button");
      fireEvent.click(assistantDelete);
    });

    await waitFor(() => {
      expect(deleteUrls.some((url) => url.endsWith("/messages/a1"))).toBe(true);
    });
    expect(useAppStore.getState().messages.map((message) => message.id)).toEqual(["u1"]);
  });

  it("does not drop messages locally when delete returns 404", async () => {
    global.fetch = asFetch(
      mock((input, init) => {
        const url = typeof input === "string" ? input : input.url;
        const method = (init?.method ?? "GET").toUpperCase();
        if (method === "DELETE" && String(url).includes("/messages/")) {
          deleteUrls.push(String(url));
          return Promise.resolve(
            new Response(JSON.stringify({ error: "Message not found" }), {
              status: 404,
              headers: { "Content-Type": "application/json" },
            }),
          );
        }
        if (String(url).includes("/api/presets/inference")) {
          return Promise.resolve(
            new Response(JSON.stringify([inferencePreset]), {
              status: 200,
              headers: { "Content-Type": "application/json" },
            }),
          );
        }
        if (String(url).includes("/api/presets/system") || String(url).includes("/api/settings")) {
          return Promise.resolve(
            new Response(JSON.stringify(String(url).includes("/api/settings") ? {} : []), {
              status: 200,
              headers: { "Content-Type": "application/json" },
            }),
          );
        }
        return Promise.resolve(
          new Response(JSON.stringify({}), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }),
    );

    await renderChatView(ChatView);

    await act(async () => {
      const deleteButtons = screen.getAllByTitle("Delete this and subsequent");
      const assistantDelete = deleteButtons[deleteButtons.length - 1];
      if (!assistantDelete) throw new Error("expected an assistant delete button");
      fireEvent.click(assistantDelete);
    });

    await waitFor(() => {
      expect(deleteUrls.some((url) => url.endsWith("/messages/a1"))).toBe(true);
    });
    expect(useAppStore.getState().messages.map((message) => message.id)).toEqual(["u1", "a1"]);
  });

  it("patches assistant text in the store after a successful edit save", async () => {
    await renderChatView(ChatView);

    const editButtons = screen.getAllByTitle("Edit");
    const assistantEdit = editButtons[editButtons.length - 1];
    if (!assistantEdit) throw new Error("expected an assistant edit button");
    await act(async () => {
      fireEvent.click(assistantEdit);
    });
    await act(async () => {
      fireEvent.change(screen.getByTestId("message-edit-textarea"), {
        target: { value: "Corrected assistant reply." },
      });
    });

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /save/i }));
    });
    await flushReactUpdates();

    await waitFor(() => {
      expect(useAppStore.getState().messages.find((message) => message.id === "a1")?.content).toBe(
        "Corrected assistant reply.",
      );
    });
  });

  it("saves an in-place user edit then regenerates without branching", async () => {
    await renderChatView(ChatView);

    const editButtons = screen.getAllByTitle("Edit");
    const userEdit = editButtons[0];
    if (!userEdit) throw new Error("expected a user edit button");
    await act(async () => {
      fireEvent.click(userEdit);
    });
    await act(async () => {
      fireEvent.change(screen.getByTestId("message-edit-textarea"), {
        target: { value: "Transcribe the audio attachment." },
      });
    });

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /save/i }));
    });
    await flushReactUpdates();

    await waitFor(() => {
      expect(regenerateUrls.some((url) => url.endsWith("/api/chats/chat-loop-1/regenerate"))).toBe(
        true,
      );
    });
    expect(regenerateUrls.some((url) => url.includes("branch-and-edit"))).toBe(false);
    expect(useAppStore.getState().messages.map((message) => message.id)).toEqual(["u1"]);
    expect(useAppStore.getState().messages[0]?.content).toBe("Transcribe the audio attachment.");
    expect(useAppStore.getState().isGenerating).toBe(true);
  });

  it("locks generating immediately when continuing the last assistant", async () => {
    await renderChatView(ChatView);

    await act(async () => {
      fireEvent.click(screen.getByTitle("Continue generation"));
    });

    expect(useAppStore.getState().isGenerating).toBe(true);
  });
});

describe("ChatView preset menus", () => {
  let originalFetch: typeof global.fetch;
  let ChatView: typeof import("../../src/client/components/chat/ChatView").ChatView;

  beforeEach(async () => {
    originalFetch = global.fetch;
    global.fetch = asFetch(
      mock((input, init) => {
        const url = typeof input === "string" ? input : input.url;
        const method = (init?.method ?? "GET").toUpperCase();
        if (method === "PUT" && String(url).includes("/api/chats/")) {
          return Promise.resolve(
            new Response(JSON.stringify({ success: true }), {
              status: 200,
              headers: { "Content-Type": "application/json" },
            }),
          );
        }
        if (String(url).includes("/api/presets/inference")) {
          return Promise.resolve(
            new Response(
              JSON.stringify([
                inferencePreset,
                {
                  ...inferencePreset,
                  id: "standard",
                  name: "Standard",
                  sourceModelPath: undefined,
                  isDefault: false,
                },
                {
                  ...inferencePreset,
                  id: "foreign",
                  name: "Foreign Gemma Preset",
                  sourceModelPath: "/models/other.gguf",
                  isDefault: false,
                },
              ]),
              { status: 200, headers: { "Content-Type": "application/json" } },
            ),
          );
        }
        if (String(url).includes("/api/presets/system")) {
          return Promise.resolve(
            new Response(
              JSON.stringify([
                {
                  id: "sys-long",
                  name: "A very long system prompt preset name that must stay readable",
                  content: "Be concise.",
                },
              ]),
              { status: 200, headers: { "Content-Type": "application/json" } },
            ),
          );
        }
        if (String(url).includes("/api/settings")) {
          return Promise.resolve(
            new Response(JSON.stringify({}), {
              status: 200,
              headers: { "Content-Type": "application/json" },
            }),
          );
        }
        return Promise.resolve(
          new Response(JSON.stringify({}), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }),
    );

    useAppStore.setState({
      currentChatId: "chat-loop-1",
      currentChatMetadata: {
        name: "New Chat",
        systemPresetId: "sys-long",
        inferencePresetId: "qwen-default",
      },
      messages: [],
      totalMessages: 0,
      isGenerating: false,
      isWaitingForToolApproval: false,
      isConnected: true,
      serverStatus: "running",
      loadedModel: {
        publisher: "test",
        modelName: "Gemma-4-E4B-FineTuneB-Q8_0",
        primaryPath: "/models/qwen.gguf",
      },
      errorMessage: null,
      loadChat: mock().mockResolvedValue(undefined),
      sendMessage: mock().mockResolvedValue(undefined),
      stopGeneration: mock(),
      unloadChat: mock(),
    });

    const imported = await import("../../src/client/components/chat/ChatView");
    ChatView = imported.ChatView;
  });

  afterEach(() => {
    cleanup();
    global.fetch = originalFetch;
  });

  it("shows inference presets for the loaded model and lets long names wrap", async () => {
    await renderChatView(ChatView);

    const modelButton = screen.getByRole("button", { name: /Gemma-4-E4B-FineTuneB-Q8_0/ });
    const modelLabel = modelButton.querySelector("span");
    expect(modelLabel?.className).toContain("break-words");
    expect(modelLabel?.className ?? "").not.toContain("max-w-[200px]");
    expect(modelButton.className).toContain("min-w-0");

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /Inf:/ }));
    });

    const menu = screen.getByTestId("inference-preset-menu");
    expect(menu.className).toContain("left-4");
    expect(menu.className).toContain("right-4");
    expect(menu.className).not.toContain("w-48");
    expect(menu.textContent).toContain("Qwen Default");
    expect(menu.textContent).toContain("Standard");
    expect(menu.textContent).not.toContain("Foreign Gemma Preset");

    const presetButton = [...menu.querySelectorAll("button")].find((button) =>
      button.textContent?.includes("Qwen Default"),
    );
    expect(presetButton?.className).toContain("break-words");
    expect(presetButton?.className ?? "").not.toContain("truncate");

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /Sys:/ }));
    });
    const systemMenu = screen.getByTestId("system-preset-menu");
    expect(systemMenu.textContent).toContain(
      "A very long system prompt preset name that must stay readable",
    );
    expect(systemMenu.className).not.toContain("w-48");
  });

  it("renders live prefill progress and transitions to predicted token count above the composer", async () => {
    useAppStore.setState({
      isGenerating: true,
      generationStats: {
        tokensCached: 256,
        promptTokens: 12696,
        tokensEvaluated: 12696,
        promptProgressProcessed: 4096,
        promptProgressTotal: 12696,
        contextSize: 32768,
      },
    });

    await renderChatView(ChatView);
    expect(screen.getByText(/Prompt: 4,096 \/ 12,696 tokens/)).toBeTruthy();
    expect(screen.getByText(/Tokens Cached: 256/)).toBeTruthy();

    await act(async () => {
      useAppStore.setState({
        generationStats: {
          tokensCached: 256,
          promptTokens: 12696,
          tokensEvaluated: 12696,
          totalPredicted: 17,
          contextSize: 32768,
        },
      });
    });
    expect(screen.getByText(/Predicted: 17 tokens/)).toBeTruthy();
    expect(screen.queryByText(/Prompt: 4,096 \/ 12,696 tokens/)).toBeNull();
  });

  it("shows live LoRA scale popover in header, updates scales without reload, and hides vision indicator when loadMmproj is false", async () => {
    let postedLoraPayload: unknown = null;
    const originalFetch = globalThis.fetch;
    globalThis.fetch = asFetch(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      if (url.includes("/api/server/lora-adapters") && (!init?.method || init.method === "GET")) {
        return new Response(
          JSON.stringify([{ id: 0, path: "D:\\Models\\sompoa-lora.gguf", scale: 0.8 }]),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/server/lora-adapters") && init?.method === "POST") {
        postedLoraPayload = JSON.parse(String(init.body));
        return new Response(
          JSON.stringify([{ id: 0, path: "D:\\Models\\sompoa-lora.gguf", scale: 0.5 }]),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("[]", { status: 200, headers: { "Content-Type": "application/json" } });
    });

    useAppStore.setState({
      serverStatus: "running",
      loadedModel: {
        publisher: "google",
        modelName: "Gemma 4 26B",
        primaryPath: "D:\\Models\\gemma4-26b.gguf",
        metadata: ggufDisplayMetadata({
          name: "Gemma 4 26B",
          architecture: "gemma4",
          hasVisionEncoder: true,
        }),
      },
      loadedConfig: {
        modelPath: "D:\\Models\\gemma4-26b.gguf",
        loadMmproj: false,
        loraAdapters: [{ path: "D:\\Models\\sompoa-lora.gguf", scale: 0.8, enabled: true }],
      } as any,
    });

    try {
      await renderChatView(ChatView);

      expect(screen.queryByTitle("Vision Capable")).toBeNull();

      const loraBtn = await screen.findByRole("button", { name: "Live LoRA Scales" });
      expect(loraBtn.textContent).toContain("LoRA (1)");

      await act(async () => {
        fireEvent.click(loraBtn);
      });
      expect(screen.getByTestId("live-lora-menu")).toBeTruthy();

      const scaleInput = screen.getByLabelText("sompoa-lora") as HTMLInputElement;
      fireEvent.change(scaleInput, { target: { value: "0.5" } });
      fireEvent.blur(scaleInput);

      await act(async () => {
        fireEvent.click(screen.getByRole("button", { name: "Apply Scales" }));
      });
      expect(postedLoraPayload).toEqual({ adapters: [{ id: 0, scale: 0.5 }] });
      expect(await screen.findByText("Applied.")).toBeTruthy();
      expect(useAppStore.getState().loadedConfig?.loraAdapters?.[0]?.scale).toBe(0.5);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it("opens Quick Tune popover in header and saves updated Temperature, Min-P, and Thinking", async () => {
    let putInferenceBody: Record<string, unknown> | null = null;
    const originalFetch = globalThis.fetch;
    const quickInfPreset = {
      id: "inf-quick",
      name: "Standard",
      isDefault: true,
      temperature: 0.8,
      topK: 40,
      topP: 0.95,
      minP: 0.05,
      topNSigma: -1,
      thinkingEnabled: true,
      reasoningBudget: -1,
      repeatPenalty: 1.1,
      repeatLastN: 64,
      typicalP: 1,
      presencePenalty: 0,
      frequencyPenalty: 0,
      mirostat: 0 as const,
      mirostatTau: 5,
      mirostatEta: 0.1,
      dynaTempRange: 0,
      dynaTempExponent: 1,
      seed: -1,
      maxTokens: -1,
      stopStrings: [],
      toolCallsEnabled: false,
      tools: [],
      structuredOutput: undefined,
      createdAt: 1,
      updatedAt: 1,
    };

    globalThis.fetch = asFetch(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      if (url.includes("/api/presets/inference/inf-quick") && init?.method === "PUT") {
        putInferenceBody = JSON.parse(String(init.body)) as Record<string, unknown>;
        return new Response(JSON.stringify({ success: true }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/api/presets/inference")) {
        return new Response(JSON.stringify([quickInfPreset]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/api/settings")) {
        return new Response(JSON.stringify({}), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response("[]", { status: 200, headers: { "Content-Type": "application/json" } });
    });

    try {
      await renderChatView(ChatView);

      const tuneBtn = await screen.findByRole("button", { name: "Quick tune sampling" });
      expect(tuneBtn.textContent).toContain("T 0.80");

      await act(async () => {
        fireEvent.click(tuneBtn);
      });
      expect(screen.getByTestId("quick-tune-menu")).toBeTruthy();

      fireEvent.change(screen.getByLabelText(/Temperature/i), { target: { value: "1.1" } });
      fireEvent.change(screen.getByLabelText(/Min-P/i), { target: { value: "0.08" } });
      fireEvent.click(screen.getByLabelText(/Thinking \/ CoT/i));

      await act(async () => {
        fireEvent.click(screen.getByRole("button", { name: "Apply" }));
      });
      await waitFor(() => {
        expect(putInferenceBody).not.toBeNull();
      });
      const body = putInferenceBody as Record<string, unknown> | null;
      if (!body) throw new Error("expected PUT inference payload");
      expect(body["temperature"]).toBe(1.1);
      expect(body["minP"]).toBe(0.08);
      expect(body["thinkingEnabled"]).toBe(false);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it("virtualizes long transcripts (> 30 messages) without mounting every row", async () => {
    const manyMessages: ChatMessage[] = Array.from({ length: 60 }, (_, idx) =>
      testMessage({
        id: `msg-${idx}`,
        role: idx % 2 === 0 ? "user" : "assistant",
        content: `Transcript entry ${idx}`,
        position: idx + 1,
        createdAt: idx + 1,
      }),
    );
    useAppStore.setState({
      messages: manyMessages,
      historicalMessages: manyMessages,
      streamingTailMessage: null,
      totalMessages: manyMessages.length,
    });

    await renderChatView(ChatView);

    const renderedBubbles = screen.getAllByTestId("message-bubble-shell");
    expect(renderedBubbles.length).toBeGreaterThan(0);
    expect(renderedBubbles.length).toBeLessThan(manyMessages.length);
  });
});
