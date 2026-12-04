/**
 * @packageDocumentation
 * Tests for tool-call cards, including argument editing after delayed payloads.
 */

import { afterEach, describe, expect, it, mock } from "bun:test";
import type { ChatMessage } from "@shared/types";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { ToolCard } from "../../src/client/components/chat/ToolCard";
import { useAppStore } from "../../src/client/store";
import { asFetch } from "../fixtures";

const assistantMessage: ChatMessage = {
  id: "asst-1",
  chatId: "c1",
  role: "assistant",
  content: "Using a tool",
  rawContent: "Using a tool",
  position: 1,
  createdAt: 1,
};

/**
 * Enables the ToolCard action row so Edit / Approve controls are visible.
 *
 * @returns No return value.
 */
function enableToolApproval() {
  useAppStore.setState({
    isWaitingForToolApproval: true,
    messages: [assistantMessage],
  });
}

describe("ToolCard", () => {
  afterEach(() => {
    cleanup();
    useAppStore.setState({
      isWaitingForToolApproval: false,
      pendingToolCallId: null,
      messages: [],
      notifications: [],
      currentChatId: null,
    });
  });

  it("shows arguments that arrived after the card first mounted", () => {
    enableToolApproval();
    const toolCall = {
      id: "tc-1",
      type: "function" as const,
      function: { name: "calculate", arguments: "" },
    };

    const view = render(
      <ToolCard messageId="asst-1" toolCall={toolCall} onApprove={() => {}} onReject={() => {}} />,
    );

    expect(screen.getByTestId("tool-args-preview").textContent).toBe("");

    view.rerender(
      <ToolCard
        messageId="asst-1"
        toolCall={{
          ...toolCall,
          function: { name: "calculate", arguments: '{"expression":"2+2"}' },
        }}
        onApprove={() => {}}
        onReject={() => {}}
      />,
    );

    expect(screen.getByTestId("tool-args-preview").textContent).toBe('{"expression":"2+2"}');
  });

  it("seeds the argument editor from the latest payload on first edit", () => {
    enableToolApproval();
    const toolCall = {
      id: "tc-1",
      type: "function" as const,
      function: { name: "calculate", arguments: "" },
    };

    const view = render(
      <ToolCard messageId="asst-1" toolCall={toolCall} onApprove={() => {}} onReject={() => {}} />,
    );

    view.rerender(
      <ToolCard
        messageId="asst-1"
        toolCall={{
          ...toolCall,
          function: { name: "calculate", arguments: '{"expression":"1+1"}' },
        }}
        onApprove={() => {}}
        onReject={() => {}}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: /edit/i }));
    const editor = screen.getByTestId("tool-args-editor") as HTMLTextAreaElement;
    expect(editor.value).toBe('{"expression":"1+1"}');
  });

  it("restores original arguments when argument editing is cancelled", () => {
    enableToolApproval();
    render(
      <ToolCard
        messageId="asst-1"
        toolCall={{
          id: "tc-1",
          type: "function",
          function: { name: "calculate", arguments: '{"expression":"2+2"}' },
        }}
        onApprove={() => {}}
        onReject={() => {}}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: /edit/i }));
    fireEvent.change(screen.getByTestId("tool-args-editor"), {
      target: { value: '{"expression":"9+9"}' },
    });
    fireEvent.click(screen.getByRole("button", { name: /cancel edit/i }));

    expect(screen.getByTestId("tool-args-preview").textContent).toBe('{"expression":"2+2"}');
  });

  it("shows a notification and keeps the buttons when approval fails", async () => {
    const originalFetch = globalThis.fetch;
    globalThis.fetch = asFetch(
      mock(
        async () =>
          new Response(JSON.stringify({ error: "No tool approval is pending." }), {
            status: 404,
            headers: { "Content-Type": "application/json" },
          }),
      ),
    );
    useAppStore.setState({
      isWaitingForToolApproval: true,
      currentChatId: "c1",
      messages: [assistantMessage],
      notifications: [],
    });
    render(
      <ToolCard
        messageId="asst-1"
        toolCall={{
          id: "tc-1",
          type: "function",
          function: { name: "calculate", arguments: "{}" },
        }}
        onApprove={(id, args) => {
          void useAppStore.getState().approveToolCall("asst-1", id, true, args);
        }}
        onReject={() => {}}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: /approve/i }));
    await waitFor(() => {
      expect(
        useAppStore.getState().notifications.some((note) => note.message.includes("pending")),
      ).toBe(true);
    });
    expect(screen.getByRole("button", { name: /approve/i })).toBeDefined();
    expect(screen.getByText("Awaiting Action")).toBeDefined();
    globalThis.fetch = originalFetch;
  });

  it("omits editedArguments on plain approval and prevents double clicks while submitting", async () => {
    let release: () => void = () => {};
    const calls: Array<{ id: string; args: string | undefined }> = [];
    const onApprove = mock((id: string, args?: string) => {
      calls.push({ id, args });
      return new Promise<void>((resolve) => {
        release = resolve;
      });
    });
    useAppStore.setState({
      isWaitingForToolApproval: true,
      currentChatId: "c1",
      messages: [assistantMessage],
    });
    render(
      <ToolCard
        messageId="asst-1"
        toolCall={{
          id: "tc-lock",
          type: "function",
          function: { name: "calculate", arguments: '{"expression":"2+2"}' },
        }}
        onApprove={onApprove}
        onReject={() => {}}
      />,
    );

    const approveBtn = screen.getByRole("button", { name: /approve/i });
    fireEvent.click(approveBtn);
    fireEvent.click(approveBtn);
    expect(onApprove).toHaveBeenCalledTimes(1);
    expect(calls[0]).toEqual({ id: "tc-lock", args: undefined });
    expect((approveBtn as HTMLButtonElement).disabled).toBe(true);

    await act(async () => {
      release();
      await Promise.resolve();
    });
    expect((approveBtn as HTMLButtonElement).disabled).toBe(false);
  });

  it("activates Approve/Reject only for the tool call matching pendingToolCallId (H4)", () => {
    useAppStore.setState({
      isWaitingForToolApproval: true,
      pendingToolCallId: "tc-1",
      messages: [assistantMessage],
    });
    render(
      <div>
        <ToolCard
          messageId="asst-1"
          toolCall={{
            id: "tc-1",
            type: "function",
            function: { name: "firstTool", arguments: "{}" },
          }}
          onApprove={() => {}}
          onReject={() => {}}
        />
        <ToolCard
          messageId="asst-1"
          toolCall={{
            id: "tc-2",
            type: "function",
            function: { name: "secondTool", arguments: "{}" },
          }}
          onApprove={() => {}}
          onReject={() => {}}
        />
      </div>,
    );

    expect(screen.getAllByRole("button", { name: /approve/i })).toHaveLength(1);
    expect(screen.getByText("Awaiting Action")).toBeTruthy();
    expect(screen.getByText("Incomplete")).toBeTruthy();
  });

  it("stays in edit mode and preserves edited arguments when onApprove fails (M21)", async () => {
    enableToolApproval();
    const onApprove = mock(async () => false);
    render(
      <ToolCard
        messageId="asst-1"
        toolCall={{
          id: "tc-edit-fail",
          type: "function",
          function: { name: "calculate", arguments: '{"expression":"1+1"}' },
        }}
        onApprove={onApprove}
        onReject={() => {}}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: /edit/i }));
    const editor = screen.getByTestId("tool-args-editor") as HTMLTextAreaElement;
    fireEvent.change(editor, { target: { value: '{"expression":"42*2"}' } });

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /save & execute/i }));
      await Promise.resolve();
    });

    expect(onApprove).toHaveBeenCalledWith("tc-edit-fail", '{"expression":"42*2"}');
    const stillEditing = screen.getByTestId("tool-args-editor") as HTMLTextAreaElement;
    expect(stillEditing.value).toBe('{"expression":"42*2"}');
  });
});
