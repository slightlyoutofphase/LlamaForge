/**
 * @packageDocumentation
 * Component for individual message bubbles in the chat log.
 * Handles markdown rendering, tool call cards, thinking blocks, and message action toolbars.
 */

import "katex/dist/katex.min.css";
import "highlight.js/styles/github-dark.css";
import { Check, ChevronLeft, ChevronRight, FileText, Loader2, X } from "lucide-react";
import React, { memo, useCallback, useEffect, useRef, useState } from "react";
import { isExtractedVideoAudioAttachment } from "../../../shared/extractedAudio";
import { isThinkingTraceLive } from "../../../shared/thinkingDisplay";
import { type ParsedToolCall, parseToolCallsJson } from "../../../shared/toolCalls";
import type { ChatMessage } from "../../../shared/types";
import { useAppStore } from "../../store";
import { SAFE_MARKDOWN_COMPONENTS, StreamingMarkdown, useThrottledValue } from "./markdownPipeline";
import { MessageActions } from "./MessageActions";
import { ResponseStatusBar } from "./ResponseStatusBar";
import { ThinkingBlock } from "./ThinkingBlock";
import { ToolCard } from "./ToolCard";

export { SAFE_MARKDOWN_COMPONENTS };

const STREAMING_MARKDOWN_INTERVAL_MS = 200;

/**
 * Memoized assistant Markdown renderer so toggling unrelated bubble state
 * (e.g. locking/unlocking `MessageActions` when `isGenerating` flips) never
 * re-parses Markdown on historical bubbles.
 *
 * @param props - Throttled Markdown content and streaming state.
 * @returns Rendered Markdown body with an adjacent streaming cursor when active.
 */
const AssistantMarkdownBody = React.memo(function AssistantMarkdownBody({
  content,
  isStreaming,
}: {
  content: string;
  isStreaming: boolean;
}) {
  return (
    <div className="prose max-w-none prose-p:leading-relaxed prose-pre:bg-[#11111b] prose-pre:border prose-pre:border-[var(--color-border)] prose-pre:rounded-xl">
      <StreamingMarkdown content={content} isStreaming={isStreaming} highlight={true} />
      {isStreaming ? (
        <span
          aria-hidden="true"
          data-testid="streaming-cursor"
          className="inline-block ml-0.5 align-baseline animate-pulse select-none">
          {"\u2588"}
        </span>
      ) : null}
    </div>
  );
});

/**
 * Copies text using the clipboard API, falling back to a hidden textarea when
 * `navigator.clipboard` is unavailable (non-secure HTTP origins).
 *
 * @param text - Text to place on the clipboard.
 * @returns Whether the copy succeeded.
 */
async function copyTextToClipboard(text: string): Promise<boolean> {
  try {
    if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Fall through to the execCommand fallback.
  }

  try {
    const textarea = document.createElement("textarea");
    textarea.value = text;
    textarea.setAttribute("readonly", "");
    textarea.style.position = "fixed";
    textarea.style.left = "-9999px";
    document.body.appendChild(textarea);
    textarea.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(textarea);
    return ok;
  } catch {
    return false;
  }
}

/**
 * Compares two message metric payloads to avoid unnecessary rerenders.
 *
 * @param prev - Previous metrics object associated with the message.
 * @param next - Next metrics object associated with the message.
 * @returns `true` when both metric objects are effectively identical.
 */
function hasSameMetrics(prev: ChatMessage["metrics"], next: ChatMessage["metrics"]): boolean {
  if (prev === next) return true;
  if (!prev || !next) return !prev && !next;

  return (
    prev.predictedTokens === next.predictedTokens &&
    prev.tokensPerSecond === next.tokensPerSecond &&
    prev.promptTokens === next.promptTokens &&
    prev.promptTokensPerSecond === next.promptTokensPerSecond &&
    prev.cachedPromptTokens === next.cachedPromptTokens &&
    prev.evaluatedPromptTokens === next.evaluatedPromptTokens &&
    prev.generationMs === next.generationMs &&
    prev.promptMs === next.promptMs &&
    prev.thinkingDurationMs === next.thinkingDurationMs &&
    prev.stopReason === next.stopReason &&
    prev.draftTokens === next.draftTokens &&
    prev.draftTokensAccepted === next.draftTokensAccepted
  );
}

/**
 * Compares two attachment lists to determine whether the rendered attachments changed.
 *
 * @param prev - Previous attachment list for the message.
 * @param next - Next attachment list for the message.
 * @returns `true` when both attachment lists contain the same attachment metadata.
 */
function hasSameAttachments(
  prev: ChatMessage["attachments"],
  next: ChatMessage["attachments"],
): boolean {
  if (prev === next) return true;
  if (!prev || !next) return !prev && !next;
  if (prev.length !== next.length) return false;

  return prev.every((attachment, index) => {
    const nextAttachment = next[index];
    return (
      attachment?.id === nextAttachment?.id &&
      attachment?.messageId === nextAttachment?.messageId &&
      attachment?.mimeType === nextAttachment?.mimeType &&
      attachment?.filePath === nextAttachment?.filePath &&
      attachment?.fileName === nextAttachment?.fileName &&
      attachment?.virBudget === nextAttachment?.virBudget &&
      attachment?.textTruncated === nextAttachment?.textTruncated &&
      attachment?.createdAt === nextAttachment?.createdAt
    );
  });
}

/**
 * Compares the tool-result entries relevant to a single message so unrelated
 * tool results later in the transcript do not invalidate memoized historical bubbles.
 *
 * @param toolCallsJson - Raw tool-call JSON on the message.
 * @param prevMap - Previous map of toolCallId to tool-result message.
 * @param nextMap - Next map of toolCallId to tool-result message.
 * @returns `true` when every tool call on this message has the same result entry.
 */
function hasSameToolResults(
  toolCallsJson: string | undefined,
  parsedToolCalls: readonly ParsedToolCall[] | null | undefined,
  prevMap: ReadonlyMap<string, ChatMessage> | undefined,
  nextMap: ReadonlyMap<string, ChatMessage> | undefined,
): boolean {
  if (prevMap === nextMap) return true;
  if (!toolCallsJson) return true;
  const calls = parsedToolCalls !== undefined ? parsedToolCalls : parseToolCallsJson(toolCallsJson);
  if (!calls || calls.length === 0) return true;
  return calls.every((call) => prevMap?.get(call.id) === nextMap?.get(call.id));
}

/**
 * Encodes each segment of a relative attachment path for safe inclusion in `/api/attachments/...` URLs.
 *
 * @param filePath - Stored relative attachment path.
 * @returns Path with each segment percent-encoded while preserving `/` separators.
 */
export function encodeAttachmentPath(filePath: string): string {
  return filePath
    .replace(/\\/g, "/")
    .split("/")
    .map((segment) => encodeURIComponent(segment))
    .join("/");
}

/**
 * Resolves the HTTP URL used by an inline video player, or omits it while
 * llama-server needs exclusive access to the same on-disk file.
 *
 * @param filePath - Stored attachment path relative to the app data root.
 * @param isGenerating - Whether a completion is currently reading media from disk.
 * @returns Attachment URL, or `undefined` so the player does not open the file.
 */
export function resolveVideoAttachmentSrc(
  filePath: string,
  isGenerating: boolean,
): string | undefined {
  if (isGenerating) return undefined;
  return `/api/attachments/${encodeAttachmentPath(filePath)}`;
}

/**
 * Resolves the plaintext that should seed the in-place message editor.
 *
 * Assistant bubbles often mount while `content` is still empty (thinking tokens
 * first, then the visible reply). The editor must read the latest message text
 * when edit mode starts, not the value captured on first mount.
 *
 * @param message - Message being edited.
 * @returns Visible message text for the editor.
 */
export function resolveEditableMessageContent(message: ChatMessage): string {
  if (message.content.length > 0) return message.content;
  if (message.thinkingContent && /\S/.test(message.thinkingContent)) return "";
  return message.rawContent || "";
}

/**
 * Isolated video attachment player that subscribes to `isGenerating` only when a
 * message actually carries a video attachment, keeping non-video bubbles free of
 * store subscriptions.
 *
 * @param props - Attachment file path relative to the app data root.
 * @returns Inline video element whose `src` is omitted during active generation.
 */
const VideoAttachment = memo(function VideoAttachment({ filePath }: { filePath: string }) {
  const isGenerating = useAppStore((state) => state.isGenerating);
  const videoSrc = resolveVideoAttachmentSrc(filePath, isGenerating);
  return (
    <video
      {...(videoSrc ? { src: videoSrc } : {})}
      controls
      playsInline
      preload="none"
      data-testid="chat-video-attachment"
      className="max-h-32 rounded-xl border border-[var(--color-border)] object-contain bg-black/20">
      <track kind="captions" label="No captions available" />
    </video>
  );
});

/**
 * Isolated footer leaf containing swipe controls and {@link MessageActions}.
 *
 * Subscribing to `isGenerating` and `isSyncingHistory` here prevents historical
 * {@link MessageBubble} shells from re-rendering whenever generation starts or stops.
 *
 * @param props - Message identity, role, swipe metadata, and action callbacks.
 * @returns The rendered footer toolbar row.
 */
const BubbleFooterActions = memo(function BubbleFooterActions({
  messageId,
  role,
  swipeCount,
  activeSwipeIndex,
  isSwitchingSwipe,
  onCopy,
  onEdit,
  onBranch,
  onRegenerate,
  onContinue,
  onDeleteSingle,
  onDelete,
  onSwitchSwipe,
}: {
  messageId: string;
  role: ChatMessage["role"];
  swipeCount: number;
  activeSwipeIndex: number;
  isSwitchingSwipe: boolean;
  onCopy: () => void;
  onEdit: () => void;
  onBranch: (id: string) => void;
  onRegenerate: (id: string) => void;
  onContinue: (id: string) => void;
  onDeleteSingle?: ((id: string) => void) | undefined;
  onDelete: (id: string) => void;
  onSwitchSwipe?: ((id: string, delta: -1 | 1) => void) | undefined;
}) {
  const isGenerating = useAppStore((state) => state.isGenerating);
  const isSyncingHistory = useAppStore((state) => state.isSyncingHistory);
  const locked = isGenerating || isSyncingHistory || isSwitchingSwipe;

  const handleBranch = useCallback(() => onBranch(messageId), [messageId, onBranch]);
  const handleRegenerate = useCallback(() => onRegenerate(messageId), [messageId, onRegenerate]);
  const handleContinue = useCallback(() => onContinue(messageId), [messageId, onContinue]);
  const handleDeleteSingle = useCallback(
    () => onDeleteSingle?.(messageId),
    [messageId, onDeleteSingle],
  );
  const handleDelete = useCallback(() => onDelete(messageId), [messageId, onDelete]);

  return (
    <div
      className={`mt-2 flex items-center gap-2 max-w-[85%] ${role === "user" ? "ml-auto justify-end" : "justify-start"}`}>
      {role === "assistant" && swipeCount > 1 && onSwitchSwipe && (
        <div
          data-testid="swipe-controls"
          className="inline-flex items-center gap-0.5 bg-[var(--color-bg)]/95 border border-[var(--color-border)] rounded-lg p-0.5 shadow-sm text-xs font-mono text-[var(--color-text-secondary)]">
          <button
            type="button"
            aria-label="Previous response"
            title="Previous response"
            disabled={locked || activeSwipeIndex <= 0}
            onClick={() => onSwitchSwipe(messageId, -1)}
            className="p-1 rounded hover:bg-[var(--color-surface)] hover:text-[var(--color-text-primary)] disabled:opacity-30 disabled:pointer-events-none">
            <ChevronLeft size={13} />
          </button>
          <span className="px-1.5 select-none">
            {activeSwipeIndex + 1} / {swipeCount}
          </span>
          <button
            type="button"
            aria-label="Next response"
            title="Next response"
            disabled={locked || activeSwipeIndex >= swipeCount - 1}
            onClick={() => onSwitchSwipe(messageId, 1)}
            className="p-1 rounded hover:bg-[var(--color-surface)] hover:text-[var(--color-text-primary)] disabled:opacity-30 disabled:pointer-events-none">
            <ChevronRight size={13} />
          </button>
        </div>
      )}
      <MessageActions
        role={role}
        locked={locked}
        onCopy={onCopy}
        onEdit={onEdit}
        onBranch={handleBranch}
        onRegenerate={
          role === "assistant" || (role === "user" && !isGenerating) ? handleRegenerate : undefined
        }
        onContinue={role === "assistant" ? handleContinue : undefined}
        onDeleteSingle={onDeleteSingle ? handleDeleteSingle : undefined}
        onDelete={handleDelete}
      />
    </div>
  );
});

/**
 * Isolated leaf indicator shown above an empty streaming assistant bubble while
 * `llama-server` is still evaluating prompt / multimodal tokens (`prompt_progress`).
 * Subscribing to `generationStats` here avoids re-rendering historical bubbles.
 *
 * @returns Compact prefill progress pill, or `null` when generation has started.
 */
function PrefillStatusIndicator() {
  const generationStats = useAppStore((s) => s.generationStats);
  const total = generationStats?.promptProgressTotal;
  const processed = generationStats?.promptProgressProcessed ?? 0;
  const hasProgress =
    generationStats?.totalPredicted === undefined && typeof total === "number" && total > 0;
  if (!hasProgress) return null;
  const pct = Math.min(100, Math.round((processed / total) * 100));
  return (
    <div
      data-testid="prefill-progress-indicator"
      className="mb-2 inline-flex items-center gap-2 rounded-lg border border-[var(--color-border)] bg-[var(--color-surface)]/50 px-3 py-1.5 font-mono text-xs text-[var(--color-text-muted)]">
      <Loader2 size={12} className="animate-spin text-[var(--color-accent)] shrink-0" />
      <span>
        Processing prompt ({processed.toLocaleString()} / {total.toLocaleString()} tokens · {pct}%)
      </span>
    </div>
  );
}

/**
 * Props for {@link MessageBubble}.
 */
interface MessageBubbleProps {
  /** The message object to display. */
  message: ChatMessage;
  /** The selected visual style for the rendered bubble. */
  bubbleStyle?: "bubble" | "flat" | "compact";
  /** Whether this message is currently being streamed/written by the assistant. */
  isStreaming?: boolean;
  /** Pre-parsed assistant tool calls from the parent transcript cache, avoiding duplicate JSON.parse. */
  parsedToolCalls?: readonly ParsedToolCall[] | null | undefined;
  /** Precomputed map from `toolCallId` to its tool-result message. */
  toolResultsByCallId?: ReadonlyMap<string, ChatMessage>;
  /** Whether this message is the latest assistant message in the chat. */
  isLatestAssistant?: boolean;
  /** Active tool call ID awaiting user approval for this message (`"__any__"` when unspecified), or `null`. */
  activePendingToolCallId?: string | null;
  /** Callback triggered when the user saves an edit to their own or assistant's message. */
  onEdit: (id: string, newContent: string) => void | Promise<void>;
  /** Callback to branch the chat history from this message. */
  onBranch: (id: string) => void;
  /** Callback to generate or regenerate the assistant response for this turn. */
  onRegenerate: (id: string) => void;
  /** Callback to continue a truncated assistant response. */
  onContinue: (id: string) => void;
  /** Callback to delete only this message while keeping subsequent messages. */
  onDeleteSingle?: ((id: string) => void) | undefined;
  /** Callback to delete this message and subsequent. */
  onDelete: (id: string) => void;
  /** Callback to navigate assistant response swipes (`-1` for previous, `1` for next). */
  onSwitchSwipe?: ((id: string, delta: -1 | 1) => void) | undefined;
  /** Whether a swipe switch request is currently in flight. */
  isSwitchingSwipe?: boolean | undefined;
}

/**
 * Renders a chat message with role-specific styling.
 * Supports Markdown (GFM, Math), image/audio attachments, thinking blocks, and interactive tool calls.
 *
 * @param props - Component props.
 * @returns React functional component.
 */
export const MessageBubble = React.memo(
  /**
   * Renders a single chat message bubble, its attachments, and any tool-call affordances.
   *
   * @param props - Message bubble props controlling content, style, and message actions.
   * @returns The rendered message bubble element.
   */
  function MessageBubble({
    message,
    bubbleStyle = "bubble",
    isStreaming,
    parsedToolCalls,
    toolResultsByCallId,
    isLatestAssistant,
    activePendingToolCallId,
    onEdit,
    onBranch,
    onRegenerate,
    onContinue,
    onDeleteSingle,
    onDelete,
    onSwitchSwipe,
    isSwitchingSwipe = false,
  }: MessageBubbleProps) {
    const [isEditing, setIsEditing] = useState(false);
    const [isSavingEdit, setIsSavingEdit] = useState(false);
    const [editContent, setEditContent] = useState(() => resolveEditableMessageContent(message));

    const toolCalls = React.useMemo(
      () =>
        parsedToolCalls !== undefined ? parsedToolCalls : parseToolCallsJson(message.toolCallsJson),
      [message.toolCallsJson, parsedToolCalls],
    );

    const textareaRef = useRef<HTMLTextAreaElement>(null);
    const hasThinking = Boolean(message.thinkingContent && /\S/.test(message.thinkingContent));
    const renderedContent = message.content || (hasThinking ? "" : message.rawContent) || "";
    const markdownContent = useThrottledValue(
      renderedContent,
      STREAMING_MARKDOWN_INTERVAL_MS,
      Boolean(isStreaming),
    );
    const metrics = message.metrics;
    const messageRef = useRef(message);
    messageRef.current = message;
    const renderedContentRef = useRef(renderedContent);
    renderedContentRef.current = renderedContent;
    const toolCallsRef = useRef(toolCalls);
    toolCallsRef.current = toolCalls;
    const handleApproveToolCall = useCallback(
      (id: string, args?: string) =>
        useAppStore.getState().approveToolCall(message.id, id, true, args),
      [message.id],
    );
    const handleRejectToolCall = useCallback(
      (id: string) => useAppStore.getState().approveToolCall(message.id, id, false),
      [message.id],
    );
    const wrapperSpacingClass = bubbleStyle === "compact" ? "my-3" : "my-6";
    const bubbleClassName =
      bubbleStyle === "compact"
        ? message.role === "user"
          ? "max-w-[85%] rounded-2xl px-4 py-3 shadow-sm text-sm bg-[var(--color-surface-elevated)] border border-[var(--color-border)] text-[var(--color-text-primary)]"
          : "max-w-[85%] rounded-2xl px-3 py-2 text-sm bg-[var(--color-surface)]/50 border border-[var(--color-border)] text-[var(--color-text-primary)]"
        : bubbleStyle === "flat"
          ? message.role === "user"
            ? "max-w-[85%] rounded-lg px-4 py-3 shadow-sm text-base bg-[var(--color-surface-elevated)] border border-[var(--color-border)] text-[var(--color-text-primary)]"
            : "max-w-[85%] rounded-lg px-4 py-3 text-base border border-[var(--color-border)] bg-[var(--color-surface)]/40 text-[var(--color-text-primary)]"
          : message.role === "user"
            ? "max-w-[85%] rounded-3xl p-5 shadow-sm text-base bg-[var(--color-surface-elevated)] border border-[var(--color-border)] text-[var(--color-text-primary)] rounded-tr-sm"
            : "max-w-[85%] rounded-3xl p-5 shadow-sm text-base bg-transparent text-[var(--color-text-primary)] rounded-tl-sm";

    useEffect(() => {
      if (isEditing && textareaRef.current) {
        textareaRef.current.focus();
        textareaRef.current.setSelectionRange(
          textareaRef.current.value.length,
          textareaRef.current.value.length,
        );
      }
    }, [isEditing]);

    /**
     * Enters in-place edit mode, seeding the textarea from the latest message text.
     *
     * @returns No return value.
     */
    const beginEditing = useCallback(() => {
      if (toolCallsRef.current && toolCallsRef.current.length > 0) {
        if (
          !window.confirm(
            "WARNING: This message contains resolved tool calls. Editing it will invalidate downstream tool bindings. Continue?",
          )
        ) {
          return;
        }
      }
      setEditContent(resolveEditableMessageContent(messageRef.current));
      setIsEditing(true);
    }, []);

    /**
     * Copies the visible message content to the clipboard.
     *
     * @returns No return value.
     */
    const handleCopy = useCallback(() => {
      void copyTextToClipboard(renderedContentRef.current).then((copied) => {
        if (!copied) {
          useAppStore
            .getState()
            .addNotification("Copy failed. Clipboard access is unavailable.", "error");
        }
      });
    }, []);

    /**
     * Persists an edited message when the edited content changed.
     *
     * @returns No return value.
     */
    const saveEdit = () => {
      if (isSavingEdit) return;
      const next = editContent.trim();
      const previous = resolveEditableMessageContent(message).trim();
      if (next === previous) {
        setIsEditing(false);
        return;
      }
      setIsSavingEdit(true);
      void Promise.resolve(onEdit(message.id, next))
        .then(() => {
          setIsEditing(false);
        })
        .catch(() => {
          // Stay in edit mode; ChatView already surfaced the failure.
        })
        .finally(() => {
          setIsSavingEdit(false);
        });
    };

    return (
      <div
        className={`group relative flex flex-col ${message.role === "user" ? "items-end" : "items-start"} ${wrapperSpacingClass}`}>
        <div
          className={`text-xs uppercase tracking-widest font-bold text-[var(--color-text-muted)] mb-1 ${message.role === "user" ? "mr-1" : "ml-1"}`}>
          {message.role}
        </div>

        {message.attachments && message.attachments.length > 0 && (
          <div
            className={`flex flex-wrap gap-2 max-w-[85%] ${message.role === "user" ? "ml-auto justify-end" : "justify-start"} mb-2`}>
            {message.attachments.map((att) => {
              if (isExtractedVideoAudioAttachment(att)) return null;
              if (att.filePath && att.mimeType.startsWith("image/")) {
                return (
                  <img
                    key={att.id}
                    src={`/api/attachments/${encodeAttachmentPath(att.filePath)}`}
                    alt={att.fileName}
                    loading="lazy"
                    decoding="async"
                    className="max-h-32 rounded-xl border border-[var(--color-border)] object-contain bg-black/20"
                    referrerPolicy="no-referrer"
                  />
                );
              }
              if (att.filePath && att.mimeType.startsWith("audio/")) {
                return (
                  <audio
                    key={att.id}
                    src={`/api/attachments/${encodeAttachmentPath(att.filePath)}`}
                    controls
                    preload="none"
                    className="h-10 border border-[var(--color-border)] rounded-full">
                    <track kind="captions" />
                  </audio>
                );
              }
              if (att.filePath && att.mimeType.startsWith("video/")) {
                return <VideoAttachment key={att.id} filePath={att.filePath} />;
              }
              if (att.filePath) {
                return (
                  <a
                    key={att.id}
                    href={`/api/attachments/${encodeAttachmentPath(att.filePath)}`}
                    target="_blank"
                    rel="noopener noreferrer"
                    title={`Open ${att.fileName}`}
                    className="px-3 py-2 border border-[var(--color-border)] bg-[var(--color-surface-elevated)] hover:border-[var(--color-accent)] text-[var(--color-text-secondary)] hover:text-[var(--color-text-primary)] transition-colors rounded-lg shadow-sm text-xs flex items-center gap-2">
                    <FileText size={14} className="shrink-0 text-[var(--color-accent)]" />
                    <span className="truncate max-w-[260px]">{att.fileName}</span>
                    {att.textTruncated ? (
                      <span
                        data-testid="attachment-truncated"
                        className="text-[var(--color-text-muted)]">
                        {" "}
                        (truncated)
                      </span>
                    ) : null}
                  </a>
                );
              }
              return (
                <div
                  key={att.id}
                  className="px-3 py-2 border border-[var(--color-border)] bg-[var(--color-surface-elevated)] text-[var(--color-text-muted)] rounded-lg shadow-sm text-xs flex items-center gap-2">
                  <FileText size={14} className="shrink-0" />
                  <span className="truncate max-w-[260px]">{att.fileName}</span>
                  {att.textTruncated ? (
                    <span data-testid="attachment-truncated"> (truncated)</span>
                  ) : null}
                </div>
              );
            })}
          </div>
        )}

        {isEditing ? (
          <div className="w-full max-w-[85%] border border-[var(--color-accent)] rounded-2xl bg-[var(--color-surface-elevated)] p-2">
            <textarea
              ref={textareaRef}
              data-testid="message-edit-textarea"
              aria-label="Edit message"
              value={editContent}
              onChange={(e) => setEditContent(e.target.value)}
              className="w-full bg-transparent resize-none border-none outline-none text-[var(--color-text-primary)] min-h-[100px] font-sans"
              onKeyDown={(e) => {
                if (e.key === "Escape") {
                  setIsEditing(false);
                  setEditContent(resolveEditableMessageContent(message));
                } else if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
                  saveEdit();
                }
              }}
            />
            <div className="flex justify-end gap-2 mt-2">
              <button
                type="button"
                onClick={() => {
                  setIsEditing(false);
                  setEditContent(resolveEditableMessageContent(message));
                }}
                className="px-3 py-1.5 text-xs font-semibold rounded hover:bg-[var(--color-surface)] text-[var(--color-text-muted)] flex items-center">
                <X size={14} className="mr-1" /> Cancel
              </button>
              <button
                type="button"
                onClick={saveEdit}
                disabled={isSavingEdit}
                className="px-3 py-1.5 text-xs font-semibold rounded bg-[var(--color-accent)] text-white flex items-center hover:opacity-90 disabled:opacity-50">
                <Check size={14} className="mr-1" /> Save
              </button>
            </div>
          </div>
        ) : (
          <>
            {message.role === "assistant" &&
              Boolean(isStreaming) &&
              !renderedContent &&
              !hasThinking &&
              !(toolCalls && toolCalls.length > 0) && <PrefillStatusIndicator />}
            {message.role === "assistant" && hasThinking && (
              <ThinkingBlock
                messageId={message.id}
                content={message.thinkingContent ?? ""}
                isLive={isThinkingTraceLive(
                  !!isStreaming,
                  message.thinkingContent,
                  message.content,
                  Boolean(toolCalls && toolCalls.length > 0),
                  metrics?.thinkingDurationMs,
                )}
                durationMs={metrics?.thinkingDurationMs}
              />
            )}
            {(message.role !== "user" ||
              renderedContent.length > 0 ||
              !(message.attachments && message.attachments.length > 0)) && (
              <div
                data-bubble-style={bubbleStyle}
                data-testid="message-bubble-shell"
                className={bubbleClassName}>
                {message.role === "user" ? (
                  <div data-testid="user-message-text" className="whitespace-pre-wrap break-words">
                    {renderedContent}
                  </div>
                ) : (
                  <AssistantMarkdownBody
                    content={markdownContent}
                    isStreaming={Boolean(isStreaming)}
                  />
                )}
              </div>
            )}
            {message.role === "assistant" && metrics && !isStreaming && (
              <ResponseStatusBar metrics={metrics} />
            )}
          </>
        )}

        {toolCalls &&
          Array.isArray(toolCalls) &&
          toolCalls.map((tc) => {
            const precomputedResult = toolResultsByCallId
              ? (toolResultsByCallId.get(tc.id) ?? null)
              : undefined;
            const precomputedPending =
              isLatestAssistant !== undefined && activePendingToolCallId !== undefined
                ? Boolean(
                    isLatestAssistant &&
                    activePendingToolCallId !== null &&
                    (activePendingToolCallId === "__any__" || activePendingToolCallId === tc.id),
                  )
                : undefined;
            return (
              <ToolCard
                key={tc.id}
                messageId={message.id}
                toolCall={tc}
                resultMsg={precomputedResult}
                isLatestAssistant={isLatestAssistant}
                isPendingApproval={precomputedPending}
                onApprove={handleApproveToolCall}
                onReject={handleRejectToolCall}
              />
            );
          })}

        {!isEditing && (
          <BubbleFooterActions
            messageId={message.id}
            role={message.role}
            swipeCount={message.swipes?.length ?? 0}
            activeSwipeIndex={message.activeSwipeIndex ?? 0}
            isSwitchingSwipe={isSwitchingSwipe}
            onCopy={handleCopy}
            onEdit={beginEditing}
            onBranch={onBranch}
            onRegenerate={onRegenerate}
            onContinue={onContinue}
            onDeleteSingle={onDeleteSingle}
            onDelete={onDelete}
            onSwitchSwipe={onSwitchSwipe}
          />
        )}
      </div>
    );
  },
  (prev, next) => {
    return (
      prev.message.id === next.message.id &&
      prev.message.role === next.message.role &&
      prev.message.content === next.message.content &&
      prev.message.rawContent === next.message.rawContent &&
      prev.message.thinkingContent === next.message.thinkingContent &&
      hasSameAttachments(prev.message.attachments, next.message.attachments) &&
      hasSameMetrics(prev.message.metrics, next.message.metrics) &&
      prev.message.toolCallsJson === next.message.toolCallsJson &&
      prev.message.activeSwipeIndex === next.message.activeSwipeIndex &&
      (prev.message.swipes?.length ?? 0) === (next.message.swipes?.length ?? 0) &&
      prev.message.swipes === next.message.swipes &&
      hasSameToolResults(
        next.message.toolCallsJson,
        next.parsedToolCalls,
        prev.toolResultsByCallId,
        next.toolResultsByCallId,
      ) &&
      prev.isStreaming === next.isStreaming &&
      prev.isLatestAssistant === next.isLatestAssistant &&
      prev.activePendingToolCallId === next.activePendingToolCallId &&
      prev.bubbleStyle === next.bubbleStyle &&
      prev.isSwitchingSwipe === next.isSwitchingSwipe &&
      prev.onEdit === next.onEdit &&
      prev.onBranch === next.onBranch &&
      prev.onRegenerate === next.onRegenerate &&
      prev.onContinue === next.onContinue &&
      prev.onDeleteSingle === next.onDeleteSingle &&
      prev.onDelete === next.onDelete &&
      prev.onSwitchSwipe === next.onSwitchSwipe
    );
  },
);
