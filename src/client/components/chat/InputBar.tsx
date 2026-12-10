/**
 * @packageDocumentation
 * Provides the main chat input bar, handling file uploads and text entry.
 */

import { Bot, Loader2, Paperclip, Plus, Send, X } from "lucide-react";
import type React from "react";
import { memo, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { useDropzone } from "react-dropzone";
import { useAppStore } from "../../store";

interface PendingAttachment {
  id: string;
  file: File;
  previewUrl: string | null;
}

const MAX_COMPOSER_FILES = 5;
const MAX_COMPOSER_FILE_BYTES = 10 * 1024 * 1024;
const MAX_STORED_DRAFTS = 100;
const DRAFTS_STORAGE_KEY = "llamaforge:composer-drafts";
const DRAFT_PERSIST_DEBOUNCE_MS = 300;
const MAX_COMPOSER_TEXTAREA_HEIGHT_PX = 200;

/** Bounded in-memory LRU cache of unsent text drafts keyed by conversation id. */
const composerDrafts = new Map<string, string>();
let hydratedDraftsFromStorage = false;
let pendingDraftPersistTimer: ReturnType<typeof setTimeout> | null = null;
let draftLifecycleHooksInstalled = false;

/**
 * Installs one-time `visibilitychange` and `pagehide` flush listeners so a
 * debounced draft write is never lost when switching tabs or closing the page.
 *
 * @returns No return value.
 */
function ensureDraftLifecycleHooks(): void {
  if (draftLifecycleHooksInstalled || typeof window === "undefined") return;
  draftLifecycleHooksInstalled = true;
  const flushIfHidden = () => {
    if (typeof document === "undefined" || document.visibilityState === "hidden") {
      flushPendingDraftPersist();
    }
  };
  window.addEventListener("pagehide", flushPendingDraftPersist);
  if (typeof document !== "undefined") {
    document.addEventListener("visibilitychange", flushIfHidden);
  }
}

/**
 * Flushes any queued debounced draft persistence to `sessionStorage` immediately.
 *
 * @returns No return value.
 */
function flushPendingDraftPersist(): void {
  if (pendingDraftPersistTimer === null) return;
  clearTimeout(pendingDraftPersistTimer);
  pendingDraftPersistTimer = null;
  persistDraftsToStorage();
}

/**
 * Schedules a trailing debounced `sessionStorage` write for composer drafts so
 * fast typing does not serialize up to 100 drafts on every keystroke.
 *
 * @returns No return value.
 */
function scheduleDraftPersist(): void {
  ensureDraftLifecycleHooks();
  if (pendingDraftPersistTimer !== null) {
    clearTimeout(pendingDraftPersistTimer);
  }
  pendingDraftPersistTimer = setTimeout(() => {
    pendingDraftPersistTimer = null;
    persistDraftsToStorage();
  }, DRAFT_PERSIST_DEBOUNCE_MS);
}

/**
 * Hydrates unsent composer drafts from `sessionStorage` once per page session.
 *
 * @returns No return value.
 */
function ensureDraftsHydrated(): void {
  if (hydratedDraftsFromStorage) return;
  hydratedDraftsFromStorage = true;
  try {
    const raw = window.sessionStorage?.getItem(DRAFTS_STORAGE_KEY);
    if (!raw) return;
    const parsed: unknown = JSON.parse(raw);
    if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) return;
    for (const [id, text] of Object.entries(parsed as Record<string, unknown>)) {
      if (typeof text === "string" && text.length > 0 && composerDrafts.size < MAX_STORED_DRAFTS) {
        composerDrafts.set(id, text);
      }
    }
  } catch {
    // Storage may be unavailable in restricted or test environments.
  }
}

/**
 * Persists the current composer draft map to `sessionStorage` on a best-effort basis.
 *
 * @returns No return value.
 */
function persistDraftsToStorage(): void {
  try {
    const obj: Record<string, string> = {};
    for (const [id, text] of composerDrafts.entries()) {
      obj[id] = text;
    }
    window.sessionStorage?.setItem(DRAFTS_STORAGE_KEY, JSON.stringify(obj));
  } catch {
    // Ignore quota or storage errors.
  }
}

/**
 * Reads the saved unsent text draft for a conversation.
 *
 * @param conversationId - Active chat id.
 * @returns Stored draft text, or an empty string when none exists.
 */
function readComposerDraft(conversationId: string | undefined): string {
  if (!conversationId) return "";
  ensureDraftsHydrated();
  return composerDrafts.get(conversationId) ?? "";
}

/**
 * Stores or clears the unsent text draft for a conversation.
 *
 * @param conversationId - Active chat id.
 * @param text - Current composer text.
 * @returns No return value.
 */
function writeComposerDraft(conversationId: string | undefined, text: string): void {
  if (!conversationId) return;
  ensureDraftsHydrated();
  composerDrafts.delete(conversationId);
  if (text.length > 0) {
    composerDrafts.set(conversationId, text);
    while (composerDrafts.size > MAX_STORED_DRAFTS) {
      const oldestKey = composerDrafts.keys().next().value;
      if (oldestKey === undefined) break;
      composerDrafts.delete(oldestKey);
    }
  }
  scheduleDraftPersist();
}

/**
 * Removes any saved unsent composer draft for the given chat id (e.g. after send or delete).
 *
 * @param conversationId - Chat id whose draft should be cleared.
 * @returns No return value.
 */
export function clearComposerDraft(conversationId: string | undefined): void {
  if (!conversationId) return;
  ensureDraftsHydrated();
  if (composerDrafts.delete(conversationId)) {
    if (pendingDraftPersistTimer !== null) {
      clearTimeout(pendingDraftPersistTimer);
      pendingDraftPersistTimer = null;
    }
    persistDraftsToStorage();
  }
}

/**
 * Clears all stored unsent composer drafts (primarily for test isolation).
 *
 * @returns No return value.
 */
export function clearAllComposerDrafts(): void {
  if (pendingDraftPersistTimer !== null) {
    clearTimeout(pendingDraftPersistTimer);
    pendingDraftPersistTimer = null;
  }
  composerDrafts.clear();
  hydratedDraftsFromStorage = true;
  try {
    window.sessionStorage?.removeItem(DRAFTS_STORAGE_KEY);
  } catch {
    // Ignore storage errors.
  }
}
/** Stable MIME allowlist passed to `useDropzone` so renders never churn its config object. */
const COMPOSER_ACCEPT: Record<string, string[]> = {
  "image/*": [],
  "audio/*": [],
  "video/*": [],
  "application/pdf": [],
  "text/*": [],
};

/**
 * Creates a local preview URL for attachments that can be rendered inline.
 *
 * @param file - Attachment selected by the user.
 * @returns An object URL for image attachments, or `null` when no preview should be shown.
 */
function createPreviewUrl(file: File): string | null {
  return file.type.startsWith("image/") || file.type.startsWith("video/")
    ? URL.createObjectURL(file)
    : null;
}

/**
 * Describes files the composer refused so the user can tell why nothing was attached.
 *
 * @param rejected - Dropzone rejection entries.
 * @returns A short error message.
 */
function describeRejectedFiles(
  rejected: readonly { file: File; errors: readonly { code: string }[] }[],
): string {
  const tooMany = rejected.some((entry) =>
    entry.errors.some((error) => error.code === "too-many-files"),
  );
  if (tooMany) {
    return `Only ${MAX_COMPOSER_FILES} attachments can be added.`;
  }
  const names = rejected.map((entry) => entry.file.name).filter(Boolean);
  const listed = names.length > 0 ? names.join(", ") : "That file";
  return `${listed} is not a supported attachment. Use an image, audio, video, PDF, or text file.`;
}

/**
 * Releases a previously allocated attachment preview URL.
 *
 * @param previewUrl - Object URL created for an attachment preview.
 * @returns No return value.
 */
function revokePreviewUrl(previewUrl: string | null) {
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
  }
}

/**
 * Properties for the InputBar component.
 */
interface InputBarProps {
  /** Callback fired when the user submits a message and attachments. */
  onSend: (content: string, files: File[]) => void | Promise<void>;
  /** Optional callback fired when the user submits an assistant prefill turn. */
  onPrefill?: ((content: string, generate: boolean) => void | Promise<void>) | undefined;
  /** Whether the model is currently generating a response. */
  isGenerating: boolean;
  /** True while the send POST is in flight and Stop should not be offered. */
  isSending?: boolean;
  /** Whether a chat session is currently active and accepts messages. */
  isActive: boolean;
  /** Callback to stop generation. */
  onStop: () => void;
  /**
   * True while the transcript is being reconciled with the server.
   * Blocks sending so a new message cannot land on a different history than the UI.
   */
  historyLocked?: boolean;
  /**
   * Identity of the conversation this composer belongs to.
   * Changing it discards unsent text and attachments so drafts cannot leak across chats.
   */
  conversationId?: string;
}

/**
 * The input bar for composing messages and uploading multimodal attachments.
 *
 * @param props - The component properties: {@link InputBarProps}.
 * @returns The rendered React element.
 */
export const InputBar = memo(function InputBar({
  onSend,
  onPrefill,
  isGenerating,
  isSending = false,
  isActive,
  onStop,
  conversationId,
  historyLocked = false,
}: InputBarProps) {
  const [files, setFiles] = useState<PendingAttachment[]>([]);
  const [inputContent, setInputContent] = useState(() => readComposerDraft(conversationId));
  const [prefillMode, setPrefillMode] = useState(false);
  const [prefillGenerate, setPrefillGenerate] = useState(true);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const filesRef = useRef<PendingAttachment[]>([]);
  const sendingRef = useRef(false);
  const conversationIdRef = useRef(conversationId);
  const lastTextareaLengthRef = useRef(inputContent.length);
  const textareaCappedRef = useRef(false);

  useEffect(() => {
    conversationIdRef.current = conversationId;
  }, [conversationId]);

  useEffect(() => {
    filesRef.current = files;
  }, [files]);

  useEffect(() => {
    return () => {
      flushPendingDraftPersist();
      for (const file of filesRef.current) {
        revokePreviewUrl(file.previewUrl);
      }
    };
  }, []);

  useEffect(() => {
    if (conversationId === undefined) return;
    textareaCappedRef.current = false;
    setInputContent(readComposerDraft(conversationId));
    setPrefillMode(false);
    const previous = filesRef.current;
    filesRef.current = [];
    for (const file of previous) {
      revokePreviewUrl(file.previewUrl);
    }
    setFiles([]);
  }, [conversationId]);

  useLayoutEffect(() => {
    const textarea = textareaRef.current;
    if (!textarea) return;
    const prevLength = lastTextareaLengthRef.current;
    const nextLength = inputContent.length;
    lastTextareaLengthRef.current = nextLength;
    // Skip forced layout reflow when appending characters to a textarea already clamped at max height.
    if (
      textareaCappedRef.current &&
      nextLength >= prevLength &&
      textarea.style.height === `${MAX_COMPOSER_TEXTAREA_HEIGHT_PX}px`
    ) {
      return;
    }
    textarea.style.height = "auto";
    const measuredHeight = textarea.scrollHeight;
    textareaCappedRef.current = measuredHeight >= MAX_COMPOSER_TEXTAREA_HEIGHT_PX;
    textarea.style.height = `${Math.min(measuredHeight, MAX_COMPOSER_TEXTAREA_HEIGHT_PX)}px`;
  }, [inputContent]);

  const composerLocked = !isActive || historyLocked;
  const wasGeneratingRef = useRef(isGenerating);

  useEffect(() => {
    if (wasGeneratingRef.current && !isGenerating && isActive && !historyLocked) {
      textareaRef.current?.focus();
    }
    wasGeneratingRef.current = isGenerating;
  }, [historyLocked, isActive, isGenerating]);

  const onDrop = useCallback((acceptedFiles: File[]) => {
    const oversized = acceptedFiles.filter((file) => file.size > MAX_COMPOSER_FILE_BYTES);
    if (oversized.length > 0) {
      useAppStore.getState().setError("Attachments must be 10MB or smaller.");
    }
    const remainingSlots = Math.max(0, MAX_COMPOSER_FILES - filesRef.current.length);
    const withinSize = acceptedFiles.filter((file) => file.size <= MAX_COMPOSER_FILE_BYTES);
    if (withinSize.length > remainingSlots) {
      useAppStore.getState().setError(`Only ${MAX_COMPOSER_FILES} attachments can be added.`);
    }
    const accepted = withinSize.slice(0, remainingSlots).map((file) => ({
      id: crypto.randomUUID(),
      file,
      previewUrl: createPreviewUrl(file),
    }));
    if (accepted.length === 0) return;
    const next = [...filesRef.current, ...accepted];
    filesRef.current = next;
    setFiles(next);
  }, []);

  const onDropRejected = useCallback(
    (rejections: readonly { file: File; errors: readonly { code: string }[] }[]) => {
      useAppStore.getState().setError(describeRejectedFiles(rejections));
    },
    [],
  );

  const { getRootProps, getInputProps, isDragActive, open } = useDropzone({
    onDrop,
    onDropRejected,
    noClick: true,
    noKeyboard: true,
    disabled: composerLocked || isGenerating || isSending,
    maxFiles: MAX_COMPOSER_FILES,
    accept: COMPOSER_ACCEPT,
  });

  /**
   * Sends the current text and pending attachments to the parent chat view.
   *
   * @returns A promise that resolves once the send workflow completes.
   */
  const handleSend = async () => {
    if (sendingRef.current || !isActive || historyLocked || isGenerating || isSending) return;
    if (prefillMode && onPrefill) {
      if (!inputContent.trim()) return;
      sendingRef.current = true;
      const sentConversationId = conversationId;
      const sentText = inputContent;
      try {
        await Promise.resolve(onPrefill(sentText, prefillGenerate));
      } catch {
        return;
      } finally {
        sendingRef.current = false;
      }
      clearComposerDraft(sentConversationId);
      if (conversationIdRef.current === sentConversationId) {
        setInputContent((current) => (current === sentText ? "" : current));
        setPrefillMode(false);
      }
      return;
    }
    if (!inputContent.trim() && filesRef.current.length === 0) return;

    sendingRef.current = true;
    const sentConversationId = conversationId;
    const sentText = inputContent;
    const pendingFiles = [...filesRef.current];
    const sentIds = new Set(pendingFiles.map((item) => item.id));
    const filesToSend = pendingFiles.map(({ file }) => file);

    try {
      await Promise.resolve(onSend(sentText, filesToSend));
    } catch {
      return;
    } finally {
      sendingRef.current = false;
    }

    clearComposerDraft(sentConversationId);
    if (conversationIdRef.current === sentConversationId) {
      setInputContent((current) => (current === sentText ? "" : current));
    }
    const kept: PendingAttachment[] = [];
    for (const item of filesRef.current) {
      if (sentIds.has(item.id)) {
        revokePreviewUrl(item.previewUrl);
        continue;
      }
      kept.push(item);
    }
    filesRef.current = kept;
    setFiles(kept);
  };

  /**
   * Submits the current message when the user presses Enter without Shift.
   *
   * @param e - Textarea keyboard event.
   * @returns No return value.
   */
  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.nativeEvent.isComposing || e.key === "Process") return;
    if (e.key === "Enter" && !e.shiftKey) {
      if (isGenerating || isSending) return;
      e.preventDefault();
      void handleSend();
    }
  };

  return (
    <div
      {...getRootProps()}
      className={`relative flex flex-col border rounded-2xl bg-[var(--color-surface)] shadow-sm transition-colors ${
        isDragActive
          ? "border-[var(--color-accent)] bg-[var(--color-surface-elevated)]"
          : "border-[var(--color-border)]"
      }`}>
      <input {...getInputProps()} />

      {isDragActive && (
        <div className="absolute inset-0 z-10 flex items-center justify-center bg-[var(--color-bg)]/80 rounded-2xl backdrop-blur-sm border-2 border-dashed border-[var(--color-accent)]">
          <p className="font-medium text-[var(--color-accent)]">Drop files to attach...</p>
        </div>
      )}

      {prefillMode && onPrefill && (
        <div
          data-testid="prefill-banner"
          className="flex flex-wrap items-center justify-between gap-2 px-3 py-1.5 border-b border-[var(--color-border)] bg-[var(--color-accent)]/10 text-xs rounded-t-2xl">
          <div className="flex items-center gap-1.5 text-[var(--color-accent)] font-semibold">
            <Bot size={14} />
            <span>Assistant Prefill</span>
          </div>
          <div className="flex items-center gap-3">
            <label className="flex items-center gap-1.5 text-[var(--color-text-secondary)] cursor-pointer">
              <input
                type="checkbox"
                checked={prefillGenerate}
                onChange={(e) => setPrefillGenerate(e.target.checked)}
                className="accent-[var(--color-accent)]"
              />
              <span>Continue generating</span>
            </label>
            <button
              type="button"
              aria-label="Exit assistant prefill mode"
              onClick={() => setPrefillMode(false)}
              className="p-0.5 rounded text-[var(--color-text-muted)] hover:text-[var(--color-text-primary)] hover:bg-[var(--color-surface-elevated)]">
              <X size={13} />
            </button>
          </div>
        </div>
      )}

      {files.length > 0 && !prefillMode && (
        <div className="flex flex-wrap gap-2 p-3 pb-0 max-h-32 overflow-y-auto">
          {files.map(({ id, file, previewUrl }) => (
            <div
              key={id}
              className="flex items-center gap-2 bg-[var(--color-bg)] border border-[var(--color-border)] px-2 py-1.5 rounded-lg text-sm group">
              {previewUrl && file.type.startsWith("video/") ? (
                <video
                  src={previewUrl}
                  aria-label={file.name}
                  muted
                  preload="metadata"
                  className="h-8 w-8 rounded object-cover"
                />
              ) : previewUrl ? (
                <img
                  src={previewUrl}
                  alt={file.name}
                  decoding="async"
                  className="h-8 w-8 rounded object-cover"
                />
              ) : (
                <Paperclip size={14} />
              )}
              <span className="truncate max-w-[150px] font-medium">{file.name}</span>
              <button
                type="button"
                aria-label={`Remove attachment ${file.name}`}
                onClick={() => {
                  const nextFiles: PendingAttachment[] = [];
                  for (const item of filesRef.current) {
                    if (item.id === id) {
                      revokePreviewUrl(item.previewUrl);
                      continue;
                    }
                    nextFiles.push(item);
                  }
                  filesRef.current = nextFiles;
                  setFiles(nextFiles);
                }}
                className="text-[var(--color-text-muted)] hover:bg-[var(--color-surface-elevated)] p-0.5 rounded opacity-0 group-hover:opacity-100 focus:opacity-100 transition-opacity">
                <X size={14} />
              </button>
            </div>
          ))}
        </div>
      )}
      <div className="flex items-end p-2 relative z-0">
        <button
          type="button"
          aria-label="Attach files"
          onClick={open}
          disabled={composerLocked || isGenerating || isSending || prefillMode}
          className="p-2 text-[var(--color-text-muted)] hover:text-[var(--color-text-primary)] hover:bg-[var(--color-surface-elevated)] rounded-xl transition-all mr-1 shrink-0 mb-1 disabled:opacity-50 disabled:cursor-not-allowed"
          title="Attach files (Images, Audio, Video, PDF, Text)">
          <Plus size={20} />
        </button>

        {onPrefill && (
          <button
            type="button"
            aria-label="Prefill assistant reply"
            aria-pressed={prefillMode}
            onClick={() => setPrefillMode((prev) => !prev)}
            disabled={composerLocked || isGenerating || isSending}
            className={`p-2 rounded-xl transition-all mr-2 shrink-0 mb-1 disabled:opacity-50 disabled:cursor-not-allowed ${
              prefillMode
                ? "bg-[var(--color-accent)]/15 text-[var(--color-accent)]"
                : "text-[var(--color-text-muted)] hover:text-[var(--color-text-primary)] hover:bg-[var(--color-surface-elevated)]"
            }`}
            title="Prefill assistant reply: seed the opening words of the model's response">
            <Bot size={18} />
          </button>
        )}

        <label htmlFor="chatInput" className="sr-only">
          Chat input
        </label>
        <textarea
          id="chatInput"
          ref={textareaRef}
          value={inputContent}
          onChange={(e) => {
            const next = e.target.value;
            setInputContent(next);
            writeComposerDraft(conversationId, next);
          }}
          onKeyDown={handleKeyDown}
          placeholder={
            historyLocked
              ? "Updating chat history..."
              : !isActive
                ? "Allocate a model to begin..."
                : prefillMode
                  ? "Start the assistant's response (e.g. 'Sure, here is...')..."
                  : "Type your message..."
          }
          disabled={composerLocked}
          className="flex-1 bg-transparent border-none focus:outline-none resize-none py-3 px-1 min-h-[44px] max-h-[200px] text-[var(--color-text-primary)] placeholder-[var(--color-text-muted)] w-full disabled:opacity-50 disabled:cursor-not-allowed"
          rows={1}
        />

        <button
          type="button"
          aria-label={isSending ? "Sending" : isGenerating ? "Stop generation" : "Send message"}
          onClick={isGenerating && !isSending ? onStop : handleSend}
          disabled={!isActive || historyLocked || isSending}
          className={`p-2 ml-2 rounded-xl transition-all shrink-0 mb-1 disabled:opacity-50 disabled:cursor-not-allowed ${
            isSending
              ? "bg-[var(--color-accent)] text-white shadow-md"
              : isGenerating
                ? "bg-[var(--color-error)] text-white shadow-md"
                : inputContent.trim() || files.length > 0
                  ? "bg-[var(--color-accent)] text-white shadow-md"
                  : "text-[var(--color-text-muted)] bg-[var(--color-surface-elevated)]"
          }`}>
          {isSending ? (
            <Loader2 size={20} className="animate-spin" />
          ) : isGenerating ? (
            <div className="w-5 h-5 flex items-center justify-center">
              <div className="w-2 h-2 bg-white rounded-sm animate-pulse" />
            </div>
          ) : (
            <Send
              size={20}
              className={!inputContent.trim() && files.length === 0 ? "opacity-50" : ""}
            />
          )}
        </button>
      </div>
    </div>
  );
});
