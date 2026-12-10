/**
 * @packageDocumentation
 * Left sidebar component for managing chat history: searching, sorting, renaming, deleting, and exporting sessions.
 */

import { useQueryClient } from "@tanstack/react-query";
import { Link, useNavigate, useParams } from "@tanstack/react-router";
import { useVirtualizer } from "@tanstack/react-virtual";
import {
  Check,
  Download,
  Edit2,
  FileText,
  FileUp,
  Loader2,
  MessageSquare,
  Plus,
  Search,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import type React from "react";
import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ChatSession } from "../../../shared/types";
import { autonameChat } from "../../api";
import { responseErrorMessage } from "../../http";
import { logError } from "../../logger";
import { useCreateChat, useDeleteChat, useInfiniteChats, useUpdateChat } from "../../queries";
import { useAppStore } from "../../store";
import { createViewportRectObserver, measureVirtualItemHeight } from "../../virtualizerHelpers";

/** Delay before a sidebar search string becomes a new chat-list query. */
const CHAT_SEARCH_DEBOUNCE_MS = 200;

/** Minimum visible chat rows before enabling virtualized sidebar scrolling. */
const VIRTUALIZE_SIDEBAR_THRESHOLD = 50;

/** Fallback viewport rectangle when the sidebar list has not been laid out yet. */
const SIDEBAR_FALLBACK_RECT = { width: 280, height: 640 } as const;

/** Viewport-safe rect observer shared across virtualized sidebar lists. */
const observeSidebarRect = createViewportRectObserver(SIDEBAR_FALLBACK_RECT);

/** Shared locale date/time formatter reused across all sidebar rows without per-row Intl instantiation. */
const CHAT_TIMESTAMP_FORMATTER = new Intl.DateTimeFormat(undefined, {
  year: "numeric",
  month: "numeric",
  day: "numeric",
  hour: "numeric",
  minute: "2-digit",
  second: "2-digit",
});

/**
 * Formats a chat creation timestamp using the shared {@link CHAT_TIMESTAMP_FORMATTER}.
 *
 * @param createdAt - Epoch milliseconds (or date-like timestamp).
 * @returns Formatted locale timestamp string.
 */
function formatChatTimestamp(createdAt: number | string): string {
  const ms = typeof createdAt === "number" ? createdAt : Date.parse(String(createdAt));
  if (!Number.isFinite(ms)) return "";
  return CHAT_TIMESTAMP_FORMATTER.format(ms);
}

/**
 * Normalizes a chat timestamp to epoch milliseconds for numeric sorting without allocating `Date` objects.
 *
 * @param createdAt - Epoch milliseconds (or date-like timestamp).
 * @returns Numeric epoch milliseconds.
 */
function timestampMs(createdAt: number | string): number {
  return typeof createdAt === "number" ? createdAt : Date.parse(String(createdAt));
}

/**
 * Isolated Generate-Title button leaf subscribed to server and generation status
 * so toggling `isGenerating` never re-renders the entire sidebar list.
 *
 * Returns the `<button>` directly without an extra wrapper so parent hover/opacity
 * classes remain directly on the button's `parentElement`.
 *
 * @param props - Chat id, pending autoname state, and click handler.
 * @returns The generate-title icon button.
 */
const AutonameRowButton = memo(function AutonameRowButton({
  chatId,
  pendingAutonameId,
  onAutoname,
}: {
  chatId: string;
  pendingAutonameId: string | null;
  onAutoname: (id: string, e: React.MouseEvent) => void | Promise<void>;
}) {
  const serverStatus = useAppStore((state) => state.serverStatus);
  const isGenerating = useAppStore((state) => state.isGenerating);
  const isWaitingForToolApproval = useAppStore((state) => state.isWaitingForToolApproval);

  const isThisPending = pendingAutonameId === chatId;
  const disabled =
    pendingAutonameId !== null ||
    serverStatus !== "running" ||
    isGenerating ||
    isWaitingForToolApproval;
  const title = isThisPending
    ? "Generating title..."
    : pendingAutonameId !== null
      ? "Wait for title generation to finish"
      : serverStatus !== "running"
        ? "Load a model to generate a title"
        : isGenerating || isWaitingForToolApproval
          ? "Wait for generation to finish"
          : "Generate title";

  return (
    <button
      type="button"
      aria-label="Generate title"
      onClick={(e) => void onAutoname(chatId, e)}
      disabled={disabled}
      className="p-1.5 hover:bg-[var(--color-surface)] rounded-lg text-[var(--color-text-muted)] hover:text-[var(--color-accent)] disabled:opacity-40 disabled:hover:bg-transparent disabled:hover:text-[var(--color-text-muted)]"
      title={title}>
      {isThisPending ? <Loader2 size={14} className="animate-spin" /> : <Sparkles size={14} />}
    </button>
  );
});

/**
 * Memoized sidebar chat row owning its own inline rename draft state so typing a
 * rename only re-renders the single row being edited.
 *
 * @param props - Row chat metadata, status flags, and stable callbacks.
 * @returns The rendered chat row element.
 */
const ChatSidebarRow = memo(function ChatSidebarRow({
  chat,
  parentChatName,
  isActive,
  isUnread,
  isEditing,
  isUpdatingRename,
  pendingDeleteId,
  pendingAutonameId,
  onClearUnread,
  onOpenParentChat,
  onAutoname,
  onStartRename,
  onSaveRename,
  onCancelRename,
  onExport,
  onDelete,
}: {
  chat: ChatSession;
  parentChatName: string | undefined;
  isActive: boolean;
  isUnread: boolean;
  isEditing: boolean;
  isUpdatingRename: boolean;
  pendingDeleteId: string | null;
  pendingAutonameId: string | null;
  onClearUnread: (id: string) => void;
  onOpenParentChat: (parentChatId: string, e: React.MouseEvent) => void;
  onAutoname: (id: string, e: React.MouseEvent) => void | Promise<void>;
  onStartRename: (id: string, e: React.MouseEvent) => void;
  onSaveRename: (id: string, nextName: string, e: React.SyntheticEvent) => void | Promise<void>;
  onCancelRename: () => void;
  onExport: (id: string, e: React.MouseEvent, format: "json" | "markdown") => void | Promise<void>;
  onDelete: (id: string, e: React.MouseEvent) => void | Promise<void>;
}) {
  const [editValue, setEditValue] = useState(chat.name);
  const renameInputRef = useRef<HTMLInputElement | null>(null);
  const wasEditingRef = useRef(false);

  useEffect(() => {
    if (isEditing && !wasEditingRef.current) {
      setEditValue(chat.name);
    }
    if (isEditing) {
      renameInputRef.current?.focus();
    }
    wasEditingRef.current = isEditing;
  }, [chat.name, isEditing]);

  return (
    <div
      data-status={isActive ? "active" : "idle"}
      className="group flex flex-col px-3 py-2.5 rounded-xl transition-all hover:bg-[var(--color-surface-elevated)] data-[status=active]:bg-[var(--color-accent)]/10 data-[status=active]:text-[var(--color-accent)]">
      <div className="flex items-center justify-between gap-2 overflow-hidden">
        <div className="flex flex-col min-w-0 flex-1">
          {isEditing ? (
            <div className="flex items-center gap-1">
              <input
                ref={renameInputRef}
                type="text"
                aria-label="Chat name"
                value={editValue}
                onChange={(e) => setEditValue(e.target.value)}
                className="bg-[var(--color-bg)] border border-[var(--color-accent)] rounded px-1 py-0.5 text-sm w-full outline-none"
                onClick={(e) => e.stopPropagation()}
                onKeyDown={(e) => {
                  if (e.key === "Enter") void onSaveRename(chat.id, editValue, e);
                  if (e.key === "Escape") {
                    e.preventDefault();
                    e.stopPropagation();
                    onCancelRename();
                  }
                }}
              />
              <button
                type="button"
                aria-label="Save rename"
                disabled={isUpdatingRename}
                onClick={(e) => void onSaveRename(chat.id, editValue, e)}
                className="p-1 hover:text-[var(--color-success)] disabled:opacity-50">
                <Check size={12} />
              </button>
              <button
                type="button"
                aria-label="Cancel rename"
                onClick={(e) => {
                  e.preventDefault();
                  e.stopPropagation();
                  onCancelRename();
                }}
                className="p-1 hover:text-[var(--color-error)]">
                <X size={12} />
              </button>
            </div>
          ) : (
            <>
              <Link
                to="/chat/$chatId"
                params={{ chatId: chat.id }}
                onClick={() => onClearUnread(chat.id)}
                className="min-w-0 flex flex-col">
                <span className="truncate font-medium text-sm leading-tight group-data-[status=active]:font-bold">
                  {chat.isBranch && "🌿 "}
                  {chat.name}
                </span>
                <span className="text-[10px] text-[var(--color-text-muted)] mt-0.5 flex items-center gap-2">
                  {formatChatTimestamp(chat.createdAt)}
                  {isUnread && (
                    <span className="inline-flex items-center rounded-full bg-[var(--color-accent)] px-2 py-0.5 text-[10px] font-semibold text-[var(--color-bg)]">
                      New
                    </span>
                  )}
                </span>
              </Link>
              {chat.isBranch && chat.parentId && (
                <div className="mt-1 flex items-center gap-1 text-[10px] text-[var(--color-text-muted)]">
                  <span>Parent:</span>
                  <button
                    type="button"
                    onClick={(e) => onOpenParentChat(chat.parentId as string, e)}
                    className="truncate rounded px-1 py-0.5 text-left text-[var(--color-accent)] hover:bg-[var(--color-surface)]"
                    aria-label={`Open parent chat: ${parentChatName ?? chat.parentId}`}>
                    {parentChatName ?? chat.parentId}
                  </button>
                </div>
              )}
            </>
          )}
        </div>
        {!isEditing && (
          <div
            className={`flex items-center gap-1 transition-opacity ${
              pendingAutonameId === chat.id
                ? "opacity-100"
                : "opacity-0 group-hover:opacity-100 group-focus-within:opacity-100"
            }`}>
            <AutonameRowButton
              chatId={chat.id}
              pendingAutonameId={pendingAutonameId}
              onAutoname={onAutoname}
            />
            <button
              type="button"
              aria-label="Rename"
              onClick={(e) => onStartRename(chat.id, e)}
              className="p-1.5 hover:bg-[var(--color-surface)] rounded-lg text-[var(--color-text-muted)] hover:text-[var(--color-text-primary)]"
              title="Rename">
              <Edit2 size={14} />
            </button>
            <button
              type="button"
              aria-label="Export JSON"
              onClick={(e) => void onExport(chat.id, e, "json")}
              className="p-1.5 hover:bg-[var(--color-surface)] rounded-lg text-[var(--color-text-muted)] hover:text-[var(--color-text-primary)]"
              title="Export JSON">
              <Download size={14} />
            </button>
            <button
              type="button"
              aria-label="Export Markdown"
              onClick={(e) => void onExport(chat.id, e, "markdown")}
              className="p-1.5 hover:bg-[var(--color-surface)] rounded-lg text-[var(--color-text-muted)] hover:text-[var(--color-text-primary)]"
              title="Export Markdown">
              <FileText size={14} />
            </button>
            <button
              type="button"
              aria-label="Delete"
              onClick={(e) => void onDelete(chat.id, e)}
              disabled={pendingDeleteId !== null || isActive}
              className="p-1.5 hover:bg-red-500/10 rounded-lg text-[var(--color-text-muted)] hover:text-red-400 disabled:opacity-40 disabled:hover:bg-transparent disabled:hover:text-[var(--color-text-muted)]"
              title={isActive ? "Cannot delete the open chat" : "Delete"}>
              <Trash2 size={14} />
            </button>
          </div>
        )}
      </div>
    </div>
  );
});

/**
 * Virtualized sidebar list used when more than 50 chat sessions are loaded.
 *
 * @param props - Sorted chat entries, scroll container ref, and row renderer callback.
 * @returns Virtualized list container.
 */
function VirtualizedChatRows({
  sortedChats,
  scrollRef,
  renderRow,
}: {
  sortedChats: readonly ChatSession[];
  scrollRef: React.RefObject<HTMLDivElement | null>;
  renderRow: (chat: ChatSession) => React.ReactNode;
}) {
  const virtualizer = useVirtualizer({
    count: sortedChats.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => 60,
    overscan: 10,
    initialRect: SIDEBAR_FALLBACK_RECT,
    observeElementRect: observeSidebarRect,
    measureElement: measureVirtualItemHeight,
    getItemKey: (index) => sortedChats[index]?.id ?? index,
  });

  return (
    <div
      style={{
        height: `${virtualizer.getTotalSize()}px`,
        width: "100%",
        position: "relative",
      }}>
      {virtualizer.getVirtualItems().map((virtualItem) => {
        const chat = sortedChats[virtualItem.index];
        if (!chat) return null;
        return (
          <div
            key={virtualItem.key}
            data-index={virtualItem.index}
            ref={virtualizer.measureElement}
            className="pb-1"
            style={{
              position: "absolute",
              top: 0,
              left: 0,
              width: "100%",
              transform: `translateY(${virtualItem.start}px)`,
            }}>
            {renderRow(chat)}
          </div>
        );
      })}
    </div>
  );
}

/**
 * Main sidebar component for chat navigation.
 * Displays a flat, sorted chat list with search and export controls.
 *
 * @returns React functional component.
 */
export function ChatSidebar() {
  const [search, setSearch] = useState("");
  const [debouncedSearch, setDebouncedSearch] = useState("");
  const [editingId, setEditingId] = useState<string | null>(null);
  const [sortBy, setSortBy] = useState<"date" | "name">("date");
  const [pendingDeleteId, setPendingDeleteId] = useState<string | null>(null);
  const [pendingAutonameId, setPendingAutonameId] = useState<string | null>(null);
  const createLockRef = useRef(false);
  const deleteLockRef = useRef(false);
  const autonameLockRef = useRef(false);
  const listScrollRef = useRef<HTMLDivElement | null>(null);
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const { chatId } = useParams({ strict: false });

  useEffect(() => {
    const timeoutId = window.setTimeout(() => {
      setDebouncedSearch(search);
    }, CHAT_SEARCH_DEBOUNCE_MS);
    return () => window.clearTimeout(timeoutId);
  }, [search]);

  const { data, isLoading, hasNextPage, fetchNextPage, isFetchingNextPage } =
    useInfiniteChats(debouncedSearch);
  const chats = useMemo(() => data?.pages.flat() || [], [data]);
  const chatsById = useMemo(() => new Map(chats.map((chat) => [chat.id, chat])), [chats]);
  const chatsByIdRef = useRef(chatsById);
  chatsByIdRef.current = chatsById;

  const unreadChatIds = useAppStore((state) => state.unreadChatIds);
  const unreadChatIdSet = useMemo(() => new Set(unreadChatIds), [unreadChatIds]);
  const clearUnreadChat = useAppStore((state) => state.clearUnreadChat);
  const currentChatId = useAppStore((state) => state.currentChatId);
  const patchCurrentChatMetadata = useAppStore((state) => state.patchCurrentChatMetadata);
  const addNotification = useAppStore((state) => state.addNotification);

  const createMut = useCreateChat();
  const deleteMut = useDeleteChat();
  const updateMut = useUpdateChat();
  const deleteMutRef = useRef(deleteMut);
  deleteMutRef.current = deleteMut;
  const updateMutRef = useRef(updateMut);
  updateMutRef.current = updateMut;
  const activeRouteChatIdRef = useRef(chatId);
  activeRouteChatIdRef.current = chatId;

  /**
   * Creates a new chat and navigates to it.
   *
   * @returns A promise that resolves once the create flow completes.
   */
  const handleCreateChat = async () => {
    if (createLockRef.current || createMut.isPending) return;
    createLockRef.current = true;
    try {
      const newChat = await createMut.mutateAsync({ name: "New Chat" });
      if (newChat?.id) {
        navigate({ to: "/chat/$chatId", params: { chatId: newChat.id } });
      }
    } catch (err: unknown) {
      logError("Create chat failed", err);
      addNotification(err instanceof Error ? err.message : "Failed to create chat.", "error");
    } finally {
      createLockRef.current = false;
    }
  };

  /**
   * Triggers manual AI title generation for a chat row.
   *
   * @param id - Chat identifier to rename with the running model.
   * @param e - Mouse event from the generate-title button.
   * @returns A promise that resolves once the autoname request settles.
   */
  const handleAutoname = useCallback(
    async (id: string, e: React.MouseEvent) => {
      e.preventDefault();
      e.stopPropagation();
      const { serverStatus, isGenerating, isWaitingForToolApproval } = useAppStore.getState();
      if (
        autonameLockRef.current ||
        serverStatus !== "running" ||
        isGenerating ||
        isWaitingForToolApproval
      ) {
        return;
      }

      autonameLockRef.current = true;
      setPendingAutonameId(id);
      try {
        const result = await autonameChat(id);
        if (result.name && useAppStore.getState().currentChatId === id) {
          patchCurrentChatMetadata({ name: result.name });
        }
        await queryClient.invalidateQueries({ queryKey: ["chats"] });
      } catch (err: unknown) {
        logError("Failed to generate chat title", err);
        addNotification(
          err instanceof Error ? err.message : "Failed to generate chat title.",
          "error",
        );
      } finally {
        autonameLockRef.current = false;
        setPendingAutonameId(null);
      }
    },
    [addNotification, patchCurrentChatMetadata, queryClient],
  );

  /**
   * Enters inline rename mode for a chat row.
   *
   * @param id - Chat identifier being renamed.
   * @param e - Mouse event from the rename button.
   * @returns No return value.
   */
  const handleStartRename = useCallback((id: string, e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setEditingId(id);
  }, []);

  /**
   * Exits inline rename mode without saving.
   *
   * @returns No return value.
   */
  const handleCancelRename = useCallback(() => {
    setEditingId(null);
  }, []);

  /**
   * Saves an inline chat rename.
   *
   * @param id - Chat identifier being renamed.
   * @param rawName - Draft chat name entered by the user.
   * @param e - Mouse or keyboard event from the rename control.
   * @returns A promise that resolves once the rename mutation completes.
   */
  const handleSaveRename = useCallback(
    async (id: string, rawName: string, e: React.SyntheticEvent) => {
      e.preventDefault();
      e.stopPropagation();
      if (updateMutRef.current.isPending) return;
      const name = rawName.trim();
      if (!name) {
        addNotification("Chat name cannot be empty.", "error");
        return;
      }
      try {
        await updateMutRef.current.mutateAsync({ id, updates: { name } });
        setEditingId(null);
      } catch (err: unknown) {
        addNotification(err instanceof Error ? err.message : "Failed to rename chat.", "error");
      }
    },
    [addNotification],
  );

  /**
   * Deletes an inactive chat after user confirmation.
   *
   * @param id - Chat identifier to delete.
   * @param e - Mouse event from the delete button.
   * @returns A promise that resolves once the delete flow completes.
   */
  const handleDelete = useCallback(
    async (id: string, e: React.MouseEvent) => {
      e.preventDefault();
      e.stopPropagation();
      if (deleteLockRef.current || deleteMutRef.current.isPending) return;
      if (id === activeRouteChatIdRef.current || id === useAppStore.getState().currentChatId) {
        return;
      }
      if (!confirm("Are you sure you want to delete this chat?")) return;

      deleteLockRef.current = true;
      setPendingDeleteId(id);
      try {
        await deleteMutRef.current.mutateAsync(id);
        useAppStore.getState().discardPendingChatFrames(id);
        useAppStore.getState().clearUnreadChat(id);
      } catch (err: unknown) {
        logError("Failed to delete chat", err);
        addNotification(err instanceof Error ? err.message : "Failed to delete chat.", "error");
      } finally {
        deleteLockRef.current = false;
        setPendingDeleteId(null);
      }
    },
    [addNotification],
  );

  /**
   * Navigates to the parent chat for a branch row.
   *
   * @param parentChatId - Parent chat identifier.
   * @param e - Mouse event from the parent-chat button.
   * @returns No return value.
   */
  const handleOpenParentChat = useCallback(
    (parentChatId: string, e: React.MouseEvent) => {
      e.preventDefault();
      e.stopPropagation();
      clearUnreadChat(parentChatId);
      navigate({ to: "/chat/$chatId", params: { chatId: parentChatId } });
    },
    [clearUnreadChat, navigate],
  );

  /**
   * Exports a chat session as a downloaded JSON or Markdown file and reports failures.
   *
   * @param id - Chat identifier to export.
   * @param format - Export format (`"json"` for re-importable archive, `"markdown"` for readable transcript).
   * @returns A promise that resolves once the export download has been triggered or failed.
   */
  const exportChatById = useCallback(
    async (id: string, format: "json" | "markdown" = "json") => {
      try {
        const res = await fetch(`/api/chats/${id}/export`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ format }),
        });
        if (!res.ok) {
          addNotification(await responseErrorMessage(res, "Failed to export chat."), "error");
          return;
        }
        const content = await res.text();
        const mimeType =
          format === "markdown" ? "text/markdown; charset=utf-8" : "application/json";
        const extension = format === "markdown" ? "md" : "json";
        const blob = new Blob([content], { type: mimeType });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        const rawName = chatsByIdRef.current.get(id)?.name?.trim() ?? "";
        const slug = rawName
          .toLowerCase()
          .replace(/[^a-z0-9]+/g, "-")
          .replace(/^-+|-+$/g, "")
          .slice(0, 48);
        a.download = `${slug ? `llama-${slug}` : `llama-chat-${id}`}.${extension}`;
        a.click();
        window.setTimeout(() => URL.revokeObjectURL(url), 60_000);
      } catch (err: unknown) {
        logError("Failed to export chat", err);
        addNotification(err instanceof Error ? err.message : "Failed to export chat.", "error");
      }
    },
    [addNotification],
  );

  /**
   * Exports a single chat row as JSON or Markdown.
   *
   * @param id - Chat identifier to export.
   * @param e - Mouse event from the export button.
   * @param format - Target export format.
   * @returns A promise that resolves once the export download has been triggered.
   */
  const handleExport = useCallback(
    async (id: string, e: React.MouseEvent, format: "json" | "markdown" = "json") => {
      e.preventDefault();
      e.stopPropagation();
      await exportChatById(id, format);
    },
    [exportChatById],
  );

  /**
   * Exports the currently active chat as JSON.
   *
   * @returns A promise that resolves once the export download has been triggered.
   */
  const handleExportCurrentChat = async () => {
    if (!currentChatId) return;
    await exportChatById(currentChatId, "json");
  };

  /**
   * Exports the currently active chat as a readable Markdown transcript.
   *
   * @returns A promise that resolves once the export download has been triggered.
   */
  const handleExportCurrentChatMarkdown = async () => {
    if (!currentChatId) return;
    await exportChatById(currentChatId, "markdown");
  };

  const sortedChats = useMemo(() => {
    const trimmedSearch = search.trim();
    const trimmedDebounced = debouncedSearch.trim();
    // Apply instant client-side title narrowing only before the debounced FTS5
    // server query fires; once server results arrive, keep full-text body matches intact.
    const filtered =
      trimmedSearch.length > 0 && trimmedDebounced !== trimmedSearch
        ? (() => {
            const needle = trimmedSearch.toLowerCase();
            return chats.filter((c) => c.name.toLowerCase().includes(needle));
          })()
        : chats;
    if (sortBy === "name") {
      return filtered.slice().sort((a, b) => a.name.localeCompare(b.name));
    }
    return filtered.slice().sort((a, b) => {
      const bTime = timestampMs(b.createdAt);
      const aTime = timestampMs(a.createdAt);
      if (bTime !== aTime) return bTime - aTime;
      return b.id.localeCompare(a.id);
    });
  }, [chats, debouncedSearch, search, sortBy]);

  const renderChatRow = (chat: ChatSession) => {
    const isActive = chat.id === chatId || chat.id === currentChatId;
    const parentChatName = chat.parentId ? chatsById.get(chat.parentId)?.name : undefined;
    return (
      <ChatSidebarRow
        key={chat.id}
        chat={chat}
        parentChatName={parentChatName}
        isActive={isActive}
        isUnread={unreadChatIdSet.has(chat.id)}
        isEditing={editingId === chat.id}
        isUpdatingRename={updateMut.isPending}
        pendingDeleteId={pendingDeleteId}
        pendingAutonameId={pendingAutonameId}
        onClearUnread={clearUnreadChat}
        onOpenParentChat={handleOpenParentChat}
        onAutoname={handleAutoname}
        onStartRename={handleStartRename}
        onSaveRename={handleSaveRename}
        onCancelRename={handleCancelRename}
        onExport={handleExport}
        onDelete={handleDelete}
      />
    );
  };

  return (
    <div className="w-72 border-r border-[var(--color-border)] bg-[var(--color-bg)] flex flex-col h-full shrink-0 z-30">
      <div className="p-4 border-b border-[var(--color-border)] bg-[var(--color-surface)]">
        <div className="flex flex-wrap gap-2 mb-4">
          <button
            type="button"
            onClick={handleCreateChat}
            disabled={createMut.isPending}
            className={`flex-1 min-w-[140px] flex items-center justify-center gap-2 rounded-xl py-2.5 text-sm font-semibold shadow-sm transition-all active:scale-95 ${
              createMut.isPending
                ? "bg-[var(--color-border)] text-[var(--color-text-muted)] cursor-not-allowed"
                : "bg-[var(--color-accent)] text-white hover:opacity-90"
            }`}>
            <Plus size={18} />
            <span>New Chat</span>
          </button>

          <select
            aria-label="Sort chats"
            value={sortBy}
            onChange={(e) => setSortBy(e.target.value as "date" | "name")}
            className="bg-[var(--color-surface-elevated)] border border-[var(--color-border)] rounded-xl px-3 py-2 text-sm text-[var(--color-text-primary)] shadow-sm focus:outline-none focus:border-[var(--color-accent)] transition-all">
            <option value="date">Sort by date</option>
            <option value="name">Sort by name</option>
          </select>

          <button
            type="button"
            onClick={handleExportCurrentChat}
            disabled={!currentChatId}
            title="Export active chat as re-importable JSON"
            className="flex items-center justify-center gap-1.5 bg-[var(--color-surface-elevated)] text-[var(--color-text-primary)] border border-[var(--color-border)] rounded-xl px-2.5 py-2 text-sm shadow-sm transition-all hover:bg-[var(--color-border)] disabled:opacity-40 disabled:cursor-not-allowed">
            <Download size={15} />
            <span>Export Chat</span>
          </button>

          <button
            type="button"
            aria-label="Export Markdown"
            onClick={handleExportCurrentChatMarkdown}
            disabled={!currentChatId}
            title="Export active chat as Markdown (.md)"
            className="flex items-center justify-center gap-1 bg-[var(--color-surface-elevated)] text-[var(--color-text-primary)] border border-[var(--color-border)] rounded-xl px-2.5 py-2 text-xs font-mono shadow-sm transition-all hover:bg-[var(--color-border)] disabled:opacity-40 disabled:cursor-not-allowed">
            <FileText size={14} />
            <span>MD</span>
          </button>

          <label
            className="flex items-center justify-center bg-[var(--color-surface-elevated)] hover:bg-[var(--color-border)] border border-[var(--color-border)] rounded-xl px-3 cursor-pointer transition-all text-[var(--color-text-primary)] shadow-sm"
            title="Import Chat">
            <input
              type="file"
              accept=".json"
              className="hidden"
              onChange={async (e) => {
                const input = e.target;
                const file = input.files?.[0];
                input.value = "";
                if (!file) return;
                try {
                  const content = await file.text();
                  const res = await fetch("/api/chats/import", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ content }),
                  });
                  if (!res.ok) {
                    addNotification(
                      await responseErrorMessage(res, "Failed to import chat."),
                      "error",
                    );
                    return;
                  }
                  const data = (await res.json()) as { id?: string };
                  await queryClient.invalidateQueries({ queryKey: ["chats"] });
                  if (data.id) {
                    navigate({ to: "/chat/$chatId", params: { chatId: data.id } });
                  }
                } catch (err: unknown) {
                  logError("Failed to import chat", err);
                  addNotification(
                    err instanceof Error ? err.message : "Failed to import chat.",
                    "error",
                  );
                }
              }}
            />
            <FileUp size={18} />
          </label>
        </div>

        <div className="relative">
          <Search
            size={16}
            className="absolute left-3 top-1/2 -translate-y-1/2 text-[var(--color-text-muted)]"
          />
          <input
            type="text"
            placeholder="Search chats & messages..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] rounded-xl pl-10 pr-3 py-2 text-sm focus:outline-none focus:border-[var(--color-accent)] transition-all shadow-inner"
          />
        </div>
      </div>

      <div ref={listScrollRef} className="flex-1 overflow-y-auto p-2 space-y-1 custom-scrollbar">
        {isLoading && sortedChats.length === 0 ? (
          <div className="h-full animate-pulse rounded-xl bg-[var(--color-surface)]" />
        ) : null}
        {sortedChats.length > VIRTUALIZE_SIDEBAR_THRESHOLD ? (
          <VirtualizedChatRows
            sortedChats={sortedChats}
            scrollRef={listScrollRef}
            renderRow={renderChatRow}
          />
        ) : (
          sortedChats.map(renderChatRow)
        )}
        {sortedChats.length === 0 && !isLoading && (
          <div className="flex flex-col items-center justify-center p-8 text-center text-[var(--color-text-muted)] opacity-50">
            <MessageSquare size={32} className="mb-2" />
            <p className="text-xs">Your transmission log is empty.</p>
          </div>
        )}

        {hasNextPage && (
          <button
            type="button"
            className="w-full text-xs text-center py-2 text-[var(--color-text-muted)] hover:text-[var(--color-text-primary)] hover:bg-[var(--color-surface)] rounded-xl transition-all"
            onClick={() => fetchNextPage()}
            disabled={isFetchingNextPage}>
            {isFetchingNextPage ? "Loading..." : "Load Older Chats"}
          </button>
        )}
      </div>
    </div>
  );
}
