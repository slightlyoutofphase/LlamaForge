/**
 * @packageDocumentation
 * Shared state interfaces and slice helper types for the client Zustand store.
 */

import type { StateCreator } from "zustand";
import type {
  AppProcessUsage,
  ChatContextUsage,
  ChatMediaSummary,
  ChatMessage,
  HardwareInfo,
  LlamaServerStatus,
  LoadModelRequest,
  ModelEntry,
  ModelLoadConfig,
} from "../../shared/types";

/**
 * A notification object for user-facing alerts.
 */
export interface Notification {
  /** Unique identifier for the notification. */
  id: string;
  /** Main message text. */
  message: string;
  /** Visual type for styling. */
  type: "error" | "info" | "success";
  /** Optional CTA label. */
  actionLabel?: string | undefined;
  /** Optional callback for the action. */
  action?: (() => void) | undefined;
}

/**
 * Metadata for the currently open chat session.
 */
export interface CurrentChatMetadata {
  /** Optional active system prompt preset ID. */
  systemPresetId?: string | null;
  /** Optional active inference preset ID. */
  inferencePresetId?: string | null;
  /** Optional display name of the active chat. */
  name?: string | null;
}

/**
 * Real-time or final statistics for the ongoing or last generation.
 */
export interface GenerationStats {
  /** Prompt tokens reused from KV cache. */
  tokensCached: number;
  /** Total predicted tokens reported by server timings (undefined while streaming before timings arrive). */
  totalPredicted?: number | undefined;
  /** Total prompt tokens evaluated. */
  tokensEvaluated?: number;
  /** Prompt token count for the current generation. */
  promptTokens?: number;
  /** Prompt tokens processed so far during active prefill (`prompt_progress`). */
  promptProgressProcessed?: number | undefined;
  /** Total prompt tokens scheduled for active prefill (`prompt_progress`). */
  promptProgressTotal?: number | undefined;
  /** Loaded context window size in tokens. */
  contextSize?: number;
  /** Output decode throughput in tokens per second. */
  tokensPerSecond?: number;
  /** Prompt evaluation throughput in tokens per second. */
  promptTokensPerSecond?: number;
  /** Reason generation stopped. */
  stopReason?: string | undefined;
  /** Frozen thinking duration once the think block has closed mid-stream. */
  thinkingDurationMs?: number | undefined;
}

/**
 * Slice owning global errors, toast notifications, and forwarding to the dedicated log store.
 */
export interface NotificationsSlice {
  /** Global error state for blocking overlays/banners. */
  errorMessage: string | null;
  /** Optional label for error retry/action. */
  errorActionLabel: string | null;
  /** Optional callback for error retry/action. */
  errorAction: (() => void) | null;
  /** List of active toast notifications. */
  notifications: Notification[];
  /** Sets a global error state. */
  setError: (
    message: string | null,
    actionLabel?: string | null,
    action?: (() => void) | null,
  ) => void;
  /** Clears the global error state. */
  clearError: () => void;
  /** Adds a new toast notification. */
  addNotification: (
    message: string,
    type?: "error" | "info" | "success",
    actionLabel?: string,
    action?: () => void,
  ) => void;
  /** Removes a notification by ID. */
  removeNotification: (id: string) => void;
  /** Adds a local log message to the UI console log store. */
  addLog: (level: "info" | "warn" | "error" | "debug" | "server", body: string) => void;
}

/**
 * Slice owning WebSocket lifecycle, reconnect state, and frame routing.
 */
export interface WsSlice {
  /** WebSocket connection status. */
  isConnected: boolean;
  /** Whether the client should attempt reconnects after WebSocket closes. */
  shouldReconnect: boolean;
  /** Establishes or re-establishes the WebSocket connection. */
  connectWs: (manual?: boolean) => void;
  /** Reloads client state that comes from the Bun process after the socket opens. */
  reloadServerBackedClientState: (options?: { invalidateQueries?: boolean }) => Promise<void>;
  /** Disconnects the WebSocket and suppresses automatic reconnect attempts. */
  disconnectWs: () => void;
}

/**
 * Slice owning active chat transcript state, pagination, streaming actions, and tool approvals.
 */
export interface ChatSessionSlice {
  /** Token occupancy of the currently selected conversation. */
  contextUsage: ChatContextUsage | null;
  /** Messages in the currently active chat view. */
  messages: ChatMessage[];
  /**
   * Stable prefix slice (`messages.slice(0, -1)`) preserved by reference across
   * live token frames so historical transcript rows never re-render at 60 fps.
   */
  historicalMessages: ChatMessage[];
  /**
   * Active streaming assistant message at the tail of `messages`, paired with
   * {@link historicalMessages} during live token streaming and cleared on stop.
   */
  streamingTailMessage: ChatMessage | null;
  /** UUID of the active chat session. */
  currentChatId: string | null;
  /** Metadata for active chat session (avoids double fetching). */
  currentChatMetadata: CurrentChatMetadata | null;
  /** Full-chat multimodal attachment summary spanning unloaded pagination pages. */
  currentChatMediaSummary: ChatMediaSummary | null;
  /** Whether a generation is currently in progress. */
  isGenerating: boolean;
  /** True from the start of a send until the POST finishes, before generation streaming. */
  isSending: boolean;
  /** Whether generation is paused pending tool-call approval. */
  isWaitingForToolApproval: boolean;
  /** Tool call identifier currently awaiting user approval, if any. */
  pendingToolCallId: string | null;
  /** Real-time statistics for the ongoing or last generation. */
  generationStats: GenerationStats | null;
  /** ID of the active generation session for the current chat. */
  currentGenerationId: string | null;
  /** Cache hit/miss statistics for the active chat. */
  promptCacheStats: { totalEvaluated: number; totalCached: number } | null;
  /** Total number of messages in the active chat (may differ from messages.length when paginated). */
  totalMessages: number;
  /** IDs of chats that have received updates while hidden. */
  unreadChatIds: string[];
  /**
   * True while a history mutation is waiting on the server.
   * Sending during this window would use a different transcript than the UI.
   */
  isSyncingHistory: boolean;
  /** Clears unread activity for a chat. */
  clearUnreadChat: (chatId: string) => void;
  /** Sends a message to the active chat via the streamProxy. */
  sendMessage: (content: string, files?: File[], inferencePresetId?: string) => Promise<void>;
  /** Interrupts an ongoing generation. */
  stopGeneration: () => void;
  /** Loads a chat session and its message history from the backend. */
  loadChat: (chatId: string) => Promise<void>;
  /** Clears active chat state. */
  unloadChat: () => void;
  /** Drops buffered WebSocket frames for a chat that is no longer needed. */
  discardPendingChatFrames: (chatId: string) => void;
  /** Fetches prompt cache statistics for a specific chat. */
  fetchPromptCacheStats: (chatId: string) => Promise<void>;
  /** Refreshes token occupancy for the currently selected conversation. */
  refreshContextUsage: (chatId?: string | null) => Promise<void>;
  /** Loads older messages for the current chat using the oldest loaded position as a cursor. */
  loadMoreMessages: () => Promise<void>;
  /** Updates fields on a message already present in the open transcript. */
  patchMessage: (
    messageId: string,
    updates: Partial<Pick<ChatMessage, "content" | "rawContent" | "thinkingContent">>,
  ) => void;
  /** Patches metadata for the currently open chat without refetching the transcript. */
  patchCurrentChatMetadata: (updates: Partial<CurrentChatMetadata>) => void;
  /** Sends a tool call resolution (approval/rejection) back to the server. Returns `true` when accepted. */
  approveToolCall: (
    messageId: string,
    toolCallId: string,
    approved: boolean,
    editedArguments?: string,
  ) => Promise<boolean>;
}

/**
 * Options for {@link ServerLifecycleSlice.fetchServerStatus}.
 */
export interface FetchServerStatusOptions {
  /** When true, leaves an existing global error banner intact during status reconciliation. */
  preserveError?: boolean;
}

/**
 * Slice owning hardware info, scanned models, process memory usage, and `llama-server` lifecycle.
 */
export interface ServerLifecycleSlice {
  /** Current hardware capabilities detected by the backend. */
  hardware: HardwareInfo | null;
  /** Lifecycle state of the llama-server process. */
  serverStatus: LlamaServerStatus;
  /** Real-time model loading percentage (`0`–`100`), or `null` when indeterminate or idle. */
  loadProgress: number | null;
  /** Active `llama-server` loading stage (`starting`, `text_model`, `spec_model`, `mmproj_model`, `finalizing`). */
  loadProgressStage: string | null;
  /** Human-readable description of the active model loading stage. */
  loadProgressDetail: string | null;
  /** List of all models found in the models directory. */
  models: ModelEntry[];
  /** Reference to the currently loaded model, if any. */
  loadedModel: ModelEntry | null;
  /** Load configuration of the currently running llama-server, if any. */
  loadedConfig: ModelLoadConfig | null;
  /** RAM and VRAM consumed by LlamaForge processes. */
  processUsage: AppProcessUsage | null;
  /** Fetches hardware info from the API. */
  fetchHardware: () => Promise<void>;
  /** Triggers a scan and fetch of available models. */
  fetchModels: () => Promise<void>;
  /** Forces a rescan of the models directory and updates the model list. */
  rescanModels: () => Promise<void>;
  /** Refreshes server and model load status. */
  fetchServerStatus: (options?: FetchServerStatusOptions) => Promise<void>;
  /** Refreshes RAM and VRAM usage for LlamaForge processes. */
  refreshProcessUsage: () => Promise<void>;
  /** Spawns the llama-server process with the given configuration. */
  loadModel: (config: LoadModelRequest) => Promise<boolean>;
  /** Terminates the active llama-server process. */
  unloadModel: () => Promise<void>;
}

/**
 * Complete application state combining all store slices.
 */
export type AppState = NotificationsSlice & WsSlice & ChatSessionSlice & ServerLifecycleSlice;

/** Zustand slice creator helper typed against {@link AppState}. */
export type AppSliceCreator<TSlice> = StateCreator<AppState, [], [], TSlice>;

/** Zustand `set` signature for {@link AppState}. */
export type StoreSet = Parameters<StateCreator<AppState, [], [], AppState>>[0];

/** Zustand `get` signature for {@link AppState}. */
export type StoreGet = Parameters<StateCreator<AppState, [], [], AppState>>[1];
