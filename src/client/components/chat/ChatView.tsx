/**
 * @packageDocumentation
 * The primary workspace component for active chat sessions.
 * Manages message display, input, preset switching, and model interaction state.
 */

import { resolveInferencePreset } from "@shared/inferencePresetResolve.js";
import { resolveEnabledLoraAdapters } from "@shared/llamaArgs.js";
import { INFERENCE_PRESET_BOUNDS, LOAD_PRESET_BOUNDS } from "@shared/presetBounds.js";
import { modelOptionLabel, presetMenuLabels } from "@shared/presetNames.js";
import { inferencePresetsForModel } from "@shared/presetScope.js";
import { chatTemplateSupportsToolCalling, modelPathsMatch } from "@shared/templateCapabilities.js";
import { parseToolCallsJson } from "@shared/toolCalls.js";
import type { ChatMessage, InferencePreset, RuntimeLoraAdapter } from "@shared/types.js";
import { useQueryClient } from "@tanstack/react-query";
import { useNavigate, useParams } from "@tanstack/react-router";
import { useVirtualizer } from "@tanstack/react-virtual";
import {
  Check,
  ChevronDown,
  ChevronUp,
  Cpu,
  FileText,
  Layers,
  MessageSquare,
  RefreshCw,
  Settings2,
  SlidersHorizontal,
  Terminal,
} from "lucide-react";
import { memo, type RefObject, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { prefillAssistantMessage, switchMessageSwipe } from "../../api";
import { request, responseErrorMessage } from "../../http";
import { logError } from "../../logger";
import {
  useActiveLoraAdapters,
  useBranchChat,
  useContinueChat,
  useInferencePresets,
  useRegenerateChat,
  useSettings,
  useSystemPresets,
  useUpdateActiveLoraAdapters,
  useUpdateChat,
  useUpdateInferencePreset,
  useUpdateMessage,
} from "../../queries";
import {
  acceptInboundGeneration,
  selectHistoricalMessages,
  selectStreamingTailMessage,
  useAppStore,
} from "../../store";
import { useUiStore } from "../../uiStore";
import { createViewportRectObserver, measureVirtualItemHeight } from "../../virtualizerHelpers";
import { NumberDraftInput } from "../DraftInputs";
import { InputBar } from "./InputBar";
import { MessageBubble } from "./MessageBubble";

/** Minimum visible message count before switching the transcript to virtualized rendering. */
const VIRTUALIZE_TRANSCRIPT_THRESHOLD = 30;

/** Fallback viewport rectangle when the chat scroller has not been laid out yet. */
const TRANSCRIPT_FALLBACK_RECT = { width: 800, height: 800 } as const;

/** Viewport-safe rect observer shared across virtualized transcript instances. */
const observeTranscriptRect = createViewportRectObserver(TRANSCRIPT_FALLBACK_RECT);

/**
 * Walks backward past tool-result rows to find a user turn that still has no
 * assistant reply — for example after the model response was deleted.
 *
 * @param messages - Full in-memory transcript for the current chat.
 * @returns The pending user message, or `undefined` when a reply already exists.
 */
export function getPendingPromptMessage(messages: readonly ChatMessage[]): ChatMessage | undefined {
  for (let i = messages.length - 1; i >= 0; i--) {
    const message = messages[i];
    if (!message || message.role === "tool") continue;
    return message.role === "user" ? message : undefined;
  }
  return undefined;
}

/**
 * Whether regenerating from `messageId` must fork a new chat so later user
 * turns on the current transcript are left intact.
 *
 * In-place regenerate is used when this turn is still the latest user prompt,
 * including the case where its assistant reply was deleted.
 *
 * @param messages - Current chat transcript in display order.
 * @param messageId - Message the user asked to regenerate from.
 * @returns `true` when a later user turn exists after `messageId`.
 */
export function regenerationRequiresBranch(
  messages: readonly Pick<ChatMessage, "id" | "role">[],
  messageId: string,
): boolean {
  const msgIndex = messages.findIndex((message) => message.id === messageId);
  if (msgIndex === -1) return false;
  return messages.slice(msgIndex + 1).some((message) => message.role === "user");
}

/**
 * Transcript kept for an in-place regenerate: the target user turn and everything
 * before it. Later assistant/tool rows are dropped so the replacement reply does
 * not append underneath the old one.
 *
 * Regenerating from an assistant or tool row walks back to that turn's user prompt.
 *
 * @param messages - Current chat transcript in display order.
 * @param messageId - Message the user asked to regenerate from.
 * @returns Messages through the associated user turn, inclusive.
 */
export function messagesKeptForInPlaceRegenerate(
  messages: readonly ChatMessage[],
  messageId: string,
): ChatMessage[] {
  const msgIndex = messages.findIndex((message) => message.id === messageId);
  if (msgIndex === -1) return [...messages];

  let keepThrough = msgIndex;
  const selected = messages[msgIndex];
  if (selected && selected.role !== "user") {
    keepThrough = msgIndex;
    while (keepThrough >= 0) {
      const current = messages[keepThrough];
      if (!current || current.role === "user") break;
      keepThrough--;
    }
  }
  if (keepThrough < 0) return messages.slice(0, msgIndex);
  return messages.slice(0, keepThrough + 1);
}

/**
 * Transcript remaining after deleting a message and every row after it.
 *
 * @param messages - Current chat transcript in display order.
 * @param messageId - Message the user asked to delete.
 * @returns Messages strictly before `messageId`, or a copy of `messages` when it is missing.
 */
export function messagesRemainingAfterDelete(
  messages: readonly ChatMessage[],
  messageId: string,
): ChatMessage[] {
  const msgIndex = messages.findIndex((message) => message.id === messageId);
  if (msgIndex === -1) return [...messages];
  return messages.slice(0, msgIndex);
}

/**
 * Adjusts the paginated message total after dropping trailing rows from the
 * currently loaded window, without pretending older unloaded rows are gone.
 *
 * @param totalMessages - Server-reported transcript length.
 * @param visibleCount - Number of messages currently loaded in the client.
 * @param remainingVisibleCount - Number of loaded messages kept after the drop.
 * @returns Updated total that preserves any older messages not in the window.
 */
export function totalMessagesAfterDrop(
  totalMessages: number,
  visibleCount: number,
  remainingVisibleCount: number,
): number {
  const dropped = Math.max(0, visibleCount - remainingVisibleCount);
  return Math.max(remainingVisibleCount, totalMessages - dropped);
}

/**
 * S12 fix: Lightweight inline display for tool execution results.
 * Renders as a collapsible card attached to the parent assistant message,
 * so tool outputs are visible without appearing as standalone message bubbles.
 *
 * @param props - Wrapper props containing the tool result message to display.
 * @returns Inline tool result card.
 */
function ToolResultInline({ message }: { message: ChatMessage }) {
  const [showResult, setShowResult] = useState(false);
  const contentPreview =
    message.content.length > 120 ? `${message.content.slice(0, 120)}...` : message.content;

  return (
    <div className="ml-1 mt-1 mb-4 border border-[var(--color-border)] rounded-xl bg-[var(--color-surface-elevated)]/50 overflow-hidden text-xs">
      <button
        type="button"
        onClick={() => setShowResult(!showResult)}
        className="w-full flex items-center justify-between px-3 py-2 hover:bg-[var(--color-bg)] transition-colors">
        <div className="flex items-center gap-2 text-[var(--color-text-muted)]">
          <Terminal size={12} className="text-[var(--color-accent)]" />
          <span className="font-mono font-semibold">
            Tool Result{message.toolCallId ? ` · ${message.toolCallId.slice(0, 8)}` : ""}
          </span>
          {!showResult && (
            <span className="text-[var(--color-text-muted)] truncate max-w-[300px]">
              — {contentPreview}
            </span>
          )}
        </div>
        {showResult ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
      </button>
      {showResult && (
        <div className="px-3 pb-3 pt-1 border-t border-[var(--color-border)]">
          <pre className="font-mono text-[var(--color-text-secondary)] bg-[var(--color-bg)] p-3 rounded-lg whitespace-pre-wrap break-all max-h-64 overflow-y-auto border border-[var(--color-border)]">
            {message.content}
          </pre>
        </div>
      )}
    </div>
  );
}

const assistantToolCallCache = new Map<
  string,
  { raw: string | undefined; parsed: ReturnType<typeof parseToolCallsJson> }
>();

/** Shared empty map reused when a chat has no tool-result messages so memoized bubbles keep identity equality. */
const EMPTY_TOOL_RESULTS: ReadonlyMap<string, ChatMessage> = new Map();

/**
 * Parses assistant tool calls once per message until `toolCallsJson` changes.
 *
 * Streaming tokens replace the message object without changing tool-call JSON,
 * so the chat view must not parse every row again on each token.
 *
 * @param messageId - Assistant message id.
 * @param toolCallsJson - Raw tool-call JSON stored on that message.
 * @returns Parsed tool calls, or `null` when the message has none.
 */
function cachedAssistantToolCalls(
  messageId: string,
  toolCallsJson: string | undefined,
): ReturnType<typeof parseToolCallsJson> {
  const cached = assistantToolCallCache.get(messageId);
  if (cached && cached.raw === toolCallsJson) return cached.parsed;
  const parsed = parseToolCallsJson(toolCallsJson);
  assistantToolCallCache.set(messageId, { raw: toolCallsJson, parsed });
  if (assistantToolCallCache.size > 2000) {
    const oldest = assistantToolCallCache.keys().next().value;
    if (oldest) assistantToolCallCache.delete(oldest);
  }
  return parsed;
}

/**
 * Isolated leaf component rendering live or final generation statistics above the composer.
 * Subscribing to `generationStats` here prevents the full {@link ChatView} tree from
 * re-rendering on high-frequency stats updates.
 *
 * @returns The generation stats bar, or `null` when no stats are available.
 */
function GenerationStatsBar() {
  const generationStats = useAppStore((s) => s.generationStats);
  const isGenerating = useAppStore((s) => s.isGenerating);
  if (!generationStats) return null;

  const hasContextError = generationStats.stopReason === "contextLengthReached";
  const hasCached = generationStats.tokensCached > 0;
  const hasPredicted = typeof generationStats.totalPredicted === "number";
  const hasPrefillProgress =
    isGenerating &&
    !hasPredicted &&
    typeof generationStats.promptProgressTotal === "number" &&
    generationStats.promptProgressTotal > 0;
  if (!hasContextError && !hasCached && !hasPredicted && !hasPrefillProgress) return null;

  return (
    <div className="w-full max-w-4xl flex justify-end mb-2 text-[10px] text-[var(--color-text-muted)] font-mono gap-4 animate-in fade-in slide-in-from-bottom-1 duration-300">
      {hasContextError && (
        <span className="text-red-400 font-bold flex items-center gap-1 uppercase tracking-widest">
          Context Window Exceeded
        </span>
      )}
      {hasCached && (
        <span className="flex items-center gap-1 text-[var(--color-success)]">
          <Check size={10} /> Tokens Cached: {generationStats.tokensCached}
        </span>
      )}
      {hasPrefillProgress && (
        <span>
          Prompt: {(generationStats.promptProgressProcessed ?? 0).toLocaleString()} /{" "}
          {(generationStats.promptProgressTotal ?? 0).toLocaleString()} tokens
        </span>
      )}
      {hasPredicted && <span>Predicted: {generationStats.totalPredicted} tokens</span>}
    </div>
  );
}

/** Shared callbacks passed to every message bubble in the transcript. */
interface TranscriptBubbleHandlers {
  /** Visual bubble presentation mode. */
  bubbleStyle: "bubble" | "flat" | "compact";
  /** Message ID currently switching swipes, or `null` when idle. */
  switchingSwipeMessageId: string | null;
  /** Callback to edit a message. */
  onEdit: (id: string, newContent: string) => void | Promise<void>;
  /** Callback to branch from a message. */
  onBranch: (id: string) => void;
  /** Callback to regenerate from a message. */
  onRegenerate: (id: string) => void;
  /** Callback to continue an assistant message. */
  onContinue: (id: string) => void;
  /** Callback to delete a single message. */
  onDeleteSingle: (id: string) => void;
  /** Callback to delete a message and subsequent turns. */
  onDelete: (id: string) => void;
  /** Callback to navigate assistant swipes. */
  onSwitchSwipe: (id: string, delta: -1 | 1) => void;
}

/**
 * Isolated quick-tune sampling popover so dragging sliders or editing draft
 * numbers only re-renders the popover instead of {@link ChatView} and the transcript.
 *
 * @param props - Active inference preset metadata and close/navigation callbacks.
 * @returns The quick-tune sampling popover panel.
 */
const QuickTunePopover = memo(function QuickTunePopover({
  activeInfPreset,
  activeInfLabel,
  onOpenFullEditor,
}: {
  activeInfPreset: InferencePreset;
  activeInfLabel: string;
  onOpenFullEditor: (presetId: string) => void;
}) {
  const updateInfPresetMut = useUpdateInferencePreset();
  const [draft, setDraft] = useState(() => ({
    temperature: activeInfPreset.temperature ?? 0.8,
    minP: activeInfPreset.minP ?? 0.05,
    topNSigma: activeInfPreset.topNSigma ?? -1,
    thinkingEnabled: activeInfPreset.thinkingEnabled ?? true,
    reasoningBudget: activeInfPreset.reasoningBudget ?? -1,
  }));
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setDraft({
      temperature: activeInfPreset.temperature ?? 0.8,
      minP: activeInfPreset.minP ?? 0.05,
      topNSigma: activeInfPreset.topNSigma ?? -1,
      thinkingEnabled: activeInfPreset.thinkingEnabled ?? true,
      reasoningBudget: activeInfPreset.reasoningBudget ?? -1,
    });
    setStatus(null);
    setError(null);
  }, [activeInfPreset]);

  return (
    <div
      data-testid="quick-tune-menu"
      className="absolute right-4 top-full z-50 mt-1 w-80 max-w-[calc(100%-2rem)] rounded-lg border border-[var(--color-border)] bg-[var(--color-surface-elevated)] p-3 shadow-xl space-y-3 text-xs">
      <div className="flex items-center justify-between border-b border-[var(--color-border)] pb-1.5 gap-2">
        <span
          className="text-[10px] font-bold uppercase tracking-wider text-[var(--color-text-muted)] truncate"
          title={activeInfLabel}>
          Quick Tune · {activeInfLabel}
        </span>
        {status && (
          <span className="text-[11px] text-[var(--color-success)] font-medium shrink-0">
            {status}
          </span>
        )}
      </div>

      <div className="space-y-1">
        <label htmlFor="quickTuneTemp" className="font-medium flex justify-between">
          <span>Temperature</span>
          <span className="font-mono text-[var(--color-text-muted)]">
            {draft.temperature.toFixed(2)}
          </span>
        </label>
        <input
          id="quickTuneTemp"
          type="range"
          min="0"
          max="2"
          step="0.05"
          value={draft.temperature}
          onChange={(e) => {
            setStatus(null);
            setError(null);
            setDraft((prev) => ({
              ...prev,
              temperature: parseFloat(e.target.value),
            }));
          }}
          disabled={updateInfPresetMut.isPending}
          className="w-full"
        />
      </div>

      <div className="space-y-1">
        <label htmlFor="quickTuneMinP" className="font-medium flex justify-between">
          <span>Min-P</span>
          <span className="font-mono text-[var(--color-text-muted)]">{draft.minP.toFixed(2)}</span>
        </label>
        <input
          id="quickTuneMinP"
          type="range"
          min="0"
          max="1"
          step="0.01"
          value={draft.minP}
          onChange={(e) => {
            setStatus(null);
            setError(null);
            setDraft((prev) => ({
              ...prev,
              minP: parseFloat(e.target.value),
            }));
          }}
          disabled={updateInfPresetMut.isPending}
          className="w-full"
        />
      </div>

      <div className="grid grid-cols-2 gap-2">
        <div className="space-y-1">
          <label htmlFor="quickTuneTopNSigma" className="block font-medium">
            Top-N-Sigma (-1=off)
          </label>
          <NumberDraftInput
            id="quickTuneTopNSigma"
            min={INFERENCE_PRESET_BOUNDS.topNSigma.min}
            max={INFERENCE_PRESET_BOUNDS.topNSigma.max}
            value={draft.topNSigma}
            onCommit={(val) => {
              setStatus(null);
              setError(null);
              setDraft((prev) => ({ ...prev, topNSigma: val ?? -1 }));
            }}
            disabled={updateInfPresetMut.isPending}
            className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] rounded px-2 py-1 font-mono text-xs"
          />
        </div>
        <div className="space-y-1">
          <label htmlFor="quickTuneBudget" className="block font-medium">
            Think Budget (-1=∞)
          </label>
          <NumberDraftInput
            id="quickTuneBudget"
            integer
            min={INFERENCE_PRESET_BOUNDS.reasoningBudget.min}
            max={INFERENCE_PRESET_BOUNDS.reasoningBudget.max}
            value={draft.reasoningBudget}
            onCommit={(val) => {
              setStatus(null);
              setError(null);
              setDraft((prev) => ({ ...prev, reasoningBudget: val ?? -1 }));
            }}
            disabled={updateInfPresetMut.isPending || !draft.thinkingEnabled}
            className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] rounded px-2 py-1 font-mono text-xs disabled:opacity-40"
          />
        </div>
      </div>

      <label className="flex items-center justify-between pt-1 cursor-pointer">
        <span className="font-medium">Thinking / CoT (`enable_thinking`)</span>
        <input
          id="quickTuneThinking"
          type="checkbox"
          checked={draft.thinkingEnabled}
          onChange={(e) => {
            setStatus(null);
            setError(null);
            setDraft((prev) => ({ ...prev, thinkingEnabled: e.target.checked }));
          }}
          disabled={updateInfPresetMut.isPending}
          className="accent-[var(--color-accent)]"
        />
      </label>

      {error && <p className="text-[11px] text-red-400">{error}</p>}

      <div className="flex items-center justify-between gap-2 pt-1.5 border-t border-[var(--color-border)]">
        <button
          type="button"
          onClick={() => onOpenFullEditor(activeInfPreset.id)}
          className="text-[11px] text-[var(--color-text-muted)] hover:text-[var(--color-accent)]">
          Full Editor
        </button>
        <button
          type="button"
          disabled={updateInfPresetMut.isPending}
          onClick={async () => {
            setError(null);
            setStatus(null);
            try {
              await updateInfPresetMut.mutateAsync({
                id: activeInfPreset.id,
                updates: {
                  temperature: draft.temperature,
                  minP: draft.minP,
                  topNSigma: draft.topNSigma,
                  thinkingEnabled: draft.thinkingEnabled,
                  reasoningBudget: draft.reasoningBudget,
                },
              });
              setStatus("Saved.");
            } catch (err: unknown) {
              setError(err instanceof Error ? err.message : "Failed to save sampling settings.");
            }
          }}
          className="px-3 py-1 rounded bg-[var(--color-accent)] text-white font-semibold hover:opacity-90 disabled:opacity-50">
          {updateInfPresetMut.isPending ? "Saving…" : "Apply"}
        </button>
      </div>
    </div>
  );
});

/**
 * Isolated live LoRA adapter scale popover so dragging scale sliders does not
 * re-render {@link ChatView} or reconcile the chat transcript.
 *
 * @param props - Active runtime adapters and generation lock flag.
 * @returns The live LoRA scale popover panel.
 */
const LiveLoraPopover = memo(function LiveLoraPopover({
  liveLoraAdapters,
  isGenerating,
}: {
  liveLoraAdapters: readonly RuntimeLoraAdapter[];
  isGenerating: boolean;
}) {
  const updateActiveLorasMut = useUpdateActiveLoraAdapters();
  const [draftScales, setDraftScales] = useState<Record<number, number>>(() => {
    const initial: Record<number, number> = {};
    for (const adapter of liveLoraAdapters) {
      initial[adapter.id] = adapter.scale;
    }
    return initial;
  });
  const [saveStatus, setSaveStatus] = useState<string | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);

  useEffect(() => {
    const nextDrafts: Record<number, number> = {};
    for (const adapter of liveLoraAdapters) {
      nextDrafts[adapter.id] = adapter.scale;
    }
    setDraftScales(nextDrafts);
    setSaveStatus(null);
    setSaveError(null);
  }, [liveLoraAdapters]);

  return (
    <div
      data-testid="live-lora-menu"
      className="absolute right-4 top-full z-50 mt-1 w-96 max-w-[calc(100%-2rem)] rounded-lg border border-[var(--color-border)] bg-[var(--color-surface-elevated)] p-3 shadow-xl space-y-3 text-xs">
      <div className="flex items-center justify-between border-b border-[var(--color-border)] pb-1.5">
        <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--color-text-muted)]">
          Live LoRA Scales (No Reload)
        </span>
        {saveStatus && (
          <span className="text-[11px] text-[var(--color-success)] font-medium">{saveStatus}</span>
        )}
      </div>
      <div className="space-y-2.5 max-h-72 overflow-y-auto">
        {liveLoraAdapters.map((adapter) => {
          const draftScale = draftScales[adapter.id] ?? adapter.scale;
          const sliderScale = Math.min(2, Math.max(-2, draftScale));
          const shortName =
            adapter.path
              .split(/[/\\]/)
              .pop()
              ?.replace(/\.gguf$/i, "") || adapter.path;
          const setDraft = (nextScale: number) => {
            setSaveStatus(null);
            setSaveError(null);
            setDraftScales((prev) => ({ ...prev, [adapter.id]: nextScale }));
          };
          return (
            <div
              key={adapter.id}
              className="p-2 rounded border border-[var(--color-border)] bg-[var(--color-bg)] space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <label
                  htmlFor={`liveLoraScale-${adapter.id}`}
                  className="font-medium truncate"
                  title={adapter.path}>
                  {shortName}
                </label>
                <div className="flex items-center gap-1 shrink-0">
                  <button
                    type="button"
                    onClick={() => setDraft(0)}
                    className="px-1.5 py-0.5 rounded border border-[var(--color-border)] text-[10px] font-mono hover:border-[var(--color-accent)]"
                    title="Mute adapter (scale 0)">
                    0
                  </button>
                  <button
                    type="button"
                    onClick={() => setDraft(1)}
                    className="px-1.5 py-0.5 rounded border border-[var(--color-border)] text-[10px] font-mono hover:border-[var(--color-accent)]"
                    title="Reset adapter scale to 1.0">
                    1.0
                  </button>
                </div>
              </div>
              <div className="flex items-center gap-2">
                <input
                  aria-label={`Live LoRA scale slider for ${shortName}`}
                  type="range"
                  min="-2"
                  max="2"
                  step="0.05"
                  value={sliderScale}
                  onChange={(e) => setDraft(parseFloat(e.target.value))}
                  disabled={isGenerating || updateActiveLorasMut.isPending}
                  className="flex-1"
                />
                <NumberDraftInput
                  id={`liveLoraScale-${adapter.id}`}
                  min={LOAD_PRESET_BOUNDS.loraScale.min}
                  max={LOAD_PRESET_BOUNDS.loraScale.max}
                  value={draftScale}
                  onCommit={(val) => setDraft(val ?? adapter.scale)}
                  disabled={isGenerating || updateActiveLorasMut.isPending}
                  className="w-16 bg-[var(--color-surface)] border border-[var(--color-border)] rounded px-1.5 py-0.5 font-mono text-xs text-right"
                />
              </div>
            </div>
          );
        })}
      </div>
      {saveError && <p className="text-[11px] text-red-400">{saveError}</p>}
      <div className="flex items-center justify-end gap-2 pt-1 border-t border-[var(--color-border)]">
        <button
          type="button"
          disabled={isGenerating || updateActiveLorasMut.isPending}
          onClick={async () => {
            setSaveError(null);
            setSaveStatus(null);
            const updates = liveLoraAdapters.map((adapter) => ({
              id: adapter.id,
              scale: draftScales[adapter.id] ?? adapter.scale,
            }));
            try {
              const latest = await updateActiveLorasMut.mutateAsync(updates);
              useAppStore.setState((state) => {
                if (!state.loadedConfig?.loraAdapters) return state;
                return {
                  loadedConfig: {
                    ...state.loadedConfig,
                    loraAdapters: state.loadedConfig.loraAdapters.map((cfg) => {
                      const match = latest.find((item) => modelPathsMatch(item.path, cfg.path));
                      return match ? { ...cfg, scale: match.scale } : cfg;
                    }),
                  },
                };
              });
              setSaveStatus("Applied.");
            } catch (err: unknown) {
              setSaveError(err instanceof Error ? err.message : "Failed to apply LoRA scales.");
            }
          }}
          className="px-3 py-1 rounded bg-[var(--color-accent)] text-white font-semibold hover:opacity-90 disabled:opacity-50">
          {updateActiveLorasMut.isPending ? "Applying…" : "Apply Scales"}
        </button>
      </div>
    </div>
  );
});

/**
 * Virtualized renderer for long historical transcripts (`> 30` visible messages)
 * powered by `@tanstack/react-virtual`.
 *
 * Uses `flow-root` wrappers so `MessageBubble` vertical margins are included in
 * measured row heights without collapsing or clipping overlays.
 *
 * @param props - Historical visible messages, scroll container ref, and bubble handlers.
 * @returns Virtualized message list container.
 */
const VirtualizedHistoricalList = memo(function VirtualizedHistoricalList({
  visibleMessages,
  scrollContainerRef,
  toolResultsByCallId,
  latestAssistantId,
  hasStreamingTail,
  isGenerating,
  isWaitingForToolApproval,
  pendingToolCallId,
  handlers,
}: {
  visibleMessages: readonly ChatMessage[];
  scrollContainerRef: RefObject<HTMLDivElement | null>;
  toolResultsByCallId: ReadonlyMap<string, ChatMessage>;
  latestAssistantId: string | null;
  hasStreamingTail: boolean;
  isGenerating: boolean;
  isWaitingForToolApproval: boolean;
  pendingToolCallId: string | null;
  handlers: TranscriptBubbleHandlers;
}) {
  const virtualizer = useVirtualizer({
    count: visibleMessages.length,
    getScrollElement: () => scrollContainerRef.current,
    estimateSize: () => 180,
    overscan: 8,
    initialRect: TRANSCRIPT_FALLBACK_RECT,
    observeElementRect: observeTranscriptRect,
    measureElement: measureVirtualItemHeight,
    getItemKey: (index) => visibleMessages[index]?.id || index,
  });

  const virtualItems = virtualizer.getVirtualItems();

  return (
    <div
      style={{
        height: `${virtualizer.getTotalSize()}px`,
        width: "100%",
        position: "relative",
      }}>
      {virtualItems.map((virtualItem) => {
        const msg = visibleMessages[virtualItem.index];
        if (!msg) return null;
        const isLatestAsst =
          !hasStreamingTail && msg.role === "assistant" && msg.id === latestAssistantId;
        const activePending =
          isLatestAsst && isWaitingForToolApproval ? (pendingToolCallId ?? "__any__") : null;
        const isRowStreaming =
          !hasStreamingTail &&
          isGenerating &&
          virtualItem.index === visibleMessages.length - 1 &&
          msg.role === "assistant";
        const parsedToolCalls =
          msg.role === "assistant" ? cachedAssistantToolCalls(msg.id, msg.toolCallsJson) : null;
        return (
          <div
            key={virtualItem.key}
            data-index={virtualItem.index}
            ref={virtualizer.measureElement}
            className="flow-root"
            style={{
              position: "absolute",
              top: 0,
              left: 0,
              width: "100%",
              transform: `translateY(${virtualItem.start}px)`,
            }}>
            <MessageBubble
              bubbleStyle={handlers.bubbleStyle}
              message={msg}
              isStreaming={isRowStreaming}
              parsedToolCalls={parsedToolCalls}
              toolResultsByCallId={toolResultsByCallId}
              isLatestAssistant={isLatestAsst}
              activePendingToolCallId={activePending}
              onEdit={handlers.onEdit}
              onBranch={handlers.onBranch}
              onRegenerate={handlers.onRegenerate}
              onContinue={handlers.onContinue}
              onDeleteSingle={handlers.onDeleteSingle}
              onDelete={handlers.onDelete}
              onSwitchSwipe={handlers.onSwitchSwipe}
              isSwitchingSwipe={handlers.switchingSwipeMessageId === msg.id}
            />
          </div>
        );
      })}
    </div>
  );
});

/**
 * Isolated historical transcript list subscribed to {@link selectHistoricalMessages}.
 *
 * Because `historicalMessages` preserves referential identity across every streamed
 * token frame, this entire list skips React reconciliation at 60fps while the
 * tail assistant message streams in {@link StreamingTailRow}.
 *
 * @param props - Scroll container ref and stable message action handlers.
 * @returns Rendered historical transcript rows and any orphaned tool-result cards.
 */
const HistoricalTranscriptList = memo(function HistoricalTranscriptList({
  scrollContainerRef,
  handlers,
}: {
  scrollContainerRef: RefObject<HTMLDivElement | null>;
  handlers: TranscriptBubbleHandlers;
}) {
  const historicalMessages = useAppStore(selectHistoricalMessages);
  const hasStreamingTail = useAppStore((s) => selectStreamingTailMessage(s) !== null);
  const isGenerating = useAppStore((s) => s.isGenerating);
  const isWaitingForToolApproval = useAppStore((s) => s.isWaitingForToolApproval);
  const pendingToolCallId = useAppStore((s) => s.pendingToolCallId);

  const visibleMessages = useMemo(
    () => historicalMessages.filter((msg) => msg.role !== "tool"),
    [historicalMessages],
  );

  const prevToolResultsRef = useRef<ReadonlyMap<string, ChatMessage>>(EMPTY_TOOL_RESULTS);
  const toolResultsByCallId = useMemo(() => {
    let next: Map<string, ChatMessage> | null = null;
    for (const message of historicalMessages) {
      if (message.role === "tool" && message.toolCallId) {
        if (!next) next = new Map();
        next.set(message.toolCallId, message);
      }
    }
    if (!next) {
      prevToolResultsRef.current = EMPTY_TOOL_RESULTS;
      return EMPTY_TOOL_RESULTS;
    }
    const prev = prevToolResultsRef.current;
    if (prev.size === next.size) {
      let identical = true;
      for (const [callId, msg] of next) {
        if (prev.get(callId) !== msg) {
          identical = false;
          break;
        }
      }
      if (identical) return prev;
    }
    prevToolResultsRef.current = next;
    return next;
  }, [historicalMessages]);

  const latestAssistantId = useMemo(() => {
    for (let i = historicalMessages.length - 1; i >= 0; i--) {
      const candidate = historicalMessages[i];
      if (candidate?.role === "assistant") {
        return candidate.id;
      }
    }
    return null;
  }, [historicalMessages]);

  const orphanedToolMessages = useMemo(() => {
    let hasToolRows = false;
    for (const message of historicalMessages) {
      if (message.role === "tool") {
        hasToolRows = true;
        break;
      }
    }
    if (!hasToolRows) return [];

    const matchedIds = new Set<string>();
    for (const message of historicalMessages) {
      if (message.role !== "assistant" || !message.toolCallsJson) continue;
      const calls = cachedAssistantToolCalls(message.id, message.toolCallsJson);
      if (!calls) continue;
      for (const tc of calls) {
        if (tc?.id) matchedIds.add(tc.id);
      }
    }

    return historicalMessages.filter(
      (message) =>
        message.role === "tool" && (!message.toolCallId || !matchedIds.has(message.toolCallId)),
    );
  }, [historicalMessages]);

  return (
    <>
      {visibleMessages.length > VIRTUALIZE_TRANSCRIPT_THRESHOLD ? (
        <VirtualizedHistoricalList
          visibleMessages={visibleMessages}
          scrollContainerRef={scrollContainerRef}
          toolResultsByCallId={toolResultsByCallId}
          latestAssistantId={latestAssistantId}
          hasStreamingTail={hasStreamingTail}
          isGenerating={isGenerating}
          isWaitingForToolApproval={isWaitingForToolApproval}
          pendingToolCallId={pendingToolCallId}
          handlers={handlers}
        />
      ) : (
        visibleMessages.map((msg, i, arr) => {
          const isLatestAsst =
            !hasStreamingTail && msg.role === "assistant" && msg.id === latestAssistantId;
          const activePending =
            isLatestAsst && isWaitingForToolApproval ? (pendingToolCallId ?? "__any__") : null;
          const isRowStreaming =
            !hasStreamingTail && isGenerating && i === arr.length - 1 && msg.role === "assistant";
          const parsedToolCalls =
            msg.role === "assistant" ? cachedAssistantToolCalls(msg.id, msg.toolCallsJson) : null;
          return (
            <div key={msg.id || i}>
              <MessageBubble
                bubbleStyle={handlers.bubbleStyle}
                message={msg}
                isStreaming={isRowStreaming}
                parsedToolCalls={parsedToolCalls}
                toolResultsByCallId={toolResultsByCallId}
                isLatestAssistant={isLatestAsst}
                activePendingToolCallId={activePending}
                onEdit={handlers.onEdit}
                onBranch={handlers.onBranch}
                onRegenerate={handlers.onRegenerate}
                onContinue={handlers.onContinue}
                onDeleteSingle={handlers.onDeleteSingle}
                onDelete={handlers.onDelete}
                onSwitchSwipe={handlers.onSwitchSwipe}
                isSwitchingSwipe={handlers.switchingSwipeMessageId === msg.id}
              />
            </div>
          );
        })
      )}
      {orphanedToolMessages.map((toolMsg) => (
        <ToolResultInline key={toolMsg.id} message={toolMsg} />
      ))}
    </>
  );
});

/**
 * Isolated leaf rendering ONLY the active streaming assistant message at the
 * tail of the transcript, plus throttled auto-scroll pinning during streaming.
 *
 * Keeps high-frequency token updates out of {@link ChatView} and
 * {@link HistoricalTranscriptList}.
 *
 * @param props - Scroll helpers and stable message action handlers.
 * @returns The streaming assistant bubble row, or `null` when idle.
 */
const StreamingTailRow = memo(function StreamingTailRow({
  bottomRef,
  isAutoScrollRef,
  handlers,
}: {
  bottomRef: RefObject<HTMLDivElement | null>;
  isAutoScrollRef: RefObject<boolean>;
  handlers: TranscriptBubbleHandlers;
}) {
  const streamingTail = useAppStore(selectStreamingTailMessage);
  const isGenerating = useAppStore((s) => s.isGenerating);
  const isWaitingForToolApproval = useAppStore((s) => s.isWaitingForToolApproval);
  const pendingToolCallId = useAppStore((s) => s.pendingToolCallId);
  const lastScrollTimeRef = useRef<number>(0);
  const scrollRafRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (scrollRafRef.current !== null) {
        cancelAnimationFrame(scrollRafRef.current);
        scrollRafRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    if (!streamingTail || !isGenerating || !isAutoScrollRef.current) return;
    const now = Date.now();
    if (now - lastScrollTimeRef.current <= 100 || scrollRafRef.current !== null) return;
    lastScrollTimeRef.current = now;
    scrollRafRef.current = requestAnimationFrame(() => {
      scrollRafRef.current = null;
      if (!isAutoScrollRef.current) return;
      bottomRef.current?.scrollIntoView({ behavior: "instant" });
    });
  }, [bottomRef, isAutoScrollRef, isGenerating, streamingTail]);

  if (!streamingTail) return null;

  const activePending = isWaitingForToolApproval ? (pendingToolCallId ?? "__any__") : null;
  const parsedToolCalls =
    streamingTail.role === "assistant"
      ? cachedAssistantToolCalls(streamingTail.id, streamingTail.toolCallsJson)
      : null;
  return (
    <div>
      <MessageBubble
        bubbleStyle={handlers.bubbleStyle}
        message={streamingTail}
        isStreaming={isGenerating && streamingTail.role === "assistant"}
        parsedToolCalls={parsedToolCalls}
        toolResultsByCallId={EMPTY_TOOL_RESULTS}
        isLatestAssistant={streamingTail.role === "assistant"}
        activePendingToolCallId={activePending}
        onEdit={handlers.onEdit}
        onBranch={handlers.onBranch}
        onRegenerate={handlers.onRegenerate}
        onContinue={handlers.onContinue}
        onDeleteSingle={handlers.onDeleteSingle}
        onDelete={handlers.onDelete}
        onSwitchSwipe={handlers.onSwitchSwipe}
        isSwitchingSwipe={handlers.switchingSwipeMessageId === streamingTail.id}
      />
    </div>
  );
});

/**
 * Main chat view container.
 * Handles scrolling, branching logic, regeneration, and preset switching chips.
 *
 * @returns React functional component.
 */
export function ChatView() {
  const queryClient = useQueryClient();
  const { chatId } = useParams({ from: "/chat/$chatId" });
  const messageCount = useAppStore((s) => s.messages.length);
  const pendingPromptId = useAppStore((s) => getPendingPromptMessage(s.messages)?.id ?? null);
  const isGenerating = useAppStore((s) => s.isGenerating);
  const isSending = useAppStore((s) => s.isSending);
  const isWaitingForToolApproval = useAppStore((s) => s.isWaitingForToolApproval);
  const serverStatus = useAppStore((s) => s.serverStatus);
  const currentChatId = useAppStore((s) => s.currentChatId);
  const currentChatMetadata = useAppStore((s) => s.currentChatMetadata);
  const loadChat = useAppStore((s) => s.loadChat);
  const sendMessage = useAppStore((s) => s.sendMessage);
  const stopGeneration = useAppStore((s) => s.stopGeneration);
  const loadedModel = useAppStore((s) => s.loadedModel);
  const models = useAppStore((s) => s.models);
  const loadedConfig = useAppStore((s) => s.loadedConfig);
  const toolsCapable = useMemo(
    () =>
      chatTemplateSupportsToolCalling(
        loadedConfig?.chatTemplateContent,
        loadedModel?.metadata?.chatTemplate,
        loadedModel?.metadata?.hasToolCalling,
      ),
    [
      loadedConfig?.chatTemplateContent,
      loadedModel?.metadata?.chatTemplate,
      loadedModel?.metadata?.hasToolCalling,
    ],
  );
  const setError = useAppStore((s) => s.setError);
  const errorMessage = useAppStore((s) => s.errorMessage);
  const isConnected = useAppStore((s) => s.isConnected);
  const totalMessages = useAppStore((s) => s.totalMessages);
  const loadMoreMessages = useAppStore((s) => s.loadMoreMessages);
  const unloadChat = useAppStore((s) => s.unloadChat);
  const setRightPanelView = useUiStore((s) => s.setRightPanelView);
  const bottomRef = useRef<HTMLDivElement>(null);
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const pinnedScrollChatIdRef = useRef<string | null>(null);
  const loadingOlderLockRef = useRef(false);
  const [isLoadingOlder, setIsLoadingOlder] = useState(false);
  const [switchingSwipeMessageId, setSwitchingSwipeMessageId] = useState<string | null>(null);
  const [isAutoScroll, setIsAutoScroll] = useState(true);
  const [showInfSwitch, setShowInfSwitch] = useState(false);
  const [showSysSwitch, setShowSysSwitch] = useState(false);
  const [showLoraPopover, setShowLoraPopover] = useState(false);
  const [showQuickTune, setShowQuickTune] = useState(false);
  const headerMenuRef = useRef<HTMLDivElement>(null);
  const isAutoScrollRef = useRef(true);
  isAutoScrollRef.current = isAutoScroll;
  const configuredLoras = useMemo(
    () => (loadedConfig ? resolveEnabledLoraAdapters(loadedConfig) : []),
    [loadedConfig],
  );
  const hasRunningLoras = serverStatus === "running" && configuredLoras.length > 0;
  const { data: runtimeLoras } = useActiveLoraAdapters(hasRunningLoras);
  const liveLoraAdapters: RuntimeLoraAdapter[] = useMemo(() => {
    if (runtimeLoras && runtimeLoras.length > 0) return runtimeLoras;
    return configuredLoras.map((adapter, id) => ({
      id,
      path: adapter.path,
      scale: adapter.scale,
    }));
  }, [configuredLoras, runtimeLoras]);

  useEffect(() => {
    if (!hasRunningLoras && showLoraPopover) {
      setShowLoraPopover(false);
    }
  }, [hasRunningLoras, showLoraPopover]);

  // Close preset, quick-tune, and live-LoRA dropdowns on outside click or Escape key.
  useEffect(() => {
    if (!showInfSwitch && !showSysSwitch && !showLoraPopover && !showQuickTune) return;
    /**
     * Closes header popovers when the user clicks outside the chat header.
     *
     * @param e - Mouse event raised on the document.
     * @returns No return value.
     */
    const handleClickOutside = (e: MouseEvent) => {
      if (headerMenuRef.current && !headerMenuRef.current.contains(e.target as Node)) {
        setShowInfSwitch(false);
        setShowSysSwitch(false);
        setShowLoraPopover(false);
        setShowQuickTune(false);
      }
    };
    /**
     * Closes header popovers when the user presses Escape.
     *
     * @param e - Keyboard event raised on the document.
     * @returns No return value.
     */
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setShowInfSwitch(false);
        setShowSysSwitch(false);
        setShowLoraPopover(false);
        setShowQuickTune(false);
      }
    };
    document.addEventListener("mousedown", handleClickOutside);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("mousedown", handleClickOutside);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [showInfSwitch, showSysSwitch, showLoraPopover, showQuickTune]);

  const { data: infPresets } = useInferencePresets();
  const { data: chatBubbleStyle } = useSettings((s) => s.chatBubbleStyle);
  const { data: sysPresets } = useSystemPresets();

  const { mutateAsync: branchChatAsync } = useBranchChat();
  const { mutate: persistChatUpdates } = useUpdateChat();
  const { mutateAsync: updateMessageAsync } = useUpdateMessage();
  const { mutateAsync: regenerateChatAsync } = useRegenerateChat();
  const { mutateAsync: continueChatAsync } = useContinueChat();
  const navigate = useNavigate();

  const [selectedInfPresets, setSelectedInfPresets] = useState<Record<string, string>>(() => {
    try {
      return JSON.parse(localStorage.getItem("lf_selectedInfPresets") || "{}");
    } catch {
      return {};
    }
  });

  const didMountSelectedInfPresetsRef = useRef(false);
  useEffect(() => {
    if (!didMountSelectedInfPresetsRef.current) {
      didMountSelectedInfPresetsRef.current = true;
      return;
    }
    try {
      localStorage.setItem("lf_selectedInfPresets", JSON.stringify(selectedInfPresets));
    } catch {
      // Ignore storage quota / privacy-mode errors.
    }
  }, [selectedInfPresets]);

  const activeInfPreset = useMemo(
    () =>
      resolveInferencePreset(infPresets ?? [], {
        chatPresetId: currentChatMetadata?.inferencePresetId,
        preferredPresetId: loadedModel ? selectedInfPresets[loadedModel.primaryPath] : undefined,
        modelPath: loadedModel?.primaryPath,
      }),
    [currentChatMetadata?.inferencePresetId, infPresets, loadedModel, selectedInfPresets],
  );
  const visibleInfPresets = useMemo(() => {
    const applicable = inferencePresetsForModel(infPresets ?? [], loadedModel?.primaryPath);
    if (!activeInfPreset || applicable.some((preset) => preset.id === activeInfPreset.id)) {
      return applicable;
    }
    return [activeInfPreset, ...applicable];
  }, [activeInfPreset, infPresets, loadedModel?.primaryPath]);
  const modelCatalog = useMemo(
    () => models.filter((model) => !model.metadata?.isDraftModel),
    [models],
  );
  const modelLabel = useMemo(
    () => (loadedModel ? modelOptionLabel(loadedModel, modelCatalog) : "No Model Loaded"),
    [loadedModel, modelCatalog],
  );
  const infLabels = useMemo(() => presetMenuLabels(visibleInfPresets), [visibleInfPresets]);
  const activeInfLabel = activeInfPreset
    ? (infLabels.get(activeInfPreset.id) ?? activeInfPreset.name)
    : "Standard";

  const activeSysPreset = useMemo(
    () => sysPresets?.find((p) => p.id === currentChatMetadata?.systemPresetId),
    [currentChatMetadata?.systemPresetId, sysPresets],
  );
  const bubbleStyle = chatBubbleStyle ?? "bubble";

  useEffect(() => {
    // Reset auto-scroll and older-page UI lock whenever switching conversations.
    setIsAutoScroll(true);
    setIsLoadingOlder(false);
    loadingOlderLockRef.current = false;

    // S12 fix: only load if we have a real target chat ID from the route.
    // If we're on a virtual path or the home page, don't try to load anything from the server.
    // Depend on the route id only. loadChat clears currentChatId while the request is in
    // flight, and including that value here would fetch the same chat twice.
    if (!chatId || chatId === "default" || chatId === "default-chat") {
      if (useAppStore.getState().currentChatId) {
        unloadChat();
      }
      return;
    }

    if (useAppStore.getState().currentChatId !== chatId) {
      loadChat(chatId);
    }
  }, [chatId, loadChat, unloadChat]);

  useEffect(() => {
    if (
      (chatId === "default-chat" || chatId === "default") &&
      currentChatId &&
      currentChatId !== "default-chat" &&
      currentChatId !== "default" &&
      currentChatId !== chatId
    ) {
      navigate({ to: "/chat/$chatId", params: { chatId: currentChatId }, replace: true });
    }
  }, [currentChatId, chatId, navigate]);

  const isSyncingHistory = useAppStore((s) => s.isSyncingHistory);
  const requestInFlight = isGenerating || isWaitingForToolApproval || isSyncingHistory;
  const activeInfPresetId = activeInfPreset?.id;
  const persistedInferencePresetId = currentChatMetadata?.inferencePresetId;
  const hasChatMetadata = Boolean(currentChatMetadata);
  const handleSendMessage = useCallback(
    (content: string, files: File[]) => sendMessage(content, files, activeInfPresetId),
    [sendMessage, activeInfPresetId],
  );

  useEffect(() => {
    if (!currentChatId || !activeInfPresetId || !hasChatMetadata) return;
    // Only auto-bind chats that have no persisted preset yet; never overwrite a chat's saved preset.
    if (persistedInferencePresetId != null) return;

    const state = useAppStore.getState();
    if (state.currentChatId !== currentChatId) return;

    // Bind locally first. The mutation object from useMutation changes on every
    // in-flight PUT, and new chats start with a null preset id — without this,
    // the effect re-enters and floods PUT /api/chats/:id.
    state.patchCurrentChatMetadata({ inferencePresetId: activeInfPresetId });
    persistChatUpdates({ id: currentChatId, updates: { inferencePresetId: activeInfPresetId } });
  }, [
    activeInfPresetId,
    currentChatId,
    hasChatMetadata,
    persistChatUpdates,
    persistedInferencePresetId,
  ]);

  /**
   * Tracks whether the chat scroller is still close enough to the bottom for auto-scroll.
   *
   * @returns No return value.
   */
  const handleScroll = () => {
    if (!scrollContainerRef.current) return;
    const { scrollTop, scrollHeight, clientHeight } = scrollContainerRef.current;
    // Auto-scroll if we are within 50px of the bottom
    const isAtBottom = scrollHeight - Math.ceil(scrollTop) - clientHeight < 50;
    isAutoScrollRef.current = isAtBottom;
    setIsAutoScroll(isAtBottom);
  };

  const autoScrollRafRef = useRef<number | null>(null);
  const wasGeneratingForScrollRef = useRef<boolean>(isGenerating);

  useEffect(() => {
    if (!currentChatId) {
      pinnedScrollChatIdRef.current = null;
      return;
    }
    if (messageCount === 0 || pinnedScrollChatIdRef.current === currentChatId) return;
    const container = scrollContainerRef.current;
    if (!container) return;
    pinnedScrollChatIdRef.current = currentChatId;
    requestAnimationFrame(() => {
      if (pinnedScrollChatIdRef.current !== currentChatId) return;
      const node = scrollContainerRef.current;
      if (!node) return;
      node.scrollTop = node.scrollHeight;
    });
  }, [currentChatId, messageCount]);

  /**
   * Loads older messages without jumping the viewport back to the top.
   *
   * @returns A promise that resolves after the scroll position has been restored.
   */
  const handleLoadOlder = async () => {
    if (loadingOlderLockRef.current) return;
    loadingOlderLockRef.current = true;
    setIsLoadingOlder(true);
    const container = scrollContainerRef.current;
    const previousHeight = container?.scrollHeight ?? 0;
    const previousTop = container?.scrollTop ?? 0;
    const chatIdAtStart = currentChatId;
    try {
      await loadMoreMessages();
      if (useAppStore.getState().currentChatId !== chatIdAtStart) return;
      requestAnimationFrame(() => {
        if (useAppStore.getState().currentChatId !== chatIdAtStart) return;
        const node = scrollContainerRef.current;
        if (!node) return;
        node.scrollTop = node.scrollHeight - previousHeight + previousTop;
      });
    } finally {
      loadingOlderLockRef.current = false;
      setIsLoadingOlder(false);
    }
  };

  useEffect(() => {
    if (!isAutoScroll && autoScrollRafRef.current !== null) {
      cancelAnimationFrame(autoScrollRafRef.current);
      autoScrollRafRef.current = null;
    }
  }, [isAutoScroll]);

  useEffect(() => {
    return () => {
      if (autoScrollRafRef.current !== null) {
        cancelAnimationFrame(autoScrollRafRef.current);
        autoScrollRafRef.current = null;
      }
    };
  }, []);

  // biome-ignore lint/correctness/useExhaustiveDependencies: Scroll when message count grows during generation or right as generation finishes
  useEffect(() => {
    const justFinished = wasGeneratingForScrollRef.current && !isGenerating;
    wasGeneratingForScrollRef.current = isGenerating;
    if (!isAutoScroll) return;
    const shouldScrollNow = justFinished || isGenerating;
    if (!shouldScrollNow || autoScrollRafRef.current !== null) return;
    autoScrollRafRef.current = requestAnimationFrame(() => {
      autoScrollRafRef.current = null;
      if (!isAutoScrollRef.current) return;
      bottomRef.current?.scrollIntoView({ behavior: "instant" });
    });
  }, [messageCount, isGenerating, isAutoScroll]);

  const handleEdit = useCallback(
    async (messageId: string, newContent: string) => {
      const { currentChatId: targetChatId, messages, setError } = useAppStore.getState();
      if (!targetChatId) {
        const error = new Error("No active chat available for editing.");
        setError(error.message);
        throw error;
      }
      const msgIndex = messages.findIndex((m) => m.id === messageId);
      if (msgIndex === -1) {
        const error = new Error("Message not found for editing.");
        setError(error.message);
        throw error;
      }
      const msg = messages[msgIndex];
      if (!msg) {
        const error = new Error("Unable to resolve message for editing.");
        setError(error.message);
        throw error;
      }

      try {
        if (msg.role === "user") {
          if (!regenerationRequiresBranch(messages, messageId)) {
            await updateMessageAsync({
              chatId: targetChatId,
              messageId,
              content: newContent,
            });
            if (useAppStore.getState().currentChatId !== targetChatId) return;
            const updated = messages.map((message) =>
              message.id === messageId
                ? { ...message, content: newContent, rawContent: newContent }
                : message,
            );
            const kept = messagesKeptForInPlaceRegenerate(updated, messageId);
            acceptInboundGeneration();
            useAppStore.setState({
              messages: kept,
              totalMessages: totalMessagesAfterDrop(
                useAppStore.getState().totalMessages,
                updated.length,
                kept.length,
              ),
              isGenerating: true,
              generationStats: null,
            });
            const res = await request(`/api/chats/${targetChatId}/regenerate`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ discardSwipes: true }),
            });
            if (!res.ok) {
              throw new Error(await responseErrorMessage(res, "Regeneration failed"));
            }
          } else {
            const res = await request(`/api/chats/${targetChatId}/branch-and-edit`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ messageId, newContent }),
            });
            if (!res.ok) {
              const errorBody = await res.text().catch(() => "");
              throw new Error(
                `Branch and Edit failed: ${res.status}${errorBody ? `: ${errorBody}` : ""}`,
              );
            }
            const data = await res.json();
            const newChatId = data?.id;
            if (!newChatId) throw new Error("Response missing chat id.");

            void queryClient.invalidateQueries({ queryKey: ["chats"] });
            if (useAppStore.getState().currentChatId === targetChatId) {
              navigate({ to: "/chat/$chatId", params: { chatId: newChatId } });
            }
          }
        } else {
          await updateMessageAsync({
            chatId: targetChatId,
            messageId,
            content: newContent,
            ...(msg.thinkingContent !== undefined ? { thinkingContent: msg.thinkingContent } : {}),
          });
          if (useAppStore.getState().currentChatId !== targetChatId) return;
          useAppStore.getState().patchMessage(messageId, {
            content: newContent,
            rawContent: newContent,
          });
        }
      } catch (e: unknown) {
        logError("Edit failed", e);
        const { currentChatId: activeChatId, loadChat } = useAppStore.getState();
        if (activeChatId === targetChatId) {
          await loadChat(targetChatId);
          setError(e instanceof Error ? e.message : "Failed to edit message.", "Retry", () => {
            void handleEdit(messageId, newContent).catch(() => {});
          });
        }
        throw e;
      }
    },
    [navigate, queryClient, updateMessageAsync],
  );

  const handleBranch = useCallback(
    async (id: string) => {
      const { currentChatId: targetChatId, setError } = useAppStore.getState();
      if (!targetChatId) {
        setError("No active chat available for branching.");
        return;
      }
      if (!id) {
        setError("Cannot branch from an invalid message.");
        return;
      }
      try {
        const newChat = await branchChatAsync({ id: targetChatId, messageId: id });
        if (!newChat?.id) throw new Error("Branch response missing new chat id.");
        if (useAppStore.getState().currentChatId === targetChatId) {
          navigate({ to: "/chat/$chatId", params: { chatId: newChat.id } });
        }
      } catch (e: unknown) {
        logError("Branch failed", e);
        if (useAppStore.getState().currentChatId === targetChatId) {
          setError(e instanceof Error ? e.message : "Failed to create branch.", "Retry", () => {
            void handleBranch(id).catch(() => {});
          });
        }
      }
    },
    [branchChatAsync, navigate],
  );

  const handleRegenerate = useCallback(
    async (id: string) => {
      const { currentChatId: targetChatId, messages, setError } = useAppStore.getState();
      if (!targetChatId) {
        setError("No active chat available for regeneration.");
        return;
      }
      const msgIndex = messages.findIndex((m) => m.id === id);
      if (msgIndex === -1) {
        setError("Message not found for regeneration.");
        return;
      }

      try {
        if (regenerationRequiresBranch(messages, id)) {
          const res = await request(`/api/chats/${targetChatId}/branch-and-regenerate`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ messageId: id }),
          });
          if (!res.ok) {
            throw new Error(await responseErrorMessage(res, "Branch and Regenerate failed"));
          }
          const data = await res.json();
          const newChatId = data?.id;
          if (!newChatId) throw new Error("Response missing chat id.");

          void queryClient.invalidateQueries({ queryKey: ["chats"] });
          if (useAppStore.getState().currentChatId === targetChatId) {
            navigate({ to: "/chat/$chatId", params: { chatId: newChatId } });
          }
        } else {
          const kept = messagesKeptForInPlaceRegenerate(messages, id);
          const trailingMessages = messages.slice(kept.length);
          const canSwipeInPlace =
            trailingMessages.length === 1 &&
            trailingMessages[0]?.role === "assistant" &&
            !trailingMessages[0].toolCallsJson;
          acceptInboundGeneration();
          if (canSwipeInPlace) {
            useAppStore.setState({
              isGenerating: true,
              generationStats: null,
            });
          } else {
            useAppStore.setState({
              messages: kept,
              totalMessages: totalMessagesAfterDrop(
                useAppStore.getState().totalMessages,
                messages.length,
                kept.length,
              ),
              isGenerating: true,
              generationStats: null,
            });
          }
          await regenerateChatAsync(targetChatId);
        }
      } catch (e: unknown) {
        logError("Regeneration failed", e);
        const { currentChatId: activeChatId, loadChat } = useAppStore.getState();
        if (activeChatId === targetChatId) {
          await loadChat(targetChatId);
          setError(e instanceof Error ? e.message : "Failed to regenerate chat.", "Retry", () => {
            void handleRegenerate(id).catch(() => {});
          });
        }
      }
    },
    [navigate, queryClient, regenerateChatAsync],
  );

  const handleContinue = useCallback(
    async (id: string) => {
      const { currentChatId: targetChatId, messages, setError } = useAppStore.getState();
      if (!targetChatId) {
        setError("No active chat available for continuation.");
        return;
      }
      const msgIndex = messages.findIndex((m) => m.id === id);
      if (msgIndex === -1) {
        setError("Message not found for continuation.");
        return;
      }

      try {
        if (msgIndex < messages.length - 1) {
          const res = await request(`/api/chats/${targetChatId}/branch-and-continue`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ messageId: id }),
          });
          if (!res.ok) {
            throw new Error(await responseErrorMessage(res, "Branch and Continue failed"));
          }
          const data = await res.json();
          const newChatId = data?.id;
          if (!newChatId) throw new Error("Response missing chat id.");

          void queryClient.invalidateQueries({ queryKey: ["chats"] });
          if (useAppStore.getState().currentChatId === targetChatId) {
            navigate({ to: "/chat/$chatId", params: { chatId: newChatId } });
          }
        } else {
          acceptInboundGeneration();
          useAppStore.setState({ isGenerating: true, generationStats: null });
          await continueChatAsync(targetChatId);
        }
      } catch (e: unknown) {
        logError("Continue failed", e);
        const { currentChatId: activeChatId, loadChat } = useAppStore.getState();
        if (activeChatId === targetChatId) {
          await loadChat(targetChatId);
          setError(e instanceof Error ? e.message : "Failed to continue chat.", "Retry", () => {
            void handleContinue(id).catch(() => {});
          });
        }
      }
    },
    [continueChatAsync, navigate, queryClient],
  );

  const handleDeleteSingle = useCallback(async (id: string) => {
    const {
      currentChatId: targetChatId,
      messages,
      setError,
      loadChat,
      stopGeneration,
      discardPendingChatFrames,
    } = useAppStore.getState();
    if (!targetChatId) {
      setError("No active chat available for deletion.");
      return;
    }
    if (!id) {
      setError("Cannot delete an invalid message.");
      return;
    }
    if (!confirm("Delete only this message? Subsequent messages will remain.")) return;

    stopGeneration();
    discardPendingChatFrames(targetChatId);
    useAppStore.setState({ isSyncingHistory: true });

    try {
      const res = await request(`/api/chats/${targetChatId}/messages/${id}?mode=single`, {
        method: "DELETE",
      });
      if (useAppStore.getState().currentChatId !== targetChatId) return;
      if (res.status === 404) {
        await loadChat(targetChatId);
        return;
      }
      if (!res.ok) {
        const errorBody = await res.text().catch(() => "");
        throw new Error(`Delete failed: ${res.status}${errorBody ? `: ${errorBody}` : ""}`);
      }
      const remaining = messages.filter((message) => message.id !== id);
      useAppStore.setState({
        messages: remaining,
        totalMessages: Math.max(remaining.length, useAppStore.getState().totalMessages - 1),
      });
      await loadChat(targetChatId);
    } catch (e: unknown) {
      if (useAppStore.getState().currentChatId === targetChatId) {
        await loadChat(targetChatId);
        setError(e instanceof Error ? e.message : "Failed to delete message.");
      }
    } finally {
      if (useAppStore.getState().currentChatId === targetChatId) {
        useAppStore.setState({ isSyncingHistory: false });
      }
    }
  }, []);

  const handleSwitchSwipe = useCallback(async (messageId: string, delta: -1 | 1) => {
    const { currentChatId: targetChatId, setError, refreshContextUsage } = useAppStore.getState();
    if (!targetChatId) return;
    setSwitchingSwipeMessageId(messageId);
    try {
      const updated = await switchMessageSwipe(targetChatId, messageId, { delta });
      if (useAppStore.getState().currentChatId !== targetChatId) return;
      useAppStore.setState((state) => ({
        messages: state.messages.map((msg) => (msg.id === messageId ? updated : msg)),
      }));
      void refreshContextUsage(targetChatId);
    } catch (e: unknown) {
      logError("Swipe switch failed", e);
      if (useAppStore.getState().currentChatId === targetChatId) {
        setError(e instanceof Error ? e.message : "Failed to switch response swipe.");
      }
    } finally {
      setSwitchingSwipeMessageId((current) => (current === messageId ? null : current));
    }
  }, []);

  const handlePrefill = useCallback(
    async (content: string, generate: boolean) => {
      const { currentChatId: targetChatId, setError, loadChat } = useAppStore.getState();
      if (!targetChatId) {
        const error = new Error("No active chat available for assistant prefill.");
        setError(error.message);
        throw error;
      }
      try {
        if (generate) {
          acceptInboundGeneration();
          useAppStore.setState({ isGenerating: true, generationStats: null });
        }
        await prefillAssistantMessage(targetChatId, content, {
          generate,
          inferencePresetId: activeInfPresetId,
        });
      } catch (e: unknown) {
        logError("Assistant prefill failed", e);
        if (useAppStore.getState().currentChatId === targetChatId) {
          useAppStore.setState({ isGenerating: false });
          await loadChat(targetChatId);
          setError(e instanceof Error ? e.message : "Failed to prefill assistant reply.");
        }
        throw e;
      }
    },
    [activeInfPresetId],
  );

  const handleDelete = useCallback(async (id: string) => {
    const {
      currentChatId: targetChatId,
      messages,
      setError,
      loadChat,
      stopGeneration,
      discardPendingChatFrames,
    } = useAppStore.getState();
    if (!targetChatId) {
      setError("No active chat available for deletion.");
      return;
    }
    if (!id) {
      setError("Cannot delete an invalid message.");
      return;
    }
    if (!confirm("Delete this and all subsequent messages?")) return;

    stopGeneration();
    discardPendingChatFrames(targetChatId);
    useAppStore.setState({ isSyncingHistory: true });

    try {
      const res = await request(`/api/chats/${targetChatId}/messages/${id}`, {
        method: "DELETE",
      });
      if (useAppStore.getState().currentChatId !== targetChatId) return;
      if (res.status === 404) {
        await loadChat(targetChatId);
        return;
      }
      if (!res.ok) {
        const errorBody = await res.text().catch(() => "");
        throw new Error(`Delete failed: ${res.status}${errorBody ? `: ${errorBody}` : ""}`);
      }
      const remaining = messagesRemainingAfterDelete(messages, id);
      useAppStore.setState({
        messages: remaining,
        totalMessages: totalMessagesAfterDrop(
          useAppStore.getState().totalMessages,
          messages.length,
          remaining.length,
        ),
      });
      await loadChat(targetChatId);
    } catch (e: unknown) {
      if (useAppStore.getState().currentChatId === targetChatId) {
        await loadChat(targetChatId);
        setError(e instanceof Error ? e.message : "Failed to delete message.");
      }
    } finally {
      if (useAppStore.getState().currentChatId === targetChatId) {
        useAppStore.setState({ isSyncingHistory: false });
      }
    }
  }, []);

  const transcriptHandlers = useMemo<TranscriptBubbleHandlers>(
    () => ({
      bubbleStyle,
      switchingSwipeMessageId,
      onEdit: handleEdit,
      onBranch: handleBranch,
      onRegenerate: handleRegenerate,
      onContinue: handleContinue,
      onDeleteSingle: handleDeleteSingle,
      onDelete: handleDelete,
      onSwitchSwipe: handleSwitchSwipe,
    }),
    [
      bubbleStyle,
      handleBranch,
      handleContinue,
      handleDelete,
      handleDeleteSingle,
      handleEdit,
      handleRegenerate,
      handleSwitchSwipe,
      switchingSwipeMessageId,
    ],
  );

  const handleOpenQuickTuneFullEditor = useCallback(
    (presetId: string) => {
      setRightPanelView("inferencePreset", presetId);
      setShowQuickTune(false);
    },
    [setRightPanelView],
  );

  /**
   * Applies a new inference or system preset to the current chat.
   *
   * @param type - Preset category to update.
   * @param presetId - Identifier of the selected preset.
   * @returns No return value.
   */
  const updatePreset = (type: "inference" | "system", presetId: string) => {
    const targetChatId = currentChatId;
    if (!targetChatId) {
      setError("No active chat available for preset update.");
      return;
    }

    if (type === "inference" && loadedModel) {
      setSelectedInfPresets((prev) => ({ ...prev, [loadedModel.primaryPath]: presetId }));
    }

    const updates =
      type === "inference" ? { inferencePresetId: presetId } : { systemPresetId: presetId };
    persistChatUpdates(
      { id: targetChatId, updates },
      {
        onSuccess: () => {
          if (useAppStore.getState().currentChatId === targetChatId) {
            useAppStore.getState().patchCurrentChatMetadata(updates);
          }
        },
      },
    );
    setShowInfSwitch(false);
    setShowSysSwitch(false);
  };

  if ((!currentChatId || !currentChatMetadata) && errorMessage) {
    const isNotFound =
      errorMessage.toLowerCase().includes("not found") || errorMessage.includes("404");
    return (
      <div className="flex-1 flex flex-col items-center justify-center text-[var(--color-text-muted)] gap-6 p-8 animate-in fade-in duration-500">
        <div className="w-16 h-16 rounded-full bg-[var(--color-surface-elevated)] flex items-center justify-center mb-2">
          <MessageSquare size={32} className="text-[var(--color-accent)] opacity-50" />
        </div>
        <div className="text-xl font-bold text-[var(--color-text-primary)]">
          {isNotFound ? "Transmission Lost" : "Workspace Error"}
        </div>
        <div className="max-w-md text-center text-sm leading-relaxed opacity-80">
          {isNotFound
            ? "The chat session you're looking for either never existed or was purged from the archive."
            : errorMessage}
        </div>
        <div className="flex gap-3">
          <button
            type="button"
            onClick={() => {
              setError(null);
              loadChat("default-chat");
            }}
            className="px-6 py-2.5 rounded-xl bg-[var(--color-accent)] text-white text-sm font-semibold hover:opacity-90 transition-all active:scale-95 shadow-lg shadow-[var(--color-accent)]/20">
            Initialize New Chat
          </button>
          <button
            type="button"
            onClick={() => {
              setError(null);
              navigate({ to: "/" });
            }}
            className="px-6 py-2.5 rounded-xl border border-[var(--color-border)] text-[var(--color-text-primary)] text-sm font-semibold hover:bg-[var(--color-surface-elevated)] transition-all">
            Return to Registry
          </button>
        </div>
      </div>
    );
  }

  if (!currentChatId && chatId !== "default" && chatId !== "default-chat") {
    return (
      <div className="flex-1 flex flex-col items-center justify-center text-[var(--color-text-muted)] gap-4">
        <div className="w-8 h-8 border-4 border-[var(--color-accent)] border-t-transparent rounded-full animate-spin" />
        <p className="text-xs uppercase tracking-widest font-mono">Synchronizing Workspace...</p>
      </div>
    );
  }

  const active = serverStatus === "running" && isConnected;

  return (
    <div className="flex-1 min-h-0 flex flex-col bg-[var(--color-bg)] overflow-hidden">
      {/* Header Chips */}
      <div
        ref={headerMenuRef}
        className="relative z-30 flex min-h-12 shrink-0 items-stretch gap-2 border-b border-[var(--color-border)] bg-[var(--color-surface)] px-4 py-1.5 shadow-sm">
        <button
          type="button"
          className="flex min-w-0 flex-[1.4] items-center gap-1.5 rounded-full border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-1 text-left text-xs font-semibold transition-colors hover:bg-[var(--color-surface-elevated)] data-[active=true]:border-[var(--color-accent)] data-[active=true]:text-[var(--color-accent)]"
          data-active={active}
          title={modelLabel}
          onClick={() => setRightPanelView("modelLibrary")}>
          <Cpu size={14} className="shrink-0" />
          <span className="min-w-0 flex-1 whitespace-normal break-words leading-snug">
            {modelLabel}
          </span>
          {loadedModel && (
            <div className="flex shrink-0 gap-1">
              {loadedConfig?.loadMmproj !== false && loadedModel.metadata?.hasVisionEncoder && (
                <div className="w-1.5 h-1.5 rounded-full bg-blue-500" title="Vision Capable" />
              )}
              {loadedConfig?.loadMmproj !== false && loadedModel.metadata?.hasAudioEncoder && (
                <div className="w-1.5 h-1.5 rounded-full bg-purple-500" title="Audio Capable" />
              )}
              {toolsCapable && (
                <div
                  className="w-1.5 h-1.5 rounded-full bg-amber-500"
                  title="Tool Calling Capable"
                />
              )}
            </div>
          )}
          <ChevronDown size={14} className="shrink-0 opacity-50" />
        </button>

        <button
          type="button"
          className="flex min-w-0 flex-1 items-center gap-1.5 rounded-full border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-1 text-left text-xs font-semibold text-[var(--color-text-secondary)] transition-colors hover:bg-[var(--color-surface-elevated)]"
          title={`Inf: ${activeInfLabel}`}
          onClick={() => {
            setShowInfSwitch((open) => !open);
            setShowSysSwitch(false);
            setShowLoraPopover(false);
            setShowQuickTune(false);
          }}>
          <Settings2 size={14} className="shrink-0" />
          <span className="min-w-0 flex-1 whitespace-normal break-words leading-snug">
            Inf: {activeInfLabel}
          </span>
          <ChevronDown size={14} className="shrink-0 opacity-50" />
        </button>

        <button
          type="button"
          className="flex min-w-0 flex-1 items-center gap-1.5 rounded-full border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-1 text-left text-xs font-semibold text-[var(--color-text-secondary)] transition-colors hover:bg-[var(--color-surface-elevated)]"
          title={`Sys: ${activeSysPreset?.name || "None"}`}
          onClick={() => {
            setShowSysSwitch((open) => !open);
            setShowInfSwitch(false);
            setShowLoraPopover(false);
            setShowQuickTune(false);
          }}>
          <FileText size={14} className="shrink-0" />
          <span className="min-w-0 flex-1 whitespace-normal break-words leading-snug">
            Sys: {activeSysPreset?.name || "None"}
          </span>
          <ChevronDown size={14} className="shrink-0 opacity-50" />
        </button>

        {activeInfPreset && (
          <button
            type="button"
            aria-label="Quick tune sampling"
            className="flex shrink-0 items-center gap-1.5 rounded-full border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-1 text-left text-xs font-semibold text-[var(--color-text-secondary)] transition-colors hover:bg-[var(--color-surface-elevated)] data-[active=true]:border-[var(--color-accent)] data-[active=true]:text-[var(--color-accent)]"
            data-active={showQuickTune}
            title="Quick-adjust Temperature, Min-P, Top-N-Sigma, and Thinking on the active preset"
            onClick={() => {
              setShowQuickTune((open) => !open);
              setShowInfSwitch(false);
              setShowSysSwitch(false);
              setShowLoraPopover(false);
            }}>
            <SlidersHorizontal size={13} className="shrink-0" />
            <span className="font-mono">T {(activeInfPreset.temperature ?? 0.8).toFixed(2)}</span>
            <ChevronDown size={14} className="shrink-0 opacity-50" />
          </button>
        )}

        {hasRunningLoras && (
          <button
            type="button"
            aria-label="Live LoRA Scales"
            className="flex shrink-0 items-center gap-1.5 rounded-full border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-1 text-left text-xs font-semibold text-[var(--color-text-secondary)] transition-colors hover:bg-[var(--color-surface-elevated)] data-[active=true]:border-[var(--color-accent)] data-[active=true]:text-[var(--color-accent)]"
            data-active={showLoraPopover}
            title="Adjust loaded LoRA adapter scales live without reloading"
            onClick={() => {
              setShowLoraPopover((open) => !open);
              setShowInfSwitch(false);
              setShowSysSwitch(false);
              setShowQuickTune(false);
            }}>
            <Layers size={14} className="shrink-0" />
            <span>LoRA ({liveLoraAdapters.length})</span>
            <ChevronDown size={14} className="shrink-0 opacity-50" />
          </button>
        )}

        {showInfSwitch && (
          <div
            data-testid="inference-preset-menu"
            className="absolute left-4 right-4 top-full z-50 mt-1 max-h-80 overflow-y-auto rounded-lg border border-[var(--color-border)] bg-[var(--color-surface-elevated)] py-1 shadow-xl">
            <div className="mb-1 border-b border-[var(--color-border)] px-3 py-1 text-[10px] font-bold uppercase tracking-wider text-[var(--color-text-muted)]">
              Pick Inference Preset
            </div>
            {visibleInfPresets.map((p) => (
              <div
                key={p.id}
                className="group flex w-full items-start justify-between gap-2 px-3 py-1.5 text-xs transition-colors hover:bg-[var(--color-accent)] hover:text-white">
                <button
                  type="button"
                  onClick={() => updatePreset("inference", p.id)}
                  className="min-w-0 flex-1 whitespace-normal break-words text-left leading-snug">
                  {infLabels.get(p.id) ?? p.name}
                </button>
                <button
                  type="button"
                  aria-label={`Edit inference preset ${infLabels.get(p.id) ?? p.name}`}
                  onClick={(e) => {
                    e.stopPropagation();
                    setRightPanelView("inferencePreset", p.id);
                    setShowInfSwitch(false);
                  }}
                  className="shrink-0 rounded p-0.5 opacity-0 hover:bg-white/20 group-hover:opacity-100 focus:opacity-100">
                  <Settings2 size={12} />
                </button>
              </div>
            ))}
          </div>
        )}

        {showSysSwitch && (
          <div
            data-testid="system-preset-menu"
            className="absolute left-4 right-4 top-full z-50 mt-1 max-h-80 overflow-y-auto rounded-lg border border-[var(--color-border)] bg-[var(--color-surface-elevated)] py-1 shadow-xl">
            <div className="mb-1 border-b border-[var(--color-border)] px-3 py-1 text-[10px] font-bold uppercase tracking-wider text-[var(--color-text-muted)]">
              Pick System Prompt
            </div>
            <button
              type="button"
              onClick={() => updatePreset("system", "")}
              className="w-full whitespace-normal break-words px-3 py-1.5 text-left text-xs leading-snug transition-colors hover:bg-[var(--color-accent)] hover:text-white">
              None
            </button>
            {sysPresets?.map((p) => (
              <div
                key={p.id}
                className="group flex w-full items-start justify-between gap-2 px-3 py-1.5 text-xs transition-colors hover:bg-[var(--color-accent)] hover:text-white">
                <button
                  type="button"
                  onClick={() => updatePreset("system", p.id)}
                  className="min-w-0 flex-1 whitespace-normal break-words text-left leading-snug">
                  {p.name}
                </button>
                <button
                  type="button"
                  aria-label={`Edit system preset ${p.name}`}
                  onClick={(e) => {
                    e.stopPropagation();
                    setRightPanelView("systemPreset", p.id);
                    setShowSysSwitch(false);
                  }}
                  className="shrink-0 rounded p-0.5 opacity-0 hover:bg-white/20 group-hover:opacity-100 focus:opacity-100">
                  <Settings2 size={12} />
                </button>
              </div>
            ))}
          </div>
        )}

        {showQuickTune && activeInfPreset && (
          <QuickTunePopover
            activeInfPreset={activeInfPreset}
            activeInfLabel={activeInfLabel}
            onOpenFullEditor={handleOpenQuickTuneFullEditor}
          />
        )}

        {showLoraPopover && hasRunningLoras && (
          <LiveLoraPopover liveLoraAdapters={liveLoraAdapters} isGenerating={isGenerating} />
        )}
      </div>

      {/* Messages Area */}
      <div
        ref={scrollContainerRef}
        onScroll={handleScroll}
        className="flex-1 min-h-0 overflow-y-auto p-6">
        {messageCount === 0 ? (
          <div className="h-full flex flex-col items-center justify-center text-[var(--color-text-muted)] space-y-6 animate-in fade-in zoom-in duration-700">
            <div className="text-5xl font-bold tracking-tighter text-[var(--color-text-primary)]">
              LlamaForge
            </div>
            {active ? (
              <div className="flex flex-col items-center gap-4">
                <div className="px-4 py-2 rounded-full bg-[var(--color-success)]/10 text-[var(--color-success)] text-xs font-bold uppercase tracking-widest border border-[var(--color-success)]/20">
                  Core Online
                </div>
                <p className="text-sm opacity-70">Model allocated. Ready for transmission.</p>
                <div className="mt-4 flex flex-col items-center gap-2">
                  <div className="w-px h-12 bg-gradient-to-b from-[var(--color-accent)] to-transparent" />
                  <span className="text-[10px] uppercase tracking-[0.2em] font-bold text-[var(--color-accent)]">
                    Type below to begin
                  </span>
                </div>
              </div>
            ) : (
              <div className="flex flex-col items-center gap-6">
                <div className="px-4 py-2 rounded-full bg-[var(--color-warning)]/10 text-[var(--color-warning)] text-xs font-bold uppercase tracking-widest border border-[var(--color-warning)]/20">
                  System Idle
                </div>
                <p className="text-sm opacity-70 max-w-xs text-center">
                  The interface is currently dormant. Allocate a model from the registry to activate
                  the workspace.
                </p>
                <button
                  type="button"
                  onClick={() => navigate({ to: "/" })}
                  className="px-6 py-2.5 rounded-xl bg-[var(--color-accent)] text-white text-sm font-semibold hover:opacity-90 transition-all active:scale-95 shadow-xl shadow-[var(--color-accent)]/20">
                  Go to Model Registry
                </button>
              </div>
            )}
          </div>
        ) : (
          <div className="max-w-4xl mx-auto flex flex-col justify-end min-h-full">
            {/* M10 fix: show a "Load More" button when there are older messages not yet loaded */}
            {totalMessages > messageCount && (
              <div className="flex justify-center py-4">
                <button
                  type="button"
                  disabled={isLoadingOlder}
                  onClick={() => void handleLoadOlder()}
                  className="px-4 py-2 text-xs font-semibold rounded-xl border border-[var(--color-border)] bg-[var(--color-surface-elevated)] text-[var(--color-text-secondary)] hover:bg-[var(--color-accent)] hover:text-white hover:border-[var(--color-accent)] transition-colors disabled:opacity-50 disabled:cursor-not-allowed">
                  {isLoadingOlder
                    ? "Loading older messages…"
                    : `Load ${Math.min(500, totalMessages - messageCount)} older messages`}
                  <span className="ml-2 text-[var(--color-text-muted)]">
                    ({messageCount} / {totalMessages})
                  </span>
                </button>
              </div>
            )}
            {/* Matched tool results are rendered inside their assistant ToolCard; only orphaned tool rows use ToolResultInline. */}
            <HistoricalTranscriptList
              scrollContainerRef={scrollContainerRef}
              handlers={transcriptHandlers}
            />
            <StreamingTailRow
              bottomRef={bottomRef}
              isAutoScrollRef={isAutoScrollRef}
              handlers={transcriptHandlers}
            />
            {requestInFlight && pendingPromptId && (
              <div className="flex px-5 py-4 animate-pulse">
                <div className="flex gap-1 text-[var(--color-accent)] opacity-70">
                  <span
                    className="w-2 h-2 bg-current rounded-full animate-bounce"
                    style={{ animationDelay: "0ms" }}></span>
                  <span
                    className="w-2 h-2 bg-current rounded-full animate-bounce"
                    style={{ animationDelay: "150ms" }}></span>
                  <span
                    className="w-2 h-2 bg-current rounded-full animate-bounce"
                    style={{ animationDelay: "300ms" }}></span>
                </div>
              </div>
            )}
            {!requestInFlight && pendingPromptId && (
              <div className="flex justify-start px-1 py-2">
                <button
                  type="button"
                  data-testid="generate-response"
                  disabled={!active}
                  onClick={() => handleRegenerate(pendingPromptId)}
                  title="Generate a model response to this message"
                  className="flex items-center gap-2 px-3 py-1.5 text-xs font-semibold rounded-xl border border-[var(--color-border)] bg-[var(--color-surface-elevated)] text-[var(--color-text-secondary)] hover:bg-[var(--color-accent)] hover:text-white hover:border-[var(--color-accent)] transition-colors disabled:opacity-50 disabled:pointer-events-none">
                  <RefreshCw size={14} />
                  Generate response
                </button>
              </div>
            )}
            <div ref={bottomRef} className="h-4" />
          </div>
        )}
      </div>

      {/* Input Area */}
      <div className="shrink-0 p-4 bg-[var(--color-surface)] border-t border-[var(--color-border)] flex flex-col items-center relative z-20">
        <GenerationStatsBar />
        <div className="w-full max-w-4xl relative">
          <InputBar
            key={chatId}
            conversationId={chatId}
            onSend={handleSendMessage}
            onPrefill={handlePrefill}
            isGenerating={isGenerating || isWaitingForToolApproval}
            isSending={isSending}
            isActive={active}
            historyLocked={isSyncingHistory}
            onStop={stopGeneration}
          />
        </div>
        <div className="text-center mt-2 text-[10px] uppercase tracking-widest text-[var(--color-text-muted)] font-mono">
          LlamaForge Context Interface
        </div>
      </div>
    </div>
  );
}
