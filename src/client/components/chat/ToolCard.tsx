/**
 * @packageDocumentation
 * Provides the component to render tool call requests from the assistant and capture user approval.
 */

import { Check, ChevronDown, ChevronUp, Edit, Play, Terminal, X } from "lucide-react";
import { memo, useEffect, useState } from "react";
import type { ChatMessage } from "../../../shared/types";
import { useAppStore } from "../../store";
import { parseToolArguments } from "../DraftInputs";

/**
 * Properties for the ToolCard component.
 */
interface ToolCardProps {
  /** Identifier of the assistant message that owns this tool call. */
  messageId: string;
  /** The tool call object received from the model. */
  toolCall: {
    id: string;
    type: "function";
    function: { name: string; arguments: string };
  };
  /** Precomputed tool result message from the parent view (`null` when none exists yet). */
  resultMsg?: ChatMessage | null | undefined;
  /** Precomputed flag indicating whether `messageId` is the latest assistant message. */
  isLatestAssistant?: boolean | undefined;
  /** Precomputed flag indicating whether this specific tool call is currently awaiting approval. */
  isPendingApproval?: boolean | undefined;
  /** Callback to approve the execution of the tool call. Returns `false` or rejects on failure. */
  onApprove: (
    id: string,
    args?: string,
  ) => boolean | void | Promise<boolean | undefined> | Promise<void>;
  /** Callback to reject the execution of the tool call. */
  onReject: (id: string) => boolean | void | Promise<boolean | undefined> | Promise<void>;
}

/**
 * Fully resolved props passed to {@link ToolCardBody} with zero Zustand subscriptions.
 */
interface ResolvedToolCardProps {
  /** The tool call object received from the model. */
  toolCall: ToolCardProps["toolCall"];
  /** Resolved tool result message, or `null` / `undefined` when not yet executed. */
  resultMsg: ChatMessage | null | undefined;
  /** Whether the owning assistant message is the latest assistant turn. */
  isLatestAssistant: boolean;
  /** Whether this specific tool call is currently awaiting approval. */
  isPendingApproval: boolean;
  /** Callback to approve the execution of the tool call. */
  onApprove: ToolCardProps["onApprove"];
  /** Callback to reject the execution of the tool call. */
  onReject: ToolCardProps["onReject"];
}

/**
 * Store-subscribed fallback wrapper used only when a standalone caller omits one
 * or more of the precomputed props (`resultMsg`, `isLatestAssistant`, `isPendingApproval`).
 *
 * @param props - Tool card props with at least one omitted precomputed field.
 * @returns The rendered tool card body bound to store selectors.
 */
function StoreBackedToolCard({
  messageId,
  toolCall,
  resultMsg: resultMsgProp,
  isLatestAssistant: isLatestAssistantProp,
  isPendingApproval: isPendingApprovalProp,
  onApprove,
  onReject,
}: ToolCardProps) {
  const hasResultProp = resultMsgProp !== undefined;
  const hasLatestProp = isLatestAssistantProp !== undefined;
  const hasPendingProp = isPendingApprovalProp !== undefined;

  const storeResultMsg = useAppStore((state) =>
    hasResultProp
      ? undefined
      : state.messages.find((m) => m.role === "tool" && m.toolCallId === toolCall.id),
  );
  const storeIsPendingApproval = useAppStore((state) => {
    if (hasPendingProp) return false;
    if (!state.isWaitingForToolApproval) return false;
    return state.pendingToolCallId === null || state.pendingToolCallId === toolCall.id;
  });
  const storeIsLatestAssistant = useAppStore((state) => {
    if (hasLatestProp) return false;
    for (let i = state.messages.length - 1; i >= 0; i--) {
      const candidate = state.messages[i];
      if (candidate?.role === "assistant") {
        return candidate.id === messageId;
      }
    }
    return false;
  });

  return (
    <ToolCardBody
      toolCall={toolCall}
      resultMsg={hasResultProp ? resultMsgProp : storeResultMsg}
      isLatestAssistant={hasLatestProp ? isLatestAssistantProp : storeIsLatestAssistant}
      isPendingApproval={hasPendingProp ? isPendingApprovalProp : storeIsPendingApproval}
      onApprove={onApprove}
      onReject={onReject}
    />
  );
}

/**
 * Pure presentation and local argument-editing body for {@link ToolCard}.
 *
 * Keeps zero Zustand store subscriptions so historical tool cards never wake up
 * on streamed token frames.
 *
 * @param props - Pre-resolved tool call state and approval callbacks.
 * @returns The rendered React element.
 */
const ToolCardBody = memo(function ToolCardBody({
  toolCall,
  resultMsg,
  isLatestAssistant,
  isPendingApproval,
  onApprove,
  onReject,
}: ResolvedToolCardProps) {
  const isExecuted = !!resultMsg;
  const canAct = !isExecuted && isPendingApproval && isLatestAssistant;
  const toolResult = resultMsg?.content;

  const [isEditing, setIsEditing] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [showResult, setShowResult] = useState(false);
  const [args, setArgs] = useState(toolCall.function.arguments);
  const [argsError, setArgsError] = useState<string | null>(null);
  const sourceArgs = toolCall.function.arguments;

  useEffect(() => {
    if (!isEditing) {
      setArgs(sourceArgs);
    }
  }, [sourceArgs, isEditing]);

  /**
   * Enters argument-edit mode, seeding the textarea from the latest tool-call payload.
   *
   * @returns No return value.
   */
  const beginEditing = () => {
    setArgs(sourceArgs);
    setIsEditing(true);
  };

  /**
   * Leaves argument-edit mode and restores the last server-provided arguments.
   *
   * @returns No return value.
   */
  const cancelEditing = () => {
    setArgs(sourceArgs);
    setArgsError(null);
    setIsEditing(false);
  };

  return (
    <div className="mt-4 border border-[var(--color-border)] rounded-2xl bg-[var(--color-surface-elevated)] overflow-hidden shadow-sm animate-in zoom-in-95 duration-200">
      <div className="flex items-center justify-between px-4 py-3 bg-[var(--color-bg)] border-b border-[var(--color-border)]">
        <div className="flex items-center gap-2">
          <div className="p-1.5 bg-[var(--color-accent)]/10 text-[var(--color-accent)] rounded-lg">
            <Terminal size={14} />
          </div>
          <span className="text-sm font-bold font-mono">{toolCall.function.name}()</span>
        </div>
        {canAct && (
          <div className="flex items-center gap-2">
            <span className="text-[10px] font-bold text-yellow-500 uppercase tracking-widest bg-yellow-500/10 px-2 py-0.5 rounded-full border border-yellow-500/20">
              Awaiting Action
            </span>
          </div>
        )}
        {!isExecuted && !canAct && (
          <div className="flex items-center gap-2">
            <span className="text-[10px] font-bold text-[var(--color-text-muted)] uppercase tracking-widest bg-[var(--color-bg)] px-2 py-0.5 rounded-full border border-[var(--color-border)]">
              Incomplete
            </span>
          </div>
        )}
      </div>

      <div className="p-4 space-y-4">
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <h4 className="text-[10px] font-bold text-[var(--color-text-muted)] uppercase tracking-widest">
              Parameters (JSON)
            </h4>
            {!isExecuted && !isEditing && canAct && (
              <button
                type="button"
                onClick={beginEditing}
                className="text-[10px] text-[var(--color-accent)] hover:underline flex items-center gap-1">
                <Edit size={10} /> EDIT
              </button>
            )}
          </div>

          {isEditing ? (
            <textarea
              data-testid="tool-args-editor"
              aria-label="Edit tool arguments"
              value={args}
              onChange={(e) => {
                setArgs(e.target.value);
                setArgsError(null);
              }}
              className="w-full bg-[var(--color-bg)] border border-[var(--color-accent)] rounded-xl p-3 font-mono text-xs min-h-[100px] outline-none shadow-inner"
            />
          ) : (
            <pre
              data-testid="tool-args-preview"
              className="bg-[var(--color-bg)] p-3 rounded-xl font-mono text-xs overflow-x-auto border border-[var(--color-border)] text-[var(--color-text-secondary)]">
              {sourceArgs}
            </pre>
          )}
        </div>

        {canAct && (
          <>
            {argsError ? (
              <p className="text-xs text-[var(--color-error)]" role="alert">
                {argsError}
              </p>
            ) : null}
            <div className="flex gap-2">
              {isEditing ? (
                <button
                  type="button"
                  disabled={isSubmitting}
                  onClick={cancelEditing}
                  className="flex-1 py-2 text-xs font-bold border border-[var(--color-border)] rounded-xl hover:bg-[var(--color-bg)] transition-colors disabled:opacity-50">
                  Cancel Edit
                </button>
              ) : (
                <button
                  type="button"
                  disabled={isSubmitting}
                  onClick={() => {
                    if (isSubmitting) return;
                    setIsSubmitting(true);
                    void Promise.resolve(onReject(toolCall.id))
                      .catch(() => {})
                      .finally(() => {
                        setIsSubmitting(false);
                      });
                  }}
                  className="flex-1 py-2 text-xs font-bold border border-red-500/30 text-red-500 rounded-xl hover:bg-red-500/5 transition-colors flex items-center justify-center gap-2 disabled:opacity-50">
                  <X size={14} /> REJECT
                </button>
              )}

              <button
                type="button"
                disabled={isSubmitting}
                onClick={() => {
                  if (isSubmitting) return;
                  const editedOverride = isEditing ? args : undefined;
                  if (isEditing) {
                    const parsed = parseToolArguments(args);
                    if (!parsed.ok) {
                      setArgsError(parsed.message);
                      return;
                    }
                  }
                  setArgsError(null);
                  setIsSubmitting(true);
                  void Promise.resolve(onApprove(toolCall.id, editedOverride))
                    .then((outcome) => {
                      if (outcome !== false) {
                        setIsEditing(false);
                      }
                    })
                    .catch(() => {
                      // Stay in edit mode so the user's edited JSON arguments are preserved.
                    })
                    .finally(() => {
                      setIsSubmitting(false);
                    });
                }}
                className="flex-1 py-2 bg-[var(--color-accent)] text-white rounded-xl shadow-lg shadow-[var(--color-accent)]/20 hover:shadow-[var(--color-accent)]/30 transition-all font-bold text-xs flex items-center justify-center gap-2 disabled:opacity-50">
                <Play size={14} /> {isEditing ? "SAVE & EXECUTE" : "APPROVE"}
              </button>
            </div>
          </>
        )}

        {isExecuted && (
          <div className="flex flex-col gap-2">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-xs text-[var(--color-success)] font-medium">
                <Check size={14} /> Execution authorized
              </div>
              {toolResult && (
                <button
                  type="button"
                  onClick={() => setShowResult(!showResult)}
                  className="text-[10px] uppercase font-bold tracking-widest text-[var(--color-text-muted)] hover:text-[var(--color-text-primary)] flex items-center gap-1 transition-colors">
                  {showResult ? (
                    <>
                      <ChevronUp size={12} /> Hide Result
                    </>
                  ) : (
                    <>
                      <ChevronDown size={12} /> View Result
                    </>
                  )}
                </button>
              )}
            </div>
            {showResult && toolResult && (
              <div className="mt-2 text-xs font-mono bg-black/20 p-3 rounded-xl border border-[var(--color-border)] max-h-64 overflow-y-auto w-full break-all whitespace-pre-wrap text-[var(--color-text-secondary)]">
                {toolResult}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
});

/**
 * Renders a tool call card, allowing users to modify parameters and approve or cancel execution.
 *
 * When rendered inside {@link import("./ChatView").ChatView}, `resultMsg`, `isLatestAssistant`,
 * and `isPendingApproval` are passed as precomputed props so historical cards mount
 * {@link ToolCardBody} directly with zero Zustand store subscriptions.
 *
 * @param props - The component properties: {@link ToolCardProps}.
 * @returns The rendered React element.
 */
export const ToolCard = memo(function ToolCard(props: ToolCardProps) {
  if (
    props.resultMsg !== undefined &&
    props.isLatestAssistant !== undefined &&
    props.isPendingApproval !== undefined
  ) {
    return (
      <ToolCardBody
        toolCall={props.toolCall}
        resultMsg={props.resultMsg}
        isLatestAssistant={props.isLatestAssistant}
        isPendingApproval={props.isPendingApproval}
        onApprove={props.onApprove}
        onReject={props.onReject}
      />
    );
  }
  return <StoreBackedToolCard {...props} />;
});
