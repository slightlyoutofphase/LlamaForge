/**
 * @packageDocumentation
 * Shared hook for guarded model loading when the active chat contains incompatible multimodal attachments.
 */

import { useNavigate } from "@tanstack/react-router";
import { useCallback, useRef, useState } from "react";
import type { ChatMessage, LoadModelRequest, LoadPreset, ModelEntry } from "../shared/types";
import { planModelLoad } from "./loadRequest";
import { logError } from "./logger";
import { useCreateChat } from "./queries";
import { useAppStore } from "./store";

/**
 * State required to render {@link import("./components/sidebar/MultimodalGuardModal").MultimodalGuardModal}.
 */
export interface GuardModalState {
  /** Which modality is unsupported by the target model. */
  reason: "vision" | "audio" | "both";
  /** Messages in the active chat that contain incompatible media. */
  messages: ChatMessage[];
  /** Load request to execute once a compatible new chat is created. */
  configToLoad: LoadModelRequest;
}

/**
 * Options for {@link useGuardedModelLoad}.
 */
interface UseGuardedModelLoadOptions {
  /** Optional callback invoked only after a replacement chat is created and model load starts. */
  onAfterNewChatSwitch?: () => void;
}

/**
 * Coordinates multimodal compatibility checks, modal state, and safe replacement-chat creation
 * before loading a model.
 *
 * @param options - Optional post-switch hook.
 * @returns Guard modal state and handlers for requesting a load or starting a replacement chat.
 */
export function useGuardedModelLoad(options: UseGuardedModelLoadOptions = {}) {
  const loadModel = useAppStore((state) => state.loadModel);
  const addNotification = useAppStore((state) => state.addNotification);
  const createChatMut = useCreateChat();
  const navigate = useNavigate();

  const [guardModal, setGuardModal] = useState<GuardModalState | null>(null);
  const [isCreatingChat, setIsCreatingChat] = useState(false);
  const createChatLockRef = useRef(false);
  const isCreatingChatRef = useRef(false);
  isCreatingChatRef.current = isCreatingChat;

  /**
   * Evaluates multimodal compatibility for a model/preset pair and either opens the guard modal
   * or initiates model loading immediately.
   *
   * @param model - Candidate model entry to load.
   * @param preset - Load preset to apply.
   * @returns `true` if loading started and succeeded, `false` if blocked by guard or load failed.
   */
  const requestModelLoad = async (model: ModelEntry, preset: LoadPreset): Promise<boolean> => {
    const { messages, currentChatMediaSummary } = useAppStore.getState();
    const plan = planModelLoad(model, preset, messages, currentChatMediaSummary);
    if (plan.kind === "guard") {
      setGuardModal({
        reason: plan.reason,
        messages: plan.messages,
        configToLoad: plan.request,
      });
      return false;
    }

    return loadModel(plan.request);
  };

  /**
   * Creates a replacement chat before switching to a model that cannot handle current attachments.
   * Surfaces errors via toast notification and keeps the modal open when chat creation fails.
   *
   * @returns A promise that resolves once the replacement chat and model-load trigger complete.
   */
  const handleStartNewChat = async (): Promise<void> => {
    if (!guardModal || isCreatingChat || createChatLockRef.current) return;
    const pendingConfig = guardModal.configToLoad;
    createChatLockRef.current = true;
    setIsCreatingChat(true);
    try {
      const chat = await createChatMut.mutateAsync({ name: "New Chat (Model Switch)" });
      if (!chat?.id) {
        throw new Error("Failed to create a new chat.");
      }
      navigate({ to: "/chat/$chatId", params: { chatId: chat.id } });
      setGuardModal(null);
      options.onAfterNewChatSwitch?.();
      void loadModel(pendingConfig);
    } catch (error: unknown) {
      logError("New chat creation failed:", error);
      addNotification(
        error instanceof Error ? error.message : "Failed to create a new chat.",
        "error",
      );
    } finally {
      createChatLockRef.current = false;
      setIsCreatingChat(false);
    }
  };

  /**
   * Dismisses the multimodal compatibility guard modal.
   *
   * @returns No return value.
   */
  const dismissGuardModal = useCallback(() => {
    if (isCreatingChatRef.current || createChatLockRef.current) return;
    setGuardModal(null);
  }, []);

  return {
    guardModal,
    isCreatingChat,
    requestModelLoad,
    handleStartNewChat,
    dismissGuardModal,
  };
}
