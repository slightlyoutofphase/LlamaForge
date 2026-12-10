/**
 * @packageDocumentation
 * Global state management for the LlamaForge client using Zustand.
 * Composes focused slices for WebSocket routing, chat sessions, server lifecycle,
 * and notifications/logs around an isolated per-store runtime.
 */

import { create } from "zustand";
import { createChatSessionSlice } from "./store/chatSessionSlice";
import { createNotificationsSlice } from "./store/notificationsSlice";
import {
  createStoreRuntime,
  persistedTranscriptHeadId,
  selectHistoricalMessages,
  selectStreamingTailMessage,
} from "./store/runtime";
import { createServerLifecycleSlice } from "./store/serverLifecycleSlice";
import type { AppState, GenerationStats, Notification } from "./store/types";
import { createWsSlice } from "./store/wsSlice";

export { persistedTranscriptHeadId, selectHistoricalMessages, selectStreamingTailMessage };
export type { AppState, GenerationStats, Notification };

const runtime = createStoreRuntime();

/**
 * Lets token frames through again because the user started another generation.
 *
 * Regenerate and continue update the store directly, so they call this before
 * flipping `isGenerating` or a disconnect fence would swallow the new stream.
 *
 * @returns No return value.
 */
export function acceptInboundGeneration(): void {
  runtime.releaseInboundGeneration();
}

/**
 * Main application hook for accessing the global Zustand store.
 * Manages server connectivity, model lifecycle, chat history, and UI state.
 */
export const useAppStore = create<AppState>((set, get, api) => {
  runtime.setState = set;
  runtime.getState = get;
  return {
    ...createNotificationsSlice(runtime)(set, get, api),
    ...createWsSlice(runtime)(set, get, api),
    ...createChatSessionSlice(runtime)(set, get, api),
    ...createServerLifecycleSlice(runtime)(set, get, api),
  };
});
