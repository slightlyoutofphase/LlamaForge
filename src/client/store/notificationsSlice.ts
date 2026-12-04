/**
 * @packageDocumentation
 * Store slice for global errors, toast notifications, and UI console log buffering.
 */

import type { StoreRuntime } from "./runtime";
import type { AppSliceCreator, Notification, NotificationsSlice } from "./types";

/**
 * Creates the notifications, error banner, and log buffer slice.
 *
 * @param runtime - Per-store runtime handles for log batching.
 * @returns Zustand slice creator for {@link NotificationsSlice}.
 */
export function createNotificationsSlice(
  runtime: StoreRuntime,
): AppSliceCreator<NotificationsSlice> {
  return (set, get) => ({
    logs: [],
    logStartSeq: 0,
    errorMessage: null,
    errorActionLabel: null,
    errorAction: null,
    notifications: [],

    setError: (
      message: string | null,
      actionLabel: string | null = null,
      action: (() => void) | null = null,
    ) => set({ errorMessage: message, errorActionLabel: actionLabel, errorAction: action }),

    clearError: () => set({ errorMessage: null, errorActionLabel: null, errorAction: null }),

    addNotification: (message, type = "error", actionLabel, action) => {
      const id = crypto.randomUUID();
      set((state) => {
        const next: Notification[] = [
          ...state.notifications,
          { id, message, type, actionLabel, action },
        ];
        return { notifications: next.slice(-4) };
      });
      setTimeout(() => get().removeNotification(id), 4500);
    },

    removeNotification: (id) =>
      set((state) => ({ notifications: state.notifications.filter((note) => note.id !== id) })),

    addLog: (level, body) => {
      runtime.enqueueLogLine(`[${level}] ${body}`);
    },
  });
}
