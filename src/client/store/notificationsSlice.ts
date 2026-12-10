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
  const notificationTimers = new Map<string, ReturnType<typeof setTimeout>>();

  return (set, get) => ({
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
        if (next.length > 4) {
          for (let i = 0; i < next.length - 4; i++) {
            const evicted = next[i];
            if (!evicted) continue;
            const evictedTimer = notificationTimers.get(evicted.id);
            if (evictedTimer !== undefined) {
              clearTimeout(evictedTimer);
              notificationTimers.delete(evicted.id);
            }
          }
          return { notifications: next.slice(-4) };
        }
        return { notifications: next };
      });
      const timer = setTimeout(() => {
        notificationTimers.delete(id);
        get().removeNotification(id);
      }, 4500);
      notificationTimers.set(id, timer);
    },

    removeNotification: (id) => {
      const timer = notificationTimers.get(id);
      if (timer !== undefined) {
        clearTimeout(timer);
        notificationTimers.delete(id);
      }
      set((state) => {
        if (!state.notifications.some((note) => note.id === id)) {
          return state;
        }
        return { notifications: state.notifications.filter((note) => note.id !== id) };
      });
    },

    addLog: (level, body) => {
      runtime.enqueueLogLine(`[${level}] ${body}`);
    },
  });
}
