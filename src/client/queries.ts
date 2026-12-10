/**
 * @packageDocumentation
 * TanStack Query hooks for asynchronous state management and backend API interaction.
 */

import {
  keepPreviousData,
  useInfiniteQuery,
  useMutation,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";
import type { AppSettings } from "../shared/types";
import * as api from "./api";
import { clearComposerDraft } from "./components/chat/InputBar";
import { queryKeys } from "./queryKeys";
import { useAppStore } from "./store";

export { queryKeys };

// --- Chats ---

/**
 * Custom React Query hook to perform infinite querying of chats with support for a search string.
 *
 * @param q - Search query string to filter chats by name.
 * @returns The React Query infinite query result.
 */
export function useInfiniteChats(q?: string) {
  const query = q?.trim() ? q : undefined;
  return useInfiniteQuery({
    queryKey: queryKeys.chats(query),
    queryFn: ({ pageParam = 0, signal }) => api.fetchChats(query, 300, pageParam, signal),
    initialPageParam: 0,
    placeholderData: keepPreviousData,
    staleTime: 30000, // 30 seconds of stability
    getNextPageParam: (lastPage, allPages) => {
      if (lastPage.length === 0) return undefined;
      if (lastPage.length < 300) return undefined;
      return allPages.reduce((acc, page) => acc + page.length, 0);
    },
  });
}

/**
 * Hook to create a new chat session.
 *
 * @returns A mutation object for creating a chat.
 */
export function useCreateChat() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.createChat,
    onSuccess: () => qc.invalidateQueries({ queryKey: ["chats"] }),
  });
}

/**
 * Hook to update an existing chat session's metadata.
 *
 * @returns A mutation object for updating a chat.
 */
export function useUpdateChat() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ id, updates }: { id: string; updates: Parameters<typeof api.updateChat>[1] }) =>
      api.updateChat(id, updates),
    onSuccess: (_, { id, updates }) => {
      const store = useAppStore.getState();
      if (store.currentChatId === id) {
        const metaUpdates: Partial<{
          systemPresetId?: string | null;
          inferencePresetId?: string | null;
          name?: string | null;
        }> = {};
        if ("name" in updates) metaUpdates.name = updates.name ?? null;
        if ("systemPresetId" in updates)
          metaUpdates.systemPresetId = updates.systemPresetId ?? null;
        if ("inferencePresetId" in updates) {
          metaUpdates.inferencePresetId = updates.inferencePresetId ?? null;
        }
        if (Object.keys(metaUpdates).length > 0) {
          store.patchCurrentChatMetadata(metaUpdates);
        }
      }
      if ("name" in updates || "parentId" in updates || "isBranch" in updates) {
        void qc.invalidateQueries({ queryKey: ["chats"] });
      }
    },
  });
}

/**
 * Hook to update a specific message's content in a chat session.
 *
 * @returns A mutation object for updating a message.
 */
export function useUpdateMessage() {
  return useMutation({
    mutationFn: ({
      chatId,
      messageId,
      content,
      thinkingContent,
    }: {
      chatId: string;
      messageId: string;
      content: string;
      thinkingContent?: string;
    }) => api.updateMessage(chatId, messageId, content, thinkingContent),
  });
}

/**
 * Hook to delete a chat session and its associated data.
 *
 * @returns A mutation object for deleting a chat.
 */
export function useDeleteChat() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.deleteChat,
    onSuccess: (_, id) => {
      clearComposerDraft(id);
      return qc.invalidateQueries({ queryKey: ["chats"] });
    },
  });
}

/**
 * Hook to create a new branch from a specific message in a chat history.
 *
 * @returns A mutation object for branching a chat.
 */
export function useBranchChat() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ id, messageId }: { id: string; messageId: string }) =>
      api.branchChat(id, messageId),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["chats"] }),
  });
}

/**
 * Hook to trigger a re-generation of the last assistant message or a specific turn.
 *
 * @returns A mutation object for regenerating.
 */
export function useRegenerateChat() {
  return useMutation({
    mutationFn: (id: string) => api.regenerateChat(id),
  });
}

/**
 * Hook to continue a partial assistant response.
 *
 * @returns A mutation object for continuing a response.
 */
export function useContinueChat() {
  return useMutation({
    mutationFn: api.continueChat,
  });
}

// --- Inference Presets ---

/**
 * Hook to retrieve all inference presets (sampling configurations).
 *
 * @returns A query object containing the list of {@link InferencePreset} objects.
 */
export function useInferencePresets() {
  return useQuery({
    queryKey: queryKeys.presetsInference(),
    queryFn: ({ signal }) => api.fetchInferencePresets(signal),
  });
}

/**
 * Hook to retrieve built-in and user TypeScript tools the server can execute.
 *
 * @returns A query object containing the tool catalog and search directories.
 */
export function useAvailableTools() {
  return useQuery({
    queryKey: queryKeys.tools(),
    queryFn: ({ signal }) => api.fetchAvailableTools(signal),
  });
}

/**
 * Hook to create a new inference preset.
 *
 * @returns A mutation object for creation.
 */
export function useCreateInferencePreset() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.createInferencePreset,
    onSuccess: () => qc.invalidateQueries({ queryKey: queryKeys.presetsInference() }),
  });
}

/**
 * Hook to update an existing inference preset.
 *
 * @returns A mutation object for update.
 */
export function useUpdateInferencePreset() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({
      id,
      updates,
    }: {
      id: string;
      updates: Parameters<typeof api.updateInferencePreset>[1];
    }) => api.updateInferencePreset(id, updates),
    onSuccess: () => qc.invalidateQueries({ queryKey: queryKeys.presetsInference() }),
  });
}

/**
 * Hook to delete an inference preset.
 *
 * @returns A mutation object for deletion.
 */
export function useDeleteInferencePreset() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.deleteInferencePreset,
    onSuccess: () => qc.invalidateQueries({ queryKey: queryKeys.presetsInference() }),
  });
}

// --- Load Presets ---

/**
 * Hook to retrieve all model load presets (llama-server spawn configs).
 *
 * @returns A query object containing the list of {@link LoadPreset} objects.
 */
export function useLoadPresets() {
  return useQuery({
    queryKey: queryKeys.presetsLoad(),
    queryFn: ({ signal }) => api.fetchLoadPresets(signal),
  });
}

/**
 * Hook to create a new model load preset.
 *
 * @returns A mutation object for creation.
 */
export function useCreateLoadPreset() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.createLoadPreset,
    onSuccess: () => qc.invalidateQueries({ queryKey: queryKeys.presetsLoad() }),
  });
}

/**
 * Hook to update an existing model load preset.
 *
 * @returns A mutation object for update.
 */
export function useUpdateLoadPreset() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({
      id,
      updates,
    }: {
      id: string;
      updates: Parameters<typeof api.updateLoadPreset>[1];
    }) => api.updateLoadPreset(id, updates),
    onSuccess: () => qc.invalidateQueries({ queryKey: queryKeys.presetsLoad() }),
  });
}

/**
 * Hook to delete a model load preset.
 *
 * @returns A mutation object for deletion.
 */
export function useDeleteLoadPreset() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.deleteLoadPreset,
    onSuccess: () => qc.invalidateQueries({ queryKey: queryKeys.presetsLoad() }),
  });
}

/**
 * Hook to retrieve local GGUF LoRA adapters discovered in the configured models directory.
 *
 * @returns A query object containing discovered {@link import("../shared/types").DiscoveredLoraAdapter} entries.
 */
export function useDiscoveredLoras() {
  return useQuery({
    queryKey: queryKeys.loras(),
    queryFn: ({ signal }) => api.fetchDiscoveredLoras(signal),
    staleTime: 30_000,
  });
}

/**
 * Hook to read active runtime LoRA adapters from the currently running llama-server.
 *
 * @param enabled - Only queries when a model server with LoRAs is running.
 * @returns Query object containing {@link import("../shared/types").RuntimeLoraAdapter} entries.
 */
export function useActiveLoraAdapters(enabled: boolean) {
  return useQuery({
    queryKey: queryKeys.activeLoras(),
    queryFn: ({ signal }) => api.fetchActiveLoraAdapters(signal),
    enabled,
    staleTime: 10_000,
  });
}

/**
 * Mutation hook to update active LoRA adapter scales live without reloading the model.
 *
 * @returns Mutation object for updating live LoRA scales.
 */
export function useUpdateActiveLoraAdapters() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.updateActiveLoraAdapters,
    onSuccess: (latest) => {
      qc.setQueryData(queryKeys.activeLoras(), latest);
    },
  });
}

// --- System Presets ---

/**
 * Hook to retrieve all system prompt presets.
 *
 * @returns A query object containing the list of {@link SystemPromptPreset} objects.
 */
export function useSystemPresets() {
  return useQuery({
    queryKey: queryKeys.presetsSystem(),
    queryFn: ({ signal }) => api.fetchSystemPresets(signal),
  });
}

/**
 * Hook to create a new system prompt preset.
 *
 * @returns A mutation object for creation.
 */
export function useCreateSystemPreset() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.createSystemPreset,
    onSuccess: () => qc.invalidateQueries({ queryKey: queryKeys.presetsSystem() }),
  });
}

/**
 * Hook to update an existing system prompt preset.
 *
 * @returns A mutation object for update.
 */
export function useUpdateSystemPreset() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({
      id,
      updates,
    }: {
      id: string;
      updates: Parameters<typeof api.updateSystemPreset>[1];
    }) => api.updateSystemPreset(id, updates),
    onSuccess: () => qc.invalidateQueries({ queryKey: queryKeys.presetsSystem() }),
  });
}

/**
 * Hook to delete a system prompt preset.
 *
 * @returns A mutation object for deletion.
 */
export function useDeleteSystemPreset() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.deleteSystemPreset,
    onSuccess: () => qc.invalidateQueries({ queryKey: queryKeys.presetsSystem() }),
  });
}

// --- Settings ---

/**
 * Hook to retrieve full application settings, or a projected slice via `select`
 * so subscribers skip re-renders when unrelated settings fields change.
 *
 * @param select - Optional selector projecting {@link AppSettings} to a narrower value.
 * @returns A query object containing {@link AppSettings} or the projected value.
 */
export function useSettings<TSelected = AppSettings>(select?: (data: AppSettings) => TSelected) {
  return useQuery({
    queryKey: queryKeys.settings(),
    queryFn: ({ signal }) => api.fetchSettings(signal),
    ...(select ? { select } : {}),
  });
}

/**
 * Hook to update application settings, patching the cached query directly on
 * success to avoid a redundant `GET /api/settings` round-trip.
 *
 * @returns A mutation object for update.
 */
export function useUpdateSettings() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.updateSettings,
    onSuccess: (_, updates) => {
      const existing = qc.getQueryData<AppSettings>(queryKeys.settings());
      if (existing) {
        qc.setQueryData<AppSettings>(queryKeys.settings(), { ...existing, ...updates });
      } else {
        void qc.invalidateQueries({ queryKey: queryKeys.settings() });
      }
    },
  });
}
