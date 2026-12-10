/**
 * @packageDocumentation
 * Low-level fetch wrappers for the LlamaForge REST API.
 * All functions return promises, enforce timeouts via {@link request},
 * encode path parameters, and preserve backend error messages on non-OK responses.
 */

import type {
  AppSettings,
  AvailableTool,
  ChatMessage,
  ChatSession,
  DiscoveredLoraAdapter,
  HardwareOptimizationResult,
  HardwareOptimizeRequest,
  InferencePreset,
  LoadPreset,
  LoadPresetUpdate,
  ModelEntry,
  ModelLoadConfig,
  RuntimeLoraAdapter,
  SystemPromptPreset,
} from "../shared/types";
import { request, responseErrorMessage } from "./http";

/**
 * Fetches all available model load presets from the backend.
 *
 * @param signal - Optional abort signal to cancel the request.
 * @returns A promise resolving to an array of {@link LoadPreset}.
 * @throws {Error} If the fetch fails.
 */
export async function fetchLoadPresets(signal?: AbortSignal): Promise<LoadPreset[]> {
  const res = await request("/api/presets/load", signal ? { signal } : {});
  if (!res.ok) throw new Error(await responseErrorMessage(res, "Failed to fetch load presets"));
  return res.json();
}

/**
 * Creates a new model load preset.
 *
 * @param preset - The {@link LoadPreset} object to persist.
 * @returns A promise that resolves when the preset is created.
 */
export async function createLoadPreset(preset: LoadPreset): Promise<void> {
  const res = await request("/api/presets/load", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(preset),
  });
  if (!res.ok) throw new Error(await responseErrorMessage(res, "Failed to create load preset"));
}

/**
 * Updates an existing model load preset.
 *
 * @param id - The unique ID of the preset to update.
 * @param updates - Partial object containing fields to change.
 * @returns A promise that resolves when the update is complete.
 */
export async function updateLoadPreset(id: string, updates: LoadPresetUpdate): Promise<void> {
  const res = await request(`/api/presets/load/${encodeURIComponent(id)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(updates),
  });
  if (!res.ok) throw new Error(await responseErrorMessage(res, "Failed to update load preset"));
}

/**
 * Deletes a model load preset.
 *
 * @param id - The unique ID of the preset to remove.
 * @returns A promise that resolves when the deletion is complete.
 */
export async function deleteLoadPreset(id: string): Promise<void> {
  const res = await request(`/api/presets/load/${encodeURIComponent(id)}`, { method: "DELETE" });
  if (!res.ok) throw new Error(await responseErrorMessage(res, "Failed to delete load preset"));
}

/**
 * Fetches all available inference presets from the backend.
 *
 * @param signal - Optional abort signal to cancel the request.
 * @returns A promise resolving to an array of {@link InferencePreset}.
 * @throws {Error} If the fetch fails.
 */
export async function fetchInferencePresets(signal?: AbortSignal): Promise<InferencePreset[]> {
  const res = await request("/api/presets/inference", signal ? { signal } : {});
  if (!res.ok)
    throw new Error(await responseErrorMessage(res, "Failed to fetch inference presets"));
  return res.json();
}

/**
 * Catalog of executable TypeScript tools discovered by the server.
 */
export interface AvailableToolsResponse {
  /** Built-in and user tools the server can execute. */
  tools: AvailableTool[];
  /** Absolute directories scanned for user `*.ts` tool modules. */
  directories: string[];
}

/**
 * Fetches built-in and user TypeScript tools the server can execute.
 *
 * @param signal - Optional abort signal to cancel the request.
 * @returns A promise resolving to the tool catalog and search directories.
 * @throws {Error} If the fetch fails.
 */
export async function fetchAvailableTools(signal?: AbortSignal): Promise<AvailableToolsResponse> {
  const res = await request("/api/tools", signal ? { signal } : {});
  if (!res.ok) throw new Error(await responseErrorMessage(res, "Failed to fetch tools"));
  return res.json();
}

/**
 * Creates a new inference preset.
 *
 * @param preset - The {@link InferencePreset} object to persist.
 * @returns A promise that resolves when the preset is created.
 */
export async function createInferencePreset(preset: InferencePreset): Promise<void> {
  const res = await request("/api/presets/inference", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(preset),
  });
  if (!res.ok)
    throw new Error(await responseErrorMessage(res, "Failed to create inference preset"));
}

/**
 * Updates an existing inference preset.
 *
 * @param id - The unique ID of the preset to update.
 * @param updates - Partial object containing fields to change.
 * @returns A promise that resolves when the update is complete.
 */
export async function updateInferencePreset(
  id: string,
  updates: Omit<Partial<InferencePreset>, "samplers" | "reasoningBudgetMessage"> & {
    samplers?: InferencePreset["samplers"] | null;
    reasoningBudgetMessage?: string | null;
  },
): Promise<void> {
  const writable: Record<string, unknown> = { ...updates };
  delete writable["isDefault"];
  delete writable["sourceModelPath"];
  const res = await request(`/api/presets/inference/${encodeURIComponent(id)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(writable),
  });
  if (!res.ok)
    throw new Error(await responseErrorMessage(res, "Failed to update inference preset"));
}

/**
 * Deletes an inference preset.
 *
 * @param id - The unique ID of the preset to remove.
 * @returns A promise that resolves when the deletion is complete.
 */
export async function deleteInferencePreset(id: string): Promise<void> {
  const res = await request(`/api/presets/inference/${encodeURIComponent(id)}`, {
    method: "DELETE",
  });
  if (!res.ok)
    throw new Error(await responseErrorMessage(res, "Failed to delete inference preset"));
}

/**
 * Fetches all chat sessions from the backend, optionally filtered.
 *
 * @param q - Search query string.
 * @param limit - Maximum number of chats to return.
 * @param offset - Number of chats to skip before returning results.
 * @param signal - Optional abort signal to cancel the request.
 * @returns A promise resolving to an array of {@link ChatSession}.
 * @throws {Error} If the fetch fails.
 */
export async function fetchChats(
  q?: string,
  limit?: number,
  offset?: number,
  signal?: AbortSignal,
): Promise<ChatSession[]> {
  const params = new URLSearchParams();
  if (q) params.set("q", q);
  if (limit !== undefined) params.set("limit", limit.toString());
  if (offset !== undefined) params.set("offset", offset.toString());

  const url = `/api/chats${params.toString() ? `?${params.toString()}` : ""}`;
  const res = await request(url, signal ? { signal } : {});
  if (!res.ok) throw new Error(await responseErrorMessage(res, "Failed to fetch chats"));
  return res.json();
}

/**
 * Creates a new chat session.
 *
 * @param data - Initial metadata for the chat session.
 * @returns A promise resolving to the created {@link ChatSession}.
 */
export async function createChat(data: Partial<ChatSession> = {}): Promise<ChatSession> {
  const res = await request("/api/chats", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
  if (!res.ok) throw new Error(await responseErrorMessage(res, "Failed to create chat"));
  return res.json();
}

/**
 * Updates an existing chat session's metadata.
 *
 * @param id - The unique UUID of the chat.
 * @param updates - Partial object containing updates.
 * @returns A promise that resolves when complete.
 */
export async function updateChat(id: string, updates: Partial<ChatSession>): Promise<void> {
  const res = await request(`/api/chats/${encodeURIComponent(id)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(updates),
  });
  if (!res.ok) throw new Error(await responseErrorMessage(res, "Failed to update chat"));
}

/**
 * Updates a specific message's content.
 *
 * @param chatId - The ID of the chat.
 * @param messageId - The ID of the message.
 * @param content - The new text content.
 * @param thinkingContent - Optional updated thinking block.
 * @returns A promise that resolves when complete.
 */
export async function updateMessage(
  chatId: string,
  messageId: string,
  content: string,
  thinkingContent?: string,
): Promise<void> {
  const res = await request(
    `/api/chats/${encodeURIComponent(chatId)}/messages/${encodeURIComponent(messageId)}`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content, thinkingContent }),
    },
  );
  if (!res.ok) throw new Error(await responseErrorMessage(res, "Failed to update message"));
}

/**
 * Deletes a chat session.
 *
 * @param id - The ID of the chat.
 * @returns A promise that resolves when complete.
 */
export async function deleteChat(id: string): Promise<void> {
  const res = await request(`/api/chats/${encodeURIComponent(id)}`, { method: "DELETE" });
  if (!res.ok) throw new Error(await responseErrorMessage(res, "Failed to delete chat"));
}

/**
 * Creates a new branch from a specific message index.
 *
 * @param id - The source chat ID.
 * @param messageId - The message ID to branch from.
 * @returns A promise resolving to the new chat identifier.
 */
export async function branchChat(id: string, messageId: string): Promise<{ id: string }> {
  const res = await request(`/api/chats/${encodeURIComponent(id)}/branch`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ messageId }),
  });
  if (!res.ok) throw new Error(await responseErrorMessage(res, "Failed to branch chat"));
  return res.json();
}

/**
 * Triggers re-generation for the active turn in a chat.
 *
 * @param id - The chat ID.
 * @returns A promise resolving to the new message metadata.
 */
export async function regenerateChat(
  id: string,
  options?: { discardSwipes?: boolean },
): Promise<{ messageId: string }> {
  const res = await request(`/api/chats/${encodeURIComponent(id)}/regenerate`, {
    method: "POST",
    ...(options?.discardSwipes
      ? {
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ discardSwipes: true }),
        }
      : {}),
  });
  if (!res.ok) throw new Error(await responseErrorMessage(res, "Failed to regenerate chat"));
  return res.json();
}

/**
 * Switches the active swipe alternative on an assistant message.
 *
 * @param chatId - Owning chat ID.
 * @param messageId - Assistant message ID.
 * @param target - Explicit zero-based `index` or relative `delta` (`-1` or `1`).
 * @returns Updated hydrated {@link ChatMessage}.
 */
export async function switchMessageSwipe(
  chatId: string,
  messageId: string,
  target: { index?: number; delta?: number },
): Promise<ChatMessage> {
  const res = await request(
    `/api/chats/${encodeURIComponent(chatId)}/messages/${encodeURIComponent(messageId)}/swipe`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(target),
    },
  );
  if (!res.ok) throw new Error(await responseErrorMessage(res, "Failed to switch response swipe"));
  return res.json();
}

/**
 * Inserts an assistant prefill message and optionally triggers continuation generation from it.
 *
 * @param chatId - Target chat ID.
 * @param content - Opening assistant text to prefill.
 * @param options - Whether to continue generating and optional inference preset override.
 * @returns Inserted assistant message ID.
 */
export async function prefillAssistantMessage(
  chatId: string,
  content: string,
  options?: { generate?: boolean; inferencePresetId?: string | undefined },
): Promise<{ messageId: string }> {
  const res = await request(`/api/chats/${encodeURIComponent(chatId)}/prefill`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      content,
      generate: options?.generate ?? true,
      ...(options?.inferencePresetId ? { inferencePresetId: options.inferencePresetId } : {}),
    }),
  });
  if (!res.ok)
    throw new Error(await responseErrorMessage(res, "Failed to prefill assistant reply"));
  return res.json();
}

/**
 * Continues a partial assistant response.
 *
 * @param id - The chat ID.
 * @returns A promise resolving to the updated message metadata.
 */
export async function continueChat(id: string): Promise<{ messageId: string }> {
  const res = await request(`/api/chats/${encodeURIComponent(id)}/continue`, { method: "POST" });
  if (!res.ok) throw new Error(await responseErrorMessage(res, "Failed to continue chat"));
  return res.json();
}

/**
 * Triggers manual AI title generation for a chat session.
 *
 * @param chatId - The unique UUID of the chat to name.
 * @returns A promise resolving to the updated title payload.
 * @throws {Error} If no model is running, the chat has no reply yet, or naming fails.
 */
export async function autonameChat(chatId: string): Promise<{ success: boolean; name?: string }> {
  const res = await request("/api/autoname", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ chatId }),
  });
  if (!res.ok) throw new Error(await responseErrorMessage(res, "Failed to generate chat title"));
  return res.json();
}

/**
 * Fetches all system prompt presets.
 *
 * @param signal - Optional abort signal to cancel the request.
 * @returns A promise resolving to an array of {@link SystemPromptPreset}.
 */
export async function fetchSystemPresets(signal?: AbortSignal): Promise<SystemPromptPreset[]> {
  const res = await request("/api/presets/system", signal ? { signal } : {});
  if (!res.ok) throw new Error(await responseErrorMessage(res, "Failed to fetch system presets"));
  return res.json();
}

/**
 * Creates a new system prompt preset.
 *
 * @param preset - The {@link SystemPromptPreset} object.
 * @returns A promise that resolves when complete.
 */
export async function createSystemPreset(preset: SystemPromptPreset): Promise<void> {
  const res = await request("/api/presets/system", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(preset),
  });
  if (!res.ok) throw new Error(await responseErrorMessage(res, "Failed to create system preset"));
}

/**
 * Updates an existing system prompt preset.
 *
 * @param id - The unique ID.
 * @param updates - Partial updates.
 * @returns A promise that resolves when complete.
 */
export async function updateSystemPreset(
  id: string,
  updates: Partial<SystemPromptPreset>,
): Promise<void> {
  const res = await request(`/api/presets/system/${encodeURIComponent(id)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(updates),
  });
  if (!res.ok) throw new Error(await responseErrorMessage(res, "Failed to update system preset"));
}

/**
 * Deletes a system prompt preset.
 *
 * @param id - The ID to remove.
 * @returns A promise that resolves when complete.
 */
export async function deleteSystemPreset(id: string): Promise<void> {
  const res = await request(`/api/presets/system/${encodeURIComponent(id)}`, { method: "DELETE" });
  if (!res.ok) throw new Error(await responseErrorMessage(res, "Failed to delete system preset"));
}

// --- Settings ---

/**
 * Fetches application settings.
 *
 * @param signal - Optional abort signal to cancel the request.
 * @returns A promise resolving to the settings object.
 */
export async function fetchSettings(signal?: AbortSignal): Promise<AppSettings> {
  const res = await request("/api/settings", signal ? { signal } : {});
  if (!res.ok) throw new Error(await responseErrorMessage(res, "Failed to fetch settings"));
  return res.json();
}

/**
 * Updates application settings.
 *
 * @param updates - Partial settings object.
 * @returns A promise that resolves when complete.
 */
export async function updateSettings(updates: Partial<AppSettings>): Promise<void> {
  const res = await request("/api/settings", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(updates),
  });
  if (!res.ok) throw new Error(await responseErrorMessage(res, "Failed to update settings"));
}

/**
 * Triggers a forced rescan of the models directory on the server.
 *
 * @returns A promise resolving to the updated model list.
 * @throws {Error} If the rescan request fails.
 */
export async function rescanModels(): Promise<ModelEntry[]> {
  const res = await request("/api/models/rescan", { method: "POST" });
  if (!res.ok) throw new Error(await responseErrorMessage(res, "Failed to rescan models"));
  return res.json();
}

/**
 * Fetches local GGUF LoRA adapters discovered inside the configured models directory.
 *
 * @param signal - Optional abort signal to cancel the request.
 * @returns Discovered LoRA adapters.
 * @throws {Error} If the fetch fails.
 */
export async function fetchDiscoveredLoras(signal?: AbortSignal): Promise<DiscoveredLoraAdapter[]> {
  const res = await request("/api/loras", signal ? { signal } : {});
  if (!res.ok) throw new Error(await responseErrorMessage(res, "Failed to fetch LoRA adapters"));
  return res.json();
}

/**
 * Queries the active runtime LoRA adapters from the currently running llama-server.
 *
 * @param signal - Optional abort signal to cancel the request.
 * @returns Loaded runtime LoRA adapters (empty when no server is running).
 * @throws {Error} If the fetch fails.
 */
export async function fetchActiveLoraAdapters(signal?: AbortSignal): Promise<RuntimeLoraAdapter[]> {
  const res = await request("/api/server/lora-adapters", signal ? { signal } : {});
  if (!res.ok) {
    throw new Error(await responseErrorMessage(res, "Failed to fetch active LoRA adapters"));
  }
  return res.json();
}

/**
 * Updates active LoRA adapter scales on the currently running llama-server.
 *
 * @param updates - Array of `{ id, scale }` pairs to apply globally.
 * @returns Updated runtime LoRA adapter states.
 * @throws {Error} If the update fails.
 */
export async function updateActiveLoraAdapters(
  updates: ReadonlyArray<{ id: number; scale: number }>,
): Promise<RuntimeLoraAdapter[]> {
  const res = await request("/api/server/lora-adapters", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ adapters: updates }),
  });
  if (!res.ok) {
    throw new Error(await responseErrorMessage(res, "Failed to update active LoRA adapters"));
  }
  return res.json();
}

/**
 * Normalizes a `/api/hardware/optimize` response, preserving full structured
 * {@link HardwareOptimizationResult} payloads and gracefully wrapping legacy
 * flat `Partial<ModelLoadConfig>` payloads returned by older mocks.
 *
 * @param raw - Parsed JSON response from `/api/hardware/optimize`.
 * @returns Normalized {@link HardwareOptimizationResult}.
 */
function normalizeOptimizationResponse(raw: unknown): HardwareOptimizationResult {
  if (raw && typeof raw === "object" && "config" in raw && "budget" in raw && "strategy" in raw) {
    return raw as HardwareOptimizationResult;
  }
  const legacyConfig = (raw && typeof raw === "object" ? raw : {}) as Partial<ModelLoadConfig>;
  return {
    config: legacyConfig,
    goal: "balanced",
    strategy: legacyConfig.gpuLayers === 0 ? "cpu_only" : "full_gpu",
    budget: {
      vramBudgetBytes: 0,
      vramTotalBytes: 0,
      vramWeightsBytes: 0,
      vramKvCacheBytes: 0,
      vramCompanionBytes: 0,
      vramComputeBytes: 0,
      vramReserveBytes: 0,
      ramTotalBytes: 0,
      ramAvailableBytes: 0,
      ramWeightsBytes: 0,
      ramKvCacheBytes: 0,
      ramPromptCacheBytes: 0,
    },
    explanations: [],
    hardware: { totalRamBytes: 0, cpuThreads: 0, gpus: [] },
    usedExactTensorLayout: false,
  };
}

/**
 * Forces a hardware-aware optimization for a specific model path or full request payload.
 *
 * @param input - Absolute model path string or full {@link HardwareOptimizeRequest}.
 * @param signal - Optional abort signal to cancel an in-flight optimization request.
 * @returns A promise resolving to a structured {@link HardwareOptimizationResult}.
 * @throws {Error} If the optimization request fails.
 */
export async function optimizeHardware(
  input: string | HardwareOptimizeRequest,
  signal?: AbortSignal,
): Promise<HardwareOptimizationResult> {
  const payload: HardwareOptimizeRequest = typeof input === "string" ? { modelPath: input } : input;
  const res = await request("/api/hardware/optimize", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    ...(signal ? { signal } : {}),
  });
  if (!res.ok) throw new Error(await responseErrorMessage(res, "Hardware optimization failed"));
  return normalizeOptimizationResponse(await res.json());
}
