/**
 * @packageDocumentation
 * Shared TanStack Query cache keys for client queries and store invalidations.
 */

/**
 * Cache keys for TanStack Query.
 */
export const queryKeys = {
  presetsLoad: () => ["presets", "load"] as const,
  presetsInference: () => ["presets", "inference"] as const,
  presetsSystem: () => ["presets", "system"] as const,
  tools: () => ["tools"] as const,
  chats: (q?: string) => ["chats", { q }] as const,
  settings: () => ["settings"] as const,
};
