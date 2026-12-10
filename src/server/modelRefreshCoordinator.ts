/**
 * @packageDocumentation
 * Shared coordinator for model directory scanning, GGUF metadata population,
 * and transactional default-preset seeding.
 *
 * Ensures startup scans and early `/api/models` HTTP requests coalesce onto
 * the same in-flight promise rather than launching duplicate concurrent scans.
 */

import path from "node:path";
import type { DiscoveredLoraAdapter, ModelEntry } from "../shared/types";
import { logError, logInfo } from "./logger";
import { populateMetadata, scanLoraAdapters, scanModels } from "./modelScanner";
import { getMetadataForPath } from "./persistence/chatRepo";
import { ensureModelDefaultPresets } from "./persistence/presetRepo";
import { broadcast } from "./wsHub";

/**
 * Options controlling whether a model refresh populates GGUF metadata, seeds
 * default presets, and broadcasts preset updates to connected clients.
 */
export interface ModelRefreshOptions {
  /** When `true`, parses GGUF metadata and seeds default load/inference presets. */
  withSideEffects: boolean;
  /** When `true` (and `withSideEffects` is `true`), broadcasts `{ type: "presets_updated" }`. */
  emitBroadcast?: boolean | undefined;
}

/**
 * Options for reading the current model snapshot.
 */
export interface GetModelsSnapshotOptions {
  /** When `true`, bypasses cached entries and forces a full rescan with metadata population. */
  forceRefresh?: boolean | undefined;
  /** Whether a forced refresh should broadcast `{ type: "presets_updated" }` (defaults to `true`). */
  emitBroadcast?: boolean | undefined;
}

/**
 * Coordinator managing cached and in-flight model scans for a server instance.
 */
export interface ModelRefreshCoordinator {
  /**
   * Starts a fresh scan of `modelsPath`, tagging it with a monotonic generation
   * so stale scans from earlier paths cannot overwrite newer results.
   *
   * @param modelsPath - Root models directory to scan.
   * @param options - Controls metadata population, preset seeding, and WS broadcast.
   * @returns Refreshed model entries.
   */
  refreshModels(modelsPath: string, options: ModelRefreshOptions): Promise<ModelEntry[]>;
  /**
   * Returns the current model snapshot for `modelsPath`, reusing cached entries
   * or coalescing onto an active in-flight scan when `forceRefresh` is false.
   *
   * @param modelsPath - Root models directory.
   * @param options - Refresh options.
   * @returns Current model snapshot.
   */
  getModelsSnapshot(modelsPath: string, options?: GetModelsSnapshotOptions): Promise<ModelEntry[]>;
  /**
   * Returns discovered GGUF LoRA adapters for `modelsPath`, serving cached
   * results captured during the main model scan when available.
   *
   * @param modelsPath - Root models directory.
   * @param options - Optional refresh flags.
   * @returns Discovered LoRA adapters sorted by display name.
   */
  getLorasSnapshot(
    modelsPath: string,
    options?: GetModelsSnapshotOptions,
  ): Promise<DiscoveredLoraAdapter[]>;
}

/**
 * Normalizes a configured models directory path so cache and in-flight keys
 * match consistently across slashes and Windows drive-letter casing.
 *
 * @param modelsPath - Raw models directory path from settings.
 * @returns Normalized absolute path key.
 */
function normalizeModelsPathKey(modelsPath: string): string {
  const resolved = path.resolve(modelsPath);
  return process.platform === "win32" ? resolved.toLowerCase() : resolved;
}

const METADATA_HYDRATE_CONCURRENCY = 6;

/**
 * Hydrates raw scanned model entries with any metadata already cached in persistence,
 * skipping entries whose metadata was already attached during {@link scanModels}.
 *
 * @param rawModels - Raw model entries returned by the filesystem scan.
 * @returns Models enriched with cached metadata when available.
 */
async function readCachedModelMetadata(rawModels: ModelEntry[]): Promise<ModelEntry[]> {
  return Promise.all(
    rawModels.map(async (model) => {
      if (model.metadata) return model;
      const cachedMetadata = await getMetadataForPath(model.primaryPath);
      return cachedMetadata ? { ...model, metadata: cachedMetadata } : model;
    }),
  );
}

/**
 * Populates missing metadata on scanned model entries with bounded concurrency,
 * skipping entries that {@link scanModels} already populated and cached.
 *
 * @param rawModels - Model entries returned by the filesystem scan.
 * @returns Fully populated model entries in input order.
 */
async function populateMissingMetadata(rawModels: ModelEntry[]): Promise<ModelEntry[]> {
  const results = new Array<ModelEntry>(rawModels.length);
  const missingIndexes: number[] = [];
  for (let i = 0; i < rawModels.length; i++) {
    const model = rawModels[i];
    if (!model) continue;
    if (model.metadata) {
      results[i] = model;
    } else {
      missingIndexes.push(i);
    }
  }
  if (missingIndexes.length === 0) return results;

  let nextCursor = 0;
  const workerCount = Math.min(METADATA_HYDRATE_CONCURRENCY, missingIndexes.length);
  await Promise.all(
    Array.from({ length: workerCount }, async () => {
      while (true) {
        const cursor = nextCursor++;
        if (cursor >= missingIndexes.length) break;
        const idx = missingIndexes[cursor];
        if (idx === undefined) continue;
        const model = rawModels[idx];
        if (!model) continue;
        results[idx] = await populateMetadata(model);
      }
    }),
  );
  return results;
}

/**
 * Creates an isolated {@link ModelRefreshCoordinator} instance.
 *
 * `startServer()` creates one coordinator and injects it into `createRouter()`
 * so startup scans and HTTP routes share the same cache and in-flight state.
 * Standalone `createRouter()` calls (e.g., in tests) receive their own fresh
 * coordinator by default.
 *
 * @returns A new model refresh coordinator.
 */
export function createModelRefreshCoordinator(): ModelRefreshCoordinator {
  let cachedModels: { modelsPath: string; models: ModelEntry[] } | null = null;
  let cachedLoras: { modelsPath: string; loras: DiscoveredLoraAdapter[] } | null = null;
  let refreshState: {
    modelsPath: string;
    promise: Promise<ModelEntry[]>;
    generation: number;
  } | null = null;
  let refreshGeneration = 0;

  const refreshModels = async (
    modelsPath: string,
    options: ModelRefreshOptions,
  ): Promise<ModelEntry[]> => {
    const pathKey = normalizeModelsPathKey(modelsPath);
    const generation = ++refreshGeneration;
    const withSideEffects = options.withSideEffects;
    const emitBroadcast = options.emitBroadcast ?? withSideEffects;

    const refreshPromise = (async () => {
      let discoveredLoras: DiscoveredLoraAdapter[] | null = null;
      const rawModels = await scanModels(modelsPath, {
        onLorasDiscovered: (loras) => {
          discoveredLoras = loras;
        },
      });
      const models = withSideEffects
        ? await populateMissingMetadata(rawModels)
        : await readCachedModelMetadata(rawModels);

      if (generation === refreshGeneration) {
        cachedModels = { modelsPath: pathKey, models };
        if (discoveredLoras !== null) {
          cachedLoras = { modelsPath: pathKey, loras: discoveredLoras };
        }
      }

      if (withSideEffects && generation === refreshGeneration) {
        try {
          logInfo("Synchronous model metadata population complete.");
          await ensureModelDefaultPresets(models);
          if (emitBroadcast) {
            broadcast({ type: "presets_updated" });
          }
        } catch (e) {
          logError("Synchronous model metadata population failed:", e);
        }
      }

      return models;
    })();

    const tracked = refreshPromise.finally(() => {
      if (refreshState?.promise === tracked) {
        refreshState = null;
      }
    });
    refreshState = { modelsPath: pathKey, promise: tracked, generation };
    // Callers await `refreshPromise`. Attach a no-op rejection handler on the
    // derived tracking promise so rejections are never reported as unhandled.
    void tracked.catch(() => {});

    return refreshPromise;
  };

  const getModelsSnapshot = async (
    modelsPath: string,
    options: GetModelsSnapshotOptions = {},
  ): Promise<ModelEntry[]> => {
    const forceRefresh = options.forceRefresh ?? false;
    const pathKey = normalizeModelsPathKey(modelsPath);
    if (!forceRefresh && cachedModels?.modelsPath === pathKey) {
      return cachedModels.models;
    }
    if (!forceRefresh && refreshState?.modelsPath === pathKey) {
      return refreshState.promise;
    }
    return refreshModels(modelsPath, {
      withSideEffects: forceRefresh,
      emitBroadcast: options.emitBroadcast ?? forceRefresh,
    });
  };

  const getLorasSnapshot = async (
    modelsPath: string,
    options: GetModelsSnapshotOptions = {},
  ): Promise<DiscoveredLoraAdapter[]> => {
    const forceRefresh = options.forceRefresh ?? false;
    const pathKey = normalizeModelsPathKey(modelsPath);
    if (!forceRefresh && cachedLoras?.modelsPath === pathKey) {
      return cachedLoras.loras;
    }
    await getModelsSnapshot(modelsPath, options);
    if (cachedLoras?.modelsPath === pathKey) {
      return cachedLoras.loras;
    }
    const loras = await scanLoraAdapters(modelsPath);
    cachedLoras = { modelsPath: pathKey, loras };
    return loras;
  };

  return {
    refreshModels,
    getModelsSnapshot,
    getLorasSnapshot,
  };
}
