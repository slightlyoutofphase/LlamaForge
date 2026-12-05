/**
 * @packageDocumentation
 * Store slice managing hardware discovery, scanned model catalog, process usage,
 * and `llama-server` model loading/unloading lifecycle.
 */

import { modelPathsMatch } from "../../shared/templateCapabilities";
import type { AppProcessUsage, LoadModelRequest, ModelEntry } from "../../shared/types";
import { rescanModels as rescanModelsApi } from "../api";
import { logDebug, logError } from "../logger";
import { useUiStore } from "../uiStore";
import type { StoreRuntime } from "./runtime";
import type { AppSliceCreator, FetchServerStatusOptions, ServerLifecycleSlice } from "./types";

/**
 * Creates the hardware, model inventory, and `llama-server` lifecycle slice.
 *
 * @param runtime - Per-store runtime handles for load request cancellation.
 * @returns Zustand slice creator for {@link ServerLifecycleSlice}.
 */
export function createServerLifecycleSlice(
  runtime: StoreRuntime,
): AppSliceCreator<ServerLifecycleSlice> {
  /**
   * Polls server status after a load request loses its HTTP response.
   *
   * Five consecutive transport failures mean the app server is gone and polling stops.
   *
   * @param requestId - Monotonic load request token.
   * @param signal - Abort signal for the load operation.
   * @returns `true` when status becomes `running` before the deadline.
   */
  const waitForModelLoadAfterDroppedRequest = async (
    requestId: number,
    signal: AbortSignal,
  ): Promise<boolean> => {
    const deadline = Date.now() + 3 * 60 * 1000;
    let transportFailures = 0;
    while (Date.now() < deadline) {
      if (signal.aborted || requestId !== runtime.activeLoadModelRequestId) return false;
      await new Promise<void>((resolve) => {
        const timer = setTimeout(() => {
          signal.removeEventListener("abort", onAbort);
          resolve();
        }, 1000);
        function onAbort() {
          clearTimeout(timer);
          resolve();
        }
        signal.addEventListener("abort", onAbort, { once: true });
      });
      if (signal.aborted || requestId !== runtime.activeLoadModelRequestId) return false;
      try {
        const res = await fetch("/api/server/status", { signal });
        if (!res.ok) {
          transportFailures += 1;
        } else {
          transportFailures = 0;
          const body = (await res.json()) as { status?: string };
          if (body.status === "running") return true;
          if (body.status === "idle") return false;
        }
      } catch {
        if (signal.aborted || requestId !== runtime.activeLoadModelRequestId) return false;
        transportFailures += 1;
      }
      if (transportFailures >= 5) return false;
    }
    return false;
  };

  return (set, get) => ({
    hardware: null,
    serverStatus: "idle",
    loadProgress: null,
    loadProgressStage: null,
    loadProgressDetail: null,
    models: [],
    loadedModel: null,
    loadedConfig: null,
    processUsage: null,

    fetchHardware: async () => {
      try {
        const res = await fetch("/api/hardware");
        if (res.ok) {
          const hardware = await res.json();
          set({ hardware, errorMessage: null });
        } else {
          const errorBody = await res.text().catch(() => "");
          get().addNotification(
            `Failed to fetch hardware: ${res.status}${errorBody ? `: ${errorBody}` : ""}`,
            "error",
            "Retry",
            () => get().fetchHardware(),
          );
        }
      } catch (e: unknown) {
        logError("Fetch hardware failed", e);
        get().addNotification(
          e instanceof Error ? e.message : "Failed to fetch hardware.",
          "error",
          "Retry",
          () => get().fetchHardware(),
        );
      }
    },

    fetchModels: async () => {
      try {
        const res = await fetch("/api/models");
        if (res.ok) {
          const models = (await res.json()) as ModelEntry[];
          set((state) => {
            const loadedPath = state.loadedConfig?.modelPath;
            const resolvedLoadedModel = loadedPath
              ? (models.find((m) => modelPathsMatch(m.primaryPath, loadedPath)) ??
                state.loadedModel)
              : state.loadedModel;
            return { models, loadedModel: resolvedLoadedModel, errorMessage: null };
          });
        } else {
          const errorBody = await res.text().catch(() => "");
          get().addNotification(
            `Failed to fetch models: ${res.status}${errorBody ? `: ${errorBody}` : ""}`,
            "error",
            "Retry",
            () => get().fetchModels(),
          );
        }
      } catch (e: unknown) {
        logError("Fetch models failed", e);
        get().addNotification(
          e instanceof Error ? e.message : "Failed to fetch models.",
          "error",
          "Retry",
          () => get().fetchModels(),
        );
      }
    },

    rescanModels: async () => {
      try {
        const models = await rescanModelsApi();
        set((state) => {
          const loadedPath = state.loadedConfig?.modelPath;
          const resolvedLoadedModel = loadedPath
            ? (models.find((m) => modelPathsMatch(m.primaryPath, loadedPath)) ?? state.loadedModel)
            : state.loadedModel;
          return { models, loadedModel: resolvedLoadedModel, errorMessage: null };
        });
      } catch (e: unknown) {
        logError("Rescan models failed", e);
        get().addNotification(
          e instanceof Error ? e.message : "Failed to rescan models.",
          "error",
          "Retry",
          () => get().rescanModels(),
        );
      }
    },

    fetchServerStatus: async (options?: FetchServerStatusOptions) => {
      const preserveError = options?.preserveError === true;
      const statusHint = get().serverStatus;
      if (runtime.pendingServerStatus && runtime.pendingServerStatusHint === statusHint) {
        const joinedRequestId = runtime.activeServerStatusRequestId;
        await runtime.pendingServerStatus;
        if (!preserveError && runtime.activeServerStatusRequestId === joinedRequestId) {
          set({ errorMessage: null });
        }
        return;
      }

      const requestId = ++runtime.activeServerStatusRequestId;
      const runPromise = (async () => {
        try {
          const res = await fetch("/api/server/status");
          if (requestId !== runtime.activeServerStatusRequestId) return;
          if (res.ok) {
            const data = await res.json();
            if (requestId !== runtime.activeServerStatusRequestId) return;
            const modelPath = data.config?.modelPath;
            if (data.status === "idle") {
              const live = get();
              if (live.isGenerating || live.isWaitingForToolApproval || live.currentGenerationId) {
                runtime.suppressInboundGeneration();
              }
            }
            set((state) => {
              let loadedModel: ModelEntry | null = null;
              if (modelPath) {
                loadedModel =
                  state.models.find((m) => modelPathsMatch(m.primaryPath, modelPath)) || null;
                if (!loadedModel) {
                  const fileName = modelPath.split(/[/\\]/).pop() || "unknown.gguf";
                  loadedModel = {
                    publisher: "unknown",
                    modelName: fileName,
                    primaryPath: modelPath,
                    metadata: {
                      architecture: "unknown",
                      name: fileName,
                      fileSizeBytes: 0,
                      hasVisionEncoder: false,
                      hasAudioEncoder: false,
                      hasToolCalling: false,
                      isDraftModel: false,
                      contextLength: undefined,
                      embeddingLength: undefined,
                      attentionHeadCount: undefined,
                      attentionHeadCountKv: undefined,
                      blockCount: undefined,
                      feedForwardLength: undefined,
                      quantType: undefined,
                      defaultTemperature: undefined,
                      defaultTopK: undefined,
                      defaultTopP: undefined,
                      defaultMinP: undefined,
                      defaultRepeatPenalty: undefined,
                      chatTemplate: undefined,
                    },
                  };
                }
              }
              const serverLoadProgress =
                data.status === "loading" &&
                data.loadProgress &&
                typeof data.loadProgress === "object"
                  ? (data.loadProgress as {
                      progress?: number | null;
                      stage?: string;
                      detail?: string;
                    })
                  : null;
              return {
                serverStatus: data.status,
                loadedModel,
                loadedConfig: data.config ?? null,
                ...(data.status === "loading"
                  ? serverLoadProgress
                    ? {
                        loadProgress:
                          typeof serverLoadProgress.progress === "number"
                            ? serverLoadProgress.progress
                            : null,
                        loadProgressStage: serverLoadProgress.stage ?? null,
                        loadProgressDetail: serverLoadProgress.detail ?? null,
                      }
                    : {}
                  : {
                      loadProgress: null,
                      loadProgressStage: null,
                      loadProgressDetail: null,
                    }),
                ...(preserveError ? {} : { errorMessage: null }),
                ...(data.status === "idle"
                  ? {
                      isGenerating: false,
                      isWaitingForToolApproval: false,
                      pendingToolCallId: null,
                      currentGenerationId: null,
                    }
                  : {}),
              };
            });
            void get().refreshContextUsage();
            if (data.status !== "loading") {
              void get().refreshProcessUsage();
            }
          } else if (get().serverStatus !== "idle") {
            const errorBody = await res.text().catch(() => "");
            get().addNotification(
              `Failed to fetch server status: ${res.status}${errorBody ? `: ${errorBody}` : ""}`,
              "error",
            );
          }
        } catch (e: unknown) {
          if (requestId !== runtime.activeServerStatusRequestId) return;
          if (get().serverStatus !== "idle") {
            logError("Status fetch failed", e);
            get().addNotification(
              e instanceof Error ? e.message : "Server status unavailable.",
              "error",
            );
          }
        } finally {
          if (runtime.activeServerStatusRequestId === requestId) {
            runtime.pendingServerStatus = null;
            runtime.pendingServerStatusHint = null;
          }
        }
      })();

      runtime.pendingServerStatus = runPromise;
      runtime.pendingServerStatusHint = statusHint;
      await runPromise;
    },

    refreshProcessUsage: async () => {
      if (runtime.pendingProcessUsage) {
        await runtime.pendingProcessUsage;
        return;
      }
      let runPromise: Promise<void> | null = null;
      runPromise = (async () => {
        try {
          const res = await fetch("/api/runtime/usage");
          if (!res.ok) return;
          const usage = (await res.json()) as AppProcessUsage;
          set({ processUsage: usage });
        } catch (e: unknown) {
          logDebug("Process usage refresh failed", e);
        }
      })().finally(() => {
        if (runtime.pendingProcessUsage === runPromise) {
          runtime.pendingProcessUsage = null;
        }
      });
      runtime.pendingProcessUsage = runPromise;
      await runPromise;
    },

    loadModel: async (config: LoadModelRequest): Promise<boolean> => {
      const loadReqId = ++runtime.activeLoadModelRequestId;
      runtime.activeLoadModelController?.abort();
      const controller = new AbortController();
      runtime.activeLoadModelController = controller;
      const prevServerStatus = get().serverStatus;
      const generationWasSuppressed = runtime.inboundGenerationSuppressed();
      runtime.suppressInboundGeneration();
      runtime.clearQueuedLiveTokenFrames();
      const restoreGenerationFence = () => {
        if (!generationWasSuppressed && loadReqId === runtime.activeLoadModelRequestId) {
          runtime.releaseInboundGeneration();
        }
      };
      if (useUiStore.getState().rightPanelView === "modelLibrary") {
        useUiStore.getState().setRightPanelView(null);
      }
      set({
        serverStatus: "loading",
        loadProgress: null,
        loadProgressStage: "starting",
        loadProgressDetail: "Starting inference server",
      });
      try {
        const res = await fetch("/api/server/load", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(config),
          signal: controller.signal,
        });
        if (loadReqId !== runtime.activeLoadModelRequestId) return false;
        if (!res.ok) {
          const body = (await res.json().catch(() => ({}))) as { error?: unknown; code?: unknown };
          if (loadReqId !== runtime.activeLoadModelRequestId) return false;
          if (body.code === "LOAD_CANCELLED") {
            set({
              serverStatus: "idle",
              loadProgress: null,
              loadProgressStage: null,
              loadProgressDetail: null,
              loadedModel: null,
              loadedConfig: null,
              errorMessage: null,
              errorActionLabel: null,
              errorAction: null,
            });
            restoreGenerationFence();
            if (prevServerStatus === "running") {
              void get().fetchServerStatus({ preserveError: true });
            }
            return false;
          }
          const errorMessage = body?.error
            ? String(body.error)
            : `Failed to load model: ${res.status}`;
          const shouldOpenSettings =
            body?.code === "NOT_CONFIGURED" || body?.code === "INVALID_PATH";
          const action = shouldOpenSettings
            ? () => useUiStore.getState().setRightPanelView("settings")
            : null;
          if (action) {
            action();
          }
          set({
            serverStatus: "idle",
            loadProgress: null,
            loadProgressStage: null,
            loadProgressDetail: null,
            loadedModel: null,
            loadedConfig: null,
          });
          get().setError(errorMessage, action ? "Settings" : null, action);
          restoreGenerationFence();
          if (prevServerStatus === "running") {
            void get().fetchServerStatus({ preserveError: true });
          }
          return false;
        }
        set({
          serverStatus: "running",
          loadProgress: null,
          loadProgressStage: null,
          loadProgressDetail: null,
          errorMessage: null,
          errorActionLabel: null,
          errorAction: null,
        });
        runtime.releaseInboundGeneration();
        await get().fetchServerStatus();
        return true;
      } catch (e: unknown) {
        if (controller.signal.aborted || loadReqId !== runtime.activeLoadModelRequestId) {
          return false;
        }
        const recovered = await waitForModelLoadAfterDroppedRequest(loadReqId, controller.signal);
        if (controller.signal.aborted || loadReqId !== runtime.activeLoadModelRequestId) {
          return false;
        }
        if (recovered) {
          set({
            serverStatus: "running",
            loadProgress: null,
            loadProgressStage: null,
            loadProgressDetail: null,
            errorMessage: null,
            errorActionLabel: null,
            errorAction: null,
          });
          runtime.releaseInboundGeneration();
          await get().fetchServerStatus();
          return true;
        }
        set({
          serverStatus: "idle",
          loadProgress: null,
          loadProgressStage: null,
          loadProgressDetail: null,
          loadedModel: null,
          loadedConfig: null,
          errorMessage: e instanceof Error ? e.message : "Model load failed.",
        });
        restoreGenerationFence();
        if (prevServerStatus === "running") {
          void get().fetchServerStatus({ preserveError: true });
        }
        return false;
      } finally {
        if (runtime.activeLoadModelController === controller) {
          runtime.activeLoadModelController = null;
        }
      }
    },

    unloadModel: async () => {
      runtime.activeLoadModelRequestId += 1;
      runtime.activeLoadModelController?.abort();
      runtime.activeLoadModelController = null;
      runtime.suppressInboundGeneration();
      runtime.clearQueuedLiveTokenFrames();
      set({
        errorMessage: null,
        isGenerating: false,
        isWaitingForToolApproval: false,
        pendingToolCallId: null,
        currentGenerationId: null,
      });
      try {
        const res = await fetch("/api/server/unload", { method: "POST" });
        if (res.ok) {
          set({
            serverStatus: "idle",
            loadProgress: null,
            loadProgressStage: null,
            loadProgressDetail: null,
            loadedConfig: null,
            loadedModel: null,
            errorMessage: null,
            isGenerating: false,
            isWaitingForToolApproval: false,
            pendingToolCallId: null,
            currentGenerationId: null,
          });
          void get().refreshProcessUsage();
          void get().refreshContextUsage();
        } else {
          runtime.releaseInboundGeneration();
          const errorBody = await res.text().catch(() => "");
          get().addNotification(
            `Failed to unload model: ${res.status}${errorBody ? `: ${errorBody}` : ""}`,
            "error",
            "Retry",
            () => get().unloadModel(),
          );
        }
      } catch (e: unknown) {
        runtime.releaseInboundGeneration();
        logError("Unload failed", e);
        get().addNotification(
          e instanceof Error ? e.message : "Model unload failed.",
          "error",
          "Retry",
          () => get().unloadModel(),
        );
      }
    },
  });
}
