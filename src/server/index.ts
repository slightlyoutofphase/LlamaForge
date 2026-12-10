/**
 * @packageDocumentation
 * Entry point for the LlamaForge Bun backend server.
 *
 * Initialises the SQLite database, binds the HTTP + WebSocket server with a
 * shared model refresh coordinator, populates model metadata/default presets,
 * and registers ordered graceful/forced shutdown handlers.
 */
import { serve } from "bun";
import { resolveSpecDraftModelPath } from "../shared/defaults";
import type { ModelEntry } from "../shared/types";
import { shutdownCalculateWorker } from "./builtinTools/calculate";
import { killActiveModelProcessSync, loadModel, unloadModel } from "./llamaServer";
import { logError, logInfo, logStatus, logWarn } from "./logger";
import { createModelRefreshCoordinator } from "./modelRefreshCoordinator";
import { isProductionMode } from "./origin";
import { cleanupOrphanedAttachments } from "./persistence/cleanup";
import { initDb, resetDb } from "./persistence/db";
import { loadSettings } from "./persistence/settingsRepo";
import { createRouter } from "./router";
import { installWindowsConsoleCloseHandler } from "./windowsLifetime";
import { closeAllConnections } from "./wsHub";

/** Maximum time graceful shutdown waits for `unloadModel()` before force-killing. */
const SHUTDOWN_UNLOAD_TIMEOUT_MS = 10_000;

/** Detaches signal listeners and timers registered by the most recent `startServer()` call. */
let activeLifecycleTeardown: (() => void) | null = null;

/**
 * Detaches any signal listeners and recurring cleanup timers registered by
 * {@link startServer}. Primarily useful for tests that invoke `startServer()`
 * without sending OS termination signals.
 *
 * @returns No return value.
 * @internal
 */
export function detachServerLifecycleHandlers(): void {
  activeLifecycleTeardown?.();
  activeLifecycleTeardown = null;
}

/**
 * Resolves the Bun server listen port from persisted settings.
 *
 * @param settings - Persisted application settings loaded from the database.
 * @returns The configured Bun server port, or the default LlamaForge port when unset.
 */
function resolveServerPort(settings: Awaited<ReturnType<typeof loadSettings>>): number {
  return settings.serverPort ?? 11435;
}

/**
 * Maps Bun listen failures to user-facing startup errors.
 *
 * @param port - Port the Bun server attempted to bind.
 * @param err - Raw error thrown by Bun while binding the HTTP server.
 * @returns A normalized error suitable for surfacing in logs or startup failures.
 */
function describeBindFailure(port: number, err: unknown): Error {
  const message = err instanceof Error ? err.message : String(err);
  if (message.includes("EADDRINUSE") || /address.+in use/i.test(message)) {
    return new Error(
      `Configured Bun server port ${port} is already in use. Choose a different Bun Server Port in Settings and restart LlamaForge.`,
    );
  }
  return err instanceof Error ? err : new Error(message);
}

/**
 * Starts the Bun HTTP and WebSocket server for the LlamaForge backend.
 *
 * @param options - Startup options controlling optional recurring maintenance tasks and shutdown timeout.
 * @returns The active Bun server instance.
 * @throws {Error} If the database initialization, router setup, or server bind fails.
 * @example
 * ```ts
 * const server = await startServer({ scheduleRecurringCleanup: false });
 * console.log(server.port);
 * ```
 */
export async function startServer(
  options: {
    /** Whether to schedule the 24-hour recurring attachment cleanup timer. Defaults to `true`. */
    scheduleRecurringCleanup?: boolean;
    /** Override for the graceful shutdown `unloadModel()` timeout in ms (for tests). */
    shutdownUnloadTimeoutMs?: number;
  } = {},
) {
  // Release any signal listeners or cleanup timers left over from an earlier startServer call.
  detachServerLifecycleHandlers();

  await initDb();
  const settings = await loadSettings();

  /**
   * Runs attachment cleanup once and logs any non-fatal cleanup failure.
   *
   * @returns A promise that resolves once the cleanup attempt finishes.
   */
  const scheduleCleanup = async () => {
    try {
      await cleanupOrphanedAttachments();
    } catch (e) {
      logError("Cleanup failed:", e);
    }
  };

  let cleanupInterval: ReturnType<typeof setInterval> | null = null;
  if (options.scheduleRecurringCleanup ?? true) {
    cleanupInterval = setInterval(scheduleCleanup, 24 * 60 * 60 * 1000);
    cleanupInterval.unref?.();
  }

  const isProd = isProductionMode();
  const port = resolveServerPort(settings);
  const hostname = "127.0.0.1";

  logStatus(`Starting LlamaForge Server on http://${hostname}:${port} (Prod: ${isProd})`);

  const modelCoordinator = createModelRefreshCoordinator();
  const router = createRouter({ modelCoordinator });

  let server: ReturnType<typeof serve>;
  try {
    server = serve({
      port,
      hostname,
      // Bun's default 10s idle timeout closes a request that has not written
      // bytes yet, including a model load that is still in progress.
      idleTimeout: 0,
      fetch: router.fetch,
      websocket: router.websocket,
    });
  } catch (err) {
    if (cleanupInterval) {
      clearInterval(cleanupInterval);
      cleanupInterval = null;
    }
    throw describeBindFailure(port, err);
  }

  const unloadTimeoutMs = options.shutdownUnloadTimeoutMs ?? SHUTDOWN_UNLOAD_TIMEOUT_MS;
  let shutdownInProgress = false;
  let forceExitInProgress = false;

  /**
   * Clears the recurring maintenance timer if still active.
   *
   * @returns No return value.
   */
  const clearCleanupTimer = () => {
    if (cleanupInterval) {
      clearInterval(cleanupInterval);
      cleanupInterval = null;
    }
  };

  /**
   * Kills llama-server, closes browser sockets, stops HTTP, closes SQLite, and
   * exits immediately without waiting for graceful unload.
   *
   * Invoked on a second SIGINT/SIGTERM during graceful shutdown, or when the
   * Windows console window closes.
   *
   * @returns No return value.
   */
  const forceExit = () => {
    if (forceExitInProgress) return;
    forceExitInProgress = true;
    shutdownInProgress = true;
    detachListeners();
    clearCleanupTimer();
    try {
      server.stop(true);
    } catch (e) {
      logError("Failed to stop the HTTP server during forced shutdown:", e);
    }
    try {
      closeAllConnections(1001, "Server shutting down");
    } catch (e) {
      logError("Failed to close WebSocket clients during forced shutdown:", e);
    }
    try {
      killActiveModelProcessSync();
    } catch (e) {
      logError("Failed to kill llama-server during forced shutdown:", e);
    }
    try {
      resetDb();
    } catch (e) {
      logError("Failed to close database during forced shutdown:", e);
    }
    process.exit(0);
  };

  /**
   * Stops HTTP first so no incoming requests can reopen SQLite, closes sockets,
   * races `unloadModel()` against a bounded timeout (falling back to a sync
   * kill), and closes SQLite last before exiting.
   *
   * @returns No return value.
   */
  const cleanup = () => {
    if (shutdownInProgress) {
      // A second termination signal during graceful shutdown forces immediate exit.
      forceExit();
      return;
    }
    shutdownInProgress = true;
    clearCleanupTimer();
    shutdownCalculateWorker();
    logInfo("Shutting down LlamaForge Server...");

    void (async () => {
      // 1. Stop accepting new HTTP requests first so nothing can reopen SQLite.
      try {
        server.stop(true);
      } catch (e) {
        logError("Failed to stop the HTTP server during shutdown:", e);
      }

      // 2. Close active WebSocket clients cleanly.
      try {
        closeAllConnections(1001, "Server shutting down");
      } catch (e) {
        logError("Failed to close WebSocket clients during shutdown:", e);
      }

      // 3. Unload llama-server with a bounded timeout, falling back to sync kill.
      let unloadTimer: ReturnType<typeof setTimeout> | undefined;
      try {
        const outcome = await Promise.race([
          unloadModel().then(() => "unloaded" as const),
          new Promise<"timeout">((resolve) => {
            unloadTimer = setTimeout(() => resolve("timeout"), unloadTimeoutMs);
          }),
        ]);
        if (outcome === "timeout") {
          logWarn(
            `unloadModel timed out after ${unloadTimeoutMs}ms during shutdown; force-killing active llama-server.`,
          );
          killActiveModelProcessSync();
        }
      } catch (e) {
        logError("Failed to unload model during shutdown:", e);
        try {
          killActiveModelProcessSync();
        } catch (killErr) {
          logError("Failed to force-kill llama-server after unload error:", killErr);
        }
      } finally {
        if (unloadTimer !== undefined) clearTimeout(unloadTimer);
      }

      // 4. Close SQLite last, after HTTP and llama-server are both stopped.
      try {
        resetDb();
      } catch (e) {
        logError("Failed to close database during shutdown:", e);
      }

      detachListeners();
      process.exit(0);
    })();
  };

  /**
   * Removes OS signal and stdin listeners registered for this server instance.
   *
   * @returns No return value.
   */
  const detachListeners = () => {
    process.off("SIGINT", cleanup);
    process.off("SIGTERM", cleanup);
    process.off("SIGHUP", cleanup);
    if (process.platform === "win32") {
      process.off("SIGBREAK", cleanup);
    }
    process.stdin.off("end", forceExit);
    process.stdin.off("close", forceExit);
    if (activeLifecycleTeardown === teardownAll) {
      activeLifecycleTeardown = null;
    }
  };

  const teardownAll = () => {
    clearCleanupTimer();
    detachListeners();
  };
  activeLifecycleTeardown = teardownAll;

  process.on("SIGINT", cleanup);
  process.on("SIGTERM", cleanup);
  process.on("SIGHUP", cleanup);
  if (process.platform === "win32") {
    process.on("SIGBREAK", cleanup);
  }

  if (import.meta.main) {
    installWindowsConsoleCloseHandler(forceExit);
    if (process.platform === "win32" && process.stdin.isTTY) {
      process.stdin.resume();
      process.stdin.on("end", forceExit);
      process.stdin.on("close", forceExit);
    }
  }

  // Run one coordinated scan + metadata population + transactional preset seeding
  // after binding the HTTP port so early `/api/models` requests coalesce onto it.
  let scannedModels: ModelEntry[] = [];
  try {
    scannedModels = await modelCoordinator.refreshModels(settings.modelsPath, {
      withSideEffects: true,
      emitBroadcast: false,
    });
  } catch (e) {
    logError("Model directory scan failed:", e);
  }

  // Autoload last model if enabled
  if (settings.autoloadLastModel && settings.lastLoadConfig && settings.llamaServerPath) {
    try {
      const autoloadConfig = { ...settings.lastLoadConfig };
      const selectedModel = scannedModels.find(
        (model) => model.primaryPath === settings.lastLoadConfig?.modelPath,
      );
      if (selectedModel?.mmProjPath) {
        autoloadConfig.mmProjPath = selectedModel.mmProjPath;
      }
      const resolvedDraftPath = resolveSpecDraftModelPath(
        autoloadConfig.specType,
        autoloadConfig.specDraftModelPath,
        selectedModel?.draftModelPath,
        selectedModel?.draftSpecType,
      );
      if (resolvedDraftPath) {
        autoloadConfig.specDraftModelPath = resolvedDraftPath;
      } else if (autoloadConfig.specType === "off") {
        delete autoloadConfig.specDraftModelPath;
      }

      logInfo(`Autoloading last model: ${autoloadConfig.modelPath}`);
      await loadModel(
        autoloadConfig,
        settings.llamaServerPath,
        settings.llamaPortRangeMin,
        settings.llamaPortRangeMax,
        settings.lastLoadThinkingTagOverride,
        settings.logLevel,
      );
      logInfo("Autoload completed successfully.");
    } catch (err) {
      logError(
        "Autoload failed. The model server could not be started.",
        err instanceof Error ? err.message : String(err),
      );
    }
  }

  // Defer startup orphan attachment cleanup until after model scanning and autoload complete
  // so boot disk I/O does not contend with GGUF header parsing or model loading.
  void scheduleCleanup();

  return server;
}

if (import.meta.main) {
  startServer().catch((err) => {
    logError("Server startup failed:", err);
    // Always print fatal startup failures. Application logLevel can be "off",
    // which would otherwise make `npm run start` look like an instant no-output exit.
    const message = err instanceof Error ? err.message : String(err);
    console.error(`Server startup failed: ${message}`);
    process.exit(1);
  });
}
