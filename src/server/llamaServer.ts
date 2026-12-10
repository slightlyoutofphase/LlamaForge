/**
 * @packageDocumentation
 * Llama server lifecycle management — spawn, unload, and switch model processes.
 */

import fsSync from "node:fs";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { type Subprocess, spawn } from "bun";
import {
  ensureGemma4GenerationOpensThought,
  isGemma4EdgeModel,
  stripGemma4EmptyThoughtPrefill,
} from "../shared/gemma4ChatTemplate";
import {
  buildLlamaServerArgs,
  needsPostBootLoraScaleApply,
  resolveEnabledLoraAdapters,
} from "../shared/llamaArgs";
import { modelPathsMatch } from "../shared/templateCapabilities";
import { isGemma4Architecture } from "../shared/thinkingTags";
import type {
  AppSettings,
  LlamaServerStatus,
  LoraAdapterConfig,
  ModelLoadConfig,
  RuntimeLoraAdapter,
  ThinkingTagConfig,
} from "../shared/types";

export { needsPostBootLoraScaleApply, resolveEnabledLoraAdapters };
import { parseGgufMetadata } from "./ggufReader";
import { invalidateHardwareCache } from "./hardwareProbe";
import { logDebug, logError, logInfo, logWarn, shouldEmitLog } from "./logger";
import {
  formatLoadStageDetail,
  type ModelLoadProgressSnapshot,
  type StageByteWeights,
  watchModelLoadProgress,
} from "./modelLoadProgress";
import { resetTokenCountCache } from "./overflow";
import { flushPendingSlotCacheSave, getSlotCacheDir, resetActiveSlotState } from "./slotCache";
import { attachChildProcessToParentLifetime } from "./windowsLifetime";
import { cachedGgufMetadata } from "./persistence/chatRepo";
import { getAppDataDir } from "./persistence/db";
import { findFreePort } from "./utils/network";
import { broadcastLoadProgress, broadcastLog, broadcastStatus } from "./wsHub";

let proc: Subprocess<"ignore", "pipe", "pipe"> | null = null;
/** PID of the spawned llama-server, kept until the process tree is confirmed dead. */
let activeServerPid: number | null = null;
let activePort: number | null = null;
let currentConfig: ModelLoadConfig | null = null;
let currentThinkingTagOverride: ThinkingTagConfig | undefined;
let activeTempJinjaPath: string | undefined;
let currentStatus: LlamaServerStatus = "idle";
let currentLoadProgress: ModelLoadProgressSnapshot | null = null;
let loadingLock = false;
/** Active model-load promise so unload/switch can wait for an interrupted load to release the lock. */
let loadPromise: Promise<number> | null = null;
/** Set when unload is requested while a model load is still waiting to become ready. */
let loadCancelRequested = false;

/**
 * Thrown when the user unloads llama-server before the in-flight load becomes ready.
 */
export class LoadCancelledError extends Error {
  /**
   * Creates the cancellation error returned to the load request.
   */
  constructor() {
    super("Model load was cancelled.");
    this.name = "LoadCancelledError";
  }
}
let unloadPromise: Promise<void> | null = null;
// M2 fix: ring buffer for boot logs to prevent O(n) shift operations during long loads
const BOOT_LOG_CAPACITY = 1000;
let bootLogBuffer: string[] = [];
let bootLogWriteIndex = 0;
/** Lines ever appended since the last clear. Not capped, so a full ring buffer still counts as progress. */
let bootLogTotal = 0;
/** A load is not treated as stalled until it has been running longer than this. */
const LOAD_START_GRACE_MS = 60_000;

/**
 * Inputs for {@link isLoadStalled}.
 */
export interface LoadStallInput {
  /** Current time in milliseconds. */
  now: number;
  /** Time when the readiness poll started, in milliseconds. */
  startedAt: number;
  /** Time of the latest boot-log line, in milliseconds. */
  lastProgressAt: number;
  /** How long a load may stay quiet after the start grace before it is failed. */
  quietFailMs: number;
}

/**
 * Reports whether a model load should be aborted because boot logs stopped moving.
 *
 * The first minute is always treated as healthy so a slow start is not failed
 * immediately. After that, the load is stalled only once it has been quiet for
 * longer than `quietFailMs`. An elapsed time that lands exactly on either
 * boundary is still healthy.
 *
 * @param input - Clock readings for the load being polled.
 * @returns `true` when the load has gone quiet long enough to fail.
 */
export function isLoadStalled(input: LoadStallInput): boolean {
  if (input.now - input.startedAt <= LOAD_START_GRACE_MS) {
    return false;
  }
  return input.now - input.lastProgressAt > input.quietFailMs;
}

/**
 * Appends a line to the in-memory boot log ring buffer.
 *
 * The visible buffer stays capped, but {@link getBootLogTotal} keeps increasing
 * so a long healthy load is not mistaken for a stall.
 *
 * @param line - Log line emitted while llama-server is starting.
 * @returns No return value.
 */
export function pushBootLog(line: string): void {
  if (bootLogBuffer.length < BOOT_LOG_CAPACITY) {
    bootLogBuffer.push(line);
  } else {
    bootLogBuffer[bootLogWriteIndex] = line;
  }
  bootLogWriteIndex = (bootLogWriteIndex + 1) % BOOT_LOG_CAPACITY;
  bootLogTotal += 1;
}

/**
 * Returns how many boot-log lines have been recorded since the last clear.
 *
 * Unlike {@link getBootLogs}, this count is not limited by the ring buffer.
 *
 * @returns Monotonic line count for the current load.
 */
export function getBootLogTotal(): number {
  return bootLogTotal;
}

/**
 * Returns the current boot log buffer in chronological order.
 *
 * @returns Boot log lines ordered from oldest to newest.
 */
export function getBootLogs(): string[] {
  if (bootLogBuffer.length < BOOT_LOG_CAPACITY) {
    return bootLogBuffer.slice();
  }
  // Ring buffer is full: read from writeIndex (oldest) to end, then start to writeIndex
  return [...bootLogBuffer.slice(bootLogWriteIndex), ...bootLogBuffer.slice(0, bootLogWriteIndex)];
}

/**
 * Clears the buffered boot logs captured during model startup.
 *
 * @returns No return value.
 */
export function clearBootLogs(): void {
  bootLogBuffer = [];
  bootLogWriteIndex = 0;
  bootLogTotal = 0;
}

type ActiveReader = {
  read: () => Promise<{ done: boolean; value?: Uint8Array | undefined }>;
  cancel: () => Promise<void> | void;
};

// S9 fix: track active stream readers for cancellation on unload
const activeReaders = new Set<ActiveReader>();

/**
 * Resets the currently loaded model state back to the idle server baseline.
 *
 * @returns Snapshot of the configuration that was active before the reset.
 */
function resetLoadedModelState(): ModelLoadConfig | null {
  const configSnapshot = currentConfig;
  proc = null;
  activePort = null;
  currentConfig = null;
  currentThinkingTagOverride = undefined;
  resetActiveSlotState();
  setStatus("idle");
  return configSnapshot;
}

/**
 * Cancels any active stdout and stderr readers attached to the llama-server process.
 *
 * @returns No return value.
 */
function cancelActiveLogReaders(): void {
  for (const reader of activeReaders) {
    try {
      reader.cancel();
    } catch (_e) {
      // Ignore — reader may already be closed
    }
  }
  activeReaders.clear();
}

/**
 * Synchronously terminates a llama-server PID and its child processes.
 * Used exclusively by the synchronous process-exit hook where async I/O cannot run.
 *
 * @param pid - OS process id of the spawned llama-server, or `null` when unknown.
 * @param force - When true, use SIGKILL / `taskkill /F`.
 * @returns No return value.
 */
function killProcessTreeSync(pid: number | null, force: boolean): void {
  if (pid === null) {
    return;
  }
  if (process.platform === "win32") {
    const cmd = force
      ? ["taskkill", "/PID", String(pid), "/T", "/F"]
      : ["taskkill", "/PID", String(pid), "/T"];
    Bun.spawnSync({
      cmd,
      stdout: "ignore",
      stderr: "ignore",
      windowsHide: true,
    });
    return;
  }
  const signal = force ? "SIGKILL" : "SIGTERM";
  try {
    // Signal the process group first when llama-server owns its own group on POSIX.
    process.kill(-pid, signal);
    return;
  } catch {
    // Fall back to signaling the PID directly when it is not a process-group leader.
  }
  try {
    process.kill(pid, signal);
  } catch {
    // Process already exited.
  }
}

/**
 * Asynchronously terminates a llama-server PID and its child processes without
 * blocking the Bun event loop on Windows `taskkill`.
 *
 * @param pid - OS process id of the spawned llama-server, or `null` when unknown.
 * @param force - When true, use SIGKILL / `taskkill /F`.
 * @returns Promise resolving once the kill command has been delivered.
 */
async function killProcessTreeAsync(pid: number | null, force: boolean): Promise<void> {
  if (pid === null) {
    return;
  }
  if (process.platform === "win32") {
    const cmd = force
      ? ["taskkill", "/PID", String(pid), "/T", "/F"]
      : ["taskkill", "/PID", String(pid), "/T"];
    try {
      const killer = spawn({
        cmd,
        stdout: "ignore",
        stderr: "ignore",
        windowsHide: true,
      });
      await waitForProcessExit(killer, 2000);
    } catch {
      // Fall back to synchronous spawn only if async spawn itself failed.
      killProcessTreeSync(pid, force);
    }
    return;
  }
  killProcessTreeSync(pid, force);
}

/**
 * Awaits a subprocess `exited` promise bounded by `timeoutMs`, cleaning up the
 * timer immediately when the process exits early instead of polling on an interval.
 *
 * @param target - Subprocess whose exit should be awaited.
 * @param timeoutMs - Maximum milliseconds to wait.
 * @returns Promise resolving when the process exits or the timeout elapses.
 */
async function waitForProcessExit(
  target: Pick<Subprocess, "exitCode" | "exited">,
  timeoutMs: number,
): Promise<void> {
  if (target.exitCode !== null) return;
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    await Promise.race([
      target.exited.catch(() => {}),
      new Promise<void>((resolve) => {
        timer = setTimeout(resolve, timeoutMs);
      }),
    ]);
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
}

/**
 * Synchronously kills any still-tracked llama-server process tree and unlinks
 * any temporary chat-template file written for that process.
 * Used from process-exit hooks where async unload cannot run.
 *
 * @returns No return value.
 */
function killSpawnedServerSync(): void {
  const tempPath = activeTempJinjaPath;
  activeTempJinjaPath = undefined;
  if (tempPath) {
    try {
      fsSync.unlinkSync(tempPath);
    } catch {
      // Temp file may already be gone.
    }
  }
  if (activeServerPid === null) {
    return;
  }
  killProcessTreeSync(activeServerPid, true);
  activeServerPid = null;
}

/**
 * Synchronously kills the tracked llama-server process tree.
 *
 * Console-close and `exit` hooks cannot wait on the async unload path.
 *
 * @returns No return value.
 */
export function killActiveModelProcessSync(): void {
  killSpawnedServerSync();
}

let exitHooksInstalled = false;

/**
 * Registers process-exit hooks so a crashed or interrupted test run cannot leave
 * llama-server.exe (or its children) listening on a local port.
 *
 * @returns No return value.
 */
function installProcessExitHooks(): void {
  if (exitHooksInstalled) {
    return;
  }
  exitHooksInstalled = true;
  process.on("exit", () => {
    killSpawnedServerSync();
  });
}

installProcessExitHooks();

/**
 * Retrieves the raw Bun subprocess instance.
 *
 * @returns The current {@link Subprocess} or null if no model is loaded.
 */
export function getProc() {
  return proc;
}

/**
 * Returns the OS PID of the active llama-server process.
 *
 * Prefers the live Bun subprocess PID and falls back to the PID retained until
 * the process tree is confirmed dead, so memory sampling still works if the
 * Subprocess handle has already been cleared.
 *
 * @returns llama-server PID, or `null` when no model process is tracked.
 */
export function getActiveServerPid(): number | null {
  return proc?.pid ?? activeServerPid;
}

/**
 * Returns the most recent llama-server log lines captured from stdout/stderr.
 * Useful when an inference request drops the transport before an HTTP response is produced.
 *
 * @param limit - Maximum number of log lines to return.
 * @returns Recent server log lines ordered from oldest to newest.
 */
export function getRecentServerLogs(limit: number = 20): string[] {
  const normalizedLimit = Number.isFinite(limit) ? Math.max(0, Math.floor(limit)) : 20;
  if (normalizedLimit === 0) {
    return [];
  }
  return getBootLogs().slice(-normalizedLimit);
}

/**
 * Updates the internal server status and broadcasts it to all connected clients.
 *
 * @param status - The new status to set.
 * @returns No return value.
 */
function setStatus(status: LlamaServerStatus): void {
  currentStatus = status;
  if (status !== "loading") {
    currentLoadProgress = null;
  }
  broadcastStatus(status);
}

/**
 * Publishes an updated model-load progress snapshot and broadcasts it over WebSocket.
 *
 * @param snapshot - Normalized loading stage and percentage.
 * @returns No return value.
 */
function publishLoadProgress(snapshot: ModelLoadProgressSnapshot): void {
  currentLoadProgress = snapshot;
  broadcastLoadProgress(snapshot.progress, snapshot.stage, snapshot.detail);
}

/**
 * Collects on-disk byte sizes for the text model and optional projector/draft sidecars
 * so multi-stage progress bars weight each stage proportionally to bytes loaded.
 *
 * @param config - Active model load configuration.
 * @returns Stage byte weights for any files whose sizes can be read.
 */
function collectStageByteWeights(config: ModelLoadConfig): StageByteWeights {
  const weights: StageByteWeights = {};
  const recordSize = (stage: string, filePath: string | undefined): void => {
    if (!filePath) return;
    try {
      const size = Bun.file(filePath).size;
      if (Number.isFinite(size) && size > 0) {
        weights[stage] = size;
      }
    } catch {
      // Missing or inaccessible path falls back to default stage weights.
    }
  };
  recordSize("text_model", config.modelPath);
  recordSize("mmproj_model", config.mmProjPath);
  recordSize("spec_model", config.specDraftModelPath);
  return weights;
}

/**
 * Retrieves the current status, port, and configuration of the model server.
 *
 * @returns An object containing the current status string, active port, and current model configuration.
 */
export function getServerStatus() {
  return {
    status: currentStatus,
    port: activePort,
    config: currentConfig,
    ...(currentLoadProgress ? { loadProgress: currentLoadProgress } : {}),
  };
}

/**
 * Returns the thinking tag override associated with the currently loaded model preset.
 *
 * @returns The active thinking tag override, if one was supplied at model load time.
 */
export function getActiveThinkingTagOverride(): ThinkingTagConfig | undefined {
  return currentThinkingTagOverride;
}

/**
 * Parses a llama-server `/lora-adapters` JSON array defensively.
 *
 * @param payload - Raw parsed JSON payload from llama-server.
 * @returns Normalized runtime adapter entries.
 */
function parseRuntimeLoraAdapters(payload: unknown): RuntimeLoraAdapter[] {
  if (!Array.isArray(payload)) return [];
  const parsed: RuntimeLoraAdapter[] = [];
  for (const item of payload) {
    if (typeof item !== "object" || item === null) continue;
    const rec = item as Record<string, unknown>;
    if (
      typeof rec["id"] === "number" &&
      Number.isFinite(rec["id"]) &&
      typeof rec["path"] === "string" &&
      typeof rec["scale"] === "number" &&
      Number.isFinite(rec["scale"])
    ) {
      parsed.push({
        id: Math.trunc(rec["id"]),
        path: rec["path"],
        scale: rec["scale"],
      });
    }
  }
  return parsed;
}

/**
 * Applies configured LoRA scales to a freshly booted llama-server instance via
 * `GET /lora-adapters` followed by `POST /lora-adapters`.
 *
 * @param port - Localhost port where llama-server is listening.
 * @param adapters - Enabled LoRA adapters in spawn order.
 * @returns No return value.
 * @throws {Error} When llama-server fails to report or apply the configured adapters.
 */
export async function applyLoadedLoraScales(
  port: number,
  adapters: readonly LoraAdapterConfig[],
): Promise<void> {
  if (adapters.length === 0) return;

  const baseUrl = `http://127.0.0.1:${port}/lora-adapters`;
  const listRes = await fetch(baseUrl, { signal: AbortSignal.timeout(10_000) });
  if (!listRes.ok) {
    const detail = await listRes.text().catch(() => "");
    throw new Error(
      `Failed to query loaded LoRA adapters from llama-server (HTTP ${listRes.status})${detail ? `: ${detail}` : ""}`,
    );
  }
  const loaded = parseRuntimeLoraAdapters(await listRes.json());
  if (loaded.length === 0) {
    throw new Error("llama-server reported no loaded LoRA adapters after --lora startup.");
  }

  const updates = loaded.map((runtimeAdapter, idx) => {
    const matched =
      adapters.find((cfg) => modelPathsMatch(cfg.path, runtimeAdapter.path)) ??
      adapters[runtimeAdapter.id] ??
      adapters[idx];
    return {
      id: runtimeAdapter.id,
      scale: matched ? matched.scale : runtimeAdapter.scale,
    };
  });

  const applyRes = await fetch(baseUrl, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(updates),
    signal: AbortSignal.timeout(10_000),
  });
  if (!applyRes.ok) {
    const detail = await applyRes.text().catch(() => "");
    throw new Error(
      `Failed to apply LoRA adapter scales in llama-server (HTTP ${applyRes.status})${detail ? `: ${detail}` : ""}`,
    );
  }
  logInfo("Applied LoRA adapter scales", { count: updates.length, updates });
}

/**
 * Fetches the active runtime LoRA adapter list from the currently running llama-server.
 *
 * @returns Loaded runtime adapters, or an empty array when no server is running.
 */
export async function getActiveLoraAdapters(): Promise<RuntimeLoraAdapter[]> {
  if (currentStatus !== "running" || activePort === null) {
    return [];
  }
  const res = await fetch(`http://127.0.0.1:${activePort}/lora-adapters`, {
    signal: AbortSignal.timeout(10_000),
  });
  if (!res.ok) {
    const detail = await res.text().catch(() => "");
    throw new Error(
      `Failed to read active LoRA adapters (HTTP ${res.status})${detail ? `: ${detail}` : ""}`,
    );
  }
  return parseRuntimeLoraAdapters(await res.json());
}

/**
 * Updates active LoRA adapter scales live on the running llama-server via `POST /lora-adapters`.
 *
 * @param updates - Array of `{ id, scale }` pairs to apply globally on the active server.
 * @returns Updated runtime LoRA adapter state reported by llama-server.
 * @throws {Error} When no model server is running or llama-server rejects the update.
 */
export async function setActiveLoraAdapters(
  updates: ReadonlyArray<{ id: number; scale: number }>,
): Promise<RuntimeLoraAdapter[]> {
  if (currentStatus !== "running" || activePort === null) {
    throw new Error("No running model server to apply LoRA scales.");
  }
  const payload = updates.map((entry) => ({
    id: Math.trunc(entry.id),
    scale: entry.scale,
  }));
  const res = await fetch(`http://127.0.0.1:${activePort}/lora-adapters`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal: AbortSignal.timeout(10_000),
  });
  if (!res.ok) {
    const detail = await res.text().catch(() => "");
    throw new Error(
      `Failed to update LoRA adapter scales (HTTP ${res.status})${detail ? `: ${detail}` : ""}`,
    );
  }
  const latest = await getActiveLoraAdapters();
  if (currentConfig?.loraAdapters) {
    currentConfig = {
      ...currentConfig,
      loraAdapters: currentConfig.loraAdapters.map((adapter) => {
        const match = latest.find((item) => modelPathsMatch(item.path, adapter.path));
        return match ? { ...adapter, scale: match.scale } : adapter;
      }),
    };
  }
  resetActiveSlotState();
  return latest;
}

/**
 * Builds the CLI argument array for llama-server from a ModelLoadConfig.
 * Delegates to {@link buildLlamaServerArgs} and anchors `--media-path` to
 * `.llamaforge/attachments` so llama-server cannot read sibling files via `file://`.
 *
 * @param config - The load configuration.
 * @param port - The port to bind to.
 * @param architecture - GGUF architecture used to apply the Gemma 4 ubatch floor.
 * @returns Ordered array of CLI arguments.
 * @example
 * ```typescript
 * const args = buildArgs({ modelPath: "/path/to/model", contextSize: 2048 }, 8080);
 * ```
 */
export function buildArgs(
  config: ModelLoadConfig,
  port: number,
  architecture?: string,
  appLogLevel?: AppSettings["logLevel"],
): readonly string[] {
  const appRoot = getAppDataDir();
  return buildLlamaServerArgs(config, {
    port,
    architecture,
    mediaPath: path.join(appRoot, "attachments"),
    slotSavePath: config.slotCacheEnabled === true ? getSlotCacheDir() : undefined,
    appLogLevel,
  });
}

/**
 * Reads architecture, chat template, and edge-model flags from the SQLite GGUF
 * cache when fresh, falling back to a single GGUF header parse on cache miss.
 *
 * @param modelPath - Absolute path to the model being spawned.
 * @returns Header fields, or `undefined` when the file cannot be parsed.
 */
async function readModelHeader(modelPath: string): Promise<
  | {
      architecture: string | undefined;
      chatTemplate: string | null;
      isGemma4Edge: boolean;
    }
  | undefined
> {
  try {
    try {
      const stat = await Bun.file(modelPath).stat();
      const cached = await cachedGgufMetadata(modelPath, stat.mtimeMs);
      if (
        cached &&
        (cached.architecture.toLowerCase() !== "gemma4" ||
          cached.perLayerInputEmbeddingLength !== undefined ||
          cached.sharedKvLayers !== undefined ||
          cached.tensorBreakdown !== undefined)
      ) {
        return {
          architecture: cached.architecture,
          chatTemplate: cached.chatTemplate ?? null,
          isGemma4Edge: isGemma4EdgeModel(cached),
        };
      }
    } catch {
      // File may be synthetic in tests or DB uninitialized — fall through to direct parse.
    }
    const metadata = await parseGgufMetadata(modelPath);
    return {
      architecture: metadata.architecture,
      chatTemplate: metadata.chatTemplate ?? null,
      isGemma4Edge: isGemma4EdgeModel(metadata),
    };
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : String(err);
    logDebug("Could not read GGUF architecture before spawn", { modelPath, message });
    return undefined;
  }
}

/**
 * Resolves the Jinja body written to `--chat-template-file` for this spawn.
 *
 * Load-preset overrides win. Gemma 4 also reads the GGUF template when no
 * override is set so {@link ensureGemma4GenerationOpensThought} can open a
 * thought channel on follow-up turns. For Gemma 4 E2B/E4B edge checkpoints
 * (`stripEmptyThoughtPrefill: true`), any mismatched non-thinking
 * `<|channel>thought\n<channel|>` prefill (from a pasted 12B/26B/31B template)
 * is stripped so disabling thinking does not leak chain-of-thought into the
 * visible reply. Pass `ggufChatTemplate` from a parse that already happened so
 * the file is not read again. `null` means that parse found no template. Omit
 * the argument to read the GGUF here.
 *
 * @param config - Load configuration for this spawn.
 * @param architecture - GGUF `general.architecture`, when readable.
 * @param ggufChatTemplate - Template from an earlier parse, or `null` when that parse had none.
 * @param stripEmptyThoughtPrefill - Whether the model is a Gemma 4 E2B/E4B edge checkpoint.
 * @returns Template source to write, or `undefined` to use llama-server's GGUF default.
 */
export async function resolveChatTemplateForSpawn(
  config: ModelLoadConfig,
  architecture?: string,
  ggufChatTemplate?: string | null,
  stripEmptyThoughtPrefill?: boolean,
): Promise<string | undefined> {
  let template = config.chatTemplateContent;
  let shouldStripEmptyThought = stripEmptyThoughtPrefill;
  if (template === undefined && isGemma4Architecture(architecture)) {
    if (typeof ggufChatTemplate === "string") {
      template = ggufChatTemplate;
    } else if (ggufChatTemplate === null) {
      template = undefined;
    } else {
      try {
        const metadata = await parseGgufMetadata(config.modelPath);
        template = metadata.chatTemplate;
        if (shouldStripEmptyThought === undefined) {
          shouldStripEmptyThought = isGemma4EdgeModel(metadata);
        }
      } catch (err: unknown) {
        const message = err instanceof Error ? err.message : String(err);
        logWarn("Could not read Gemma 4 GGUF chat template for follow-up thinking patch", {
          modelPath: config.modelPath,
          message,
        });
      }
    }
  }
  if (template === undefined) return undefined;
  if (isGemma4Architecture(architecture)) {
    const strip = Boolean(shouldStripEmptyThought);
    const normalized = strip ? stripGemma4EmptyThoughtPrefill(template) : template;
    if (strip && normalized !== template) {
      logInfo("Stripped non-thinking empty thought prefill for Gemma 4 edge checkpoint", {
        modelPath: config.modelPath,
      });
    }
    return ensureGemma4GenerationOpensThought(normalized);
  }
  return template;
}

/**
 * Validates that the configured llama-server binary exists and is executable.
 *
 * @param absolutePath - Absolute path to the llama-server executable.
 * @returns A promise that resolves when the binary passes validation.
 * @throws {Error} If the target path is missing, not a file, or not executable.
 */
async function validateBinary(absolutePath: string): Promise<void> {
  logDebug("Validating binary", { path: absolutePath });
  try {
    const stats = await fs.stat(absolutePath);
    if (!stats.isFile()) {
      throw new Error(`llama-server binary path is not a file: ${absolutePath}`);
    }
    if (process.platform !== "win32" && (stats.mode & 0o111) === 0) {
      throw new Error(`llama-server binary is not executable: ${absolutePath}`);
    }
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : String(err);
    logError("Binary validation failed", { message });
    throw new Error(`Cannot validate llama-server binary: ${message}`);
  }
}

/**
 * Loads a model by spawning `llama-server` and waiting for the service to become healthy.
 *
 * @param config - Full model load configuration including CLI flags and options.
 * @param llamaServerBin - Absolute path to the `llama-server` executable.
 * @param minPort - Minimum port to consider when selecting a free server port.
 * @param maxPort - Maximum port to consider when selecting a free server port.
 * @param thinkingTagOverride - Optional thinking-tag override associated with the selected load preset.
 * @returns The port number where the newly spawned server is listening.
 * @throws {Error} If the server binary cannot be validated, if the model fails to load,
 *         or if the process exits or stops making progress before it is healthy.
 * @throws {LoadCancelledError} If unload is requested while this load is still waiting to become ready.
 */
export function loadModel(
  config: ModelLoadConfig,
  llamaServerBin: string,
  minPort: number,
  maxPort: number,
  thinkingTagOverride?: ThinkingTagConfig,
  appLogLevel?: AppSettings["logLevel"],
): Promise<number> {
  if (!Number.isInteger(minPort) || !Number.isInteger(maxPort) || minPort <= 0 || maxPort <= 0) {
    return Promise.reject(
      new Error("Configured llama-server port range must use positive integer values."),
    );
  }
  if (minPort > maxPort) {
    return Promise.reject(
      new Error("Configured llama-server port range is invalid: minimum exceeds maximum."),
    );
  }

  if (loadingLock) {
    return Promise.reject(new Error("Model loading in progress. Please wait."));
  }
  loadCancelRequested = false;
  loadingLock = true;
  clearBootLogs();

  const runLoad = async (): Promise<number> => {
    let tempJinjaPath: string | undefined;
    try {
      if (unloadPromise) {
        await unloadPromise;
      }
      if (loadCancelRequested) {
        throw new LoadCancelledError();
      }

      logInfo("Hardware initialization", {
        arch: os.arch(),
        platform: os.platform(),
        cpus: os.cpus().length,
        totalMem: os.totalmem(),
      });
      await validateBinary(llamaServerBin);
      if (loadCancelRequested) {
        throw new LoadCancelledError();
      }

      if (proc) {
        await stopCurrentServerProcess();
      }
      if (loadCancelRequested) {
        throw new LoadCancelledError();
      }

      setStatus("loading");
      publishLoadProgress({
        progress: null,
        stage: "starting",
        detail: formatLoadStageDetail("starting"),
      });
      logInfo("Starting model load sequence", {
        model: config.modelPath,
        contextSize: config.contextSize,
      });

      const persistedConfig: ModelLoadConfig = { ...config };
      const stageBytes = collectStageByteWeights(persistedConfig);

      currentConfig = persistedConfig;
      currentThinkingTagOverride = thinkingTagOverride;
      const header = await readModelHeader(persistedConfig.modelPath);
      if (loadCancelRequested) {
        throw new LoadCancelledError();
      }
      const architecture = header?.architecture;
      const templateToLoad = await resolveChatTemplateForSpawn(
        persistedConfig,
        architecture,
        header ? header.chatTemplate : undefined,
        header?.isGemma4Edge,
      );
      if (loadCancelRequested) {
        throw new LoadCancelledError();
      }
      if (templateToLoad !== undefined) {
        tempJinjaPath = path.join(os.tmpdir(), `llamaforge-chat-template-${Date.now()}.jinja`);
        await Bun.write(tempJinjaPath, templateToLoad);
      }
      if (loadCancelRequested) {
        throw new LoadCancelledError();
      }

      // llama-server validates that --media-path and --slot-save-path exist as directories at startup.
      await fs.mkdir(path.join(getAppDataDir(), "attachments"), { recursive: true });
      if (persistedConfig.slotCacheEnabled === true) {
        await fs.mkdir(getSlotCacheDir(), { recursive: true });
      }
      if (loadCancelRequested) {
        throw new LoadCancelledError();
      }

      const MAX_PORT_BIND_ATTEMPTS = 3;
      let searchMinPort = minPort;
      let boundPort = 0;
      let targetProc: Subprocess<"ignore", "pipe", "pipe"> | null = null;

      for (let attempt = 0; attempt < MAX_PORT_BIND_ATTEMPTS; attempt++) {
        const port = await findFreePort(searchMinPort, maxPort);
        logDebug("Selected free port", port);
        if (loadCancelRequested) {
          throw new LoadCancelledError();
        }

        const args = [...buildArgs(persistedConfig, port, architecture, appLogLevel)];
        if (tempJinjaPath) {
          args.push("--chat-template-file", tempJinjaPath);
        }
        activeTempJinjaPath = tempJinjaPath;
        currentConfig = persistedConfig;
        currentThinkingTagOverride = thinkingTagOverride;
        logInfo("Spawning llama-server", { command: llamaServerBin });

        const fullCmd = [llamaServerBin, ...args];
        logInfo("Executing llama-server", { command: fullCmd.join(" ") });

        proc = spawn({
          cmd: fullCmd,
          stdout: "pipe",
          stderr: "pipe",
          stdin: "ignore",
          // On POSIX, spawn in its own process group so kill(-pid) also terminates
          // child processes (e.g. mtmd/ffmpeg helpers).
          ...(process.platform !== "win32" ? { detached: true } : {}),
        });
        targetProc = proc;
        const spawnedProc = targetProc;
        void spawnedProc.exited.then((exitCode) => {
          void handleUnexpectedServerExit(spawnedProc, exitCode);
        });
        activeServerPid = spawnedProc.pid ?? null;
        if (activeServerPid !== null) {
          attachChildProcessToParentLifetime(activeServerPid);
        }

        activePort = port;

        consumeLogs(spawnedProc.stderr, "server");
        consumeLogs(spawnedProc.stdout, "server");

        const isReady = await waitForHealthCheck(spawnedProc, port, {
          stageBytes,
          useMmap: !persistedConfig.noMmap,
        });
        if (
          isReady &&
          !loadCancelRequested &&
          proc === spawnedProc &&
          spawnedProc.exitCode === null
        ) {
          boundPort = port;
          break;
        }

        const lastError = getBootLogs().slice(-10).join("\n");
        const cancelled = loadCancelRequested;
        if (cancelled) {
          loadCancelRequested = false;
          await stopCurrentServerProcess();
          throw new LoadCancelledError();
        }

        const isPortConflict =
          spawnedProc.exitCode !== null &&
          /eaddrinuse|address already in use|could not bind|failed to bind|only one usage of each socket address/i.test(
            lastError,
          );
        if (isPortConflict && attempt + 1 < MAX_PORT_BIND_ATTEMPTS && port < maxPort) {
          logWarn(`llama-server failed to bind port ${port} (EADDRINUSE); retrying next free port`);
          // Preserve tempJinjaPath across retry by clearing activeTempJinjaPath temporarily.
          activeTempJinjaPath = undefined;
          await stopCurrentServerProcess();
          clearBootLogs();
          setStatus("loading");
          publishLoadProgress({
            progress: null,
            stage: "starting",
            detail: formatLoadStageDetail("starting"),
          });
          searchMinPort = port + 1;
          continue;
        }

        await stopCurrentServerProcess();
        logError("Server failed to reach ready state");
        throw new Error(`llama-server failed to become ready. Last logs:\n${lastError}`);
      }

      if (boundPort <= 0 || !targetProc) {
        throw new Error("llama-server failed to bind a free port.");
      }

      const enabledLoras = resolveEnabledLoraAdapters(persistedConfig);
      if (needsPostBootLoraScaleApply(enabledLoras)) {
        await applyLoadedLoraScales(boundPort, enabledLoras);
        if (loadCancelRequested || proc !== targetProc || targetProc.exitCode !== null) {
          loadCancelRequested = false;
          if (proc === targetProc) {
            await stopCurrentServerProcess();
          }
          throw new LoadCancelledError();
        }
      }

      resetTokenCountCache();
      resetActiveSlotState();
      invalidateHardwareCache();
      setStatus("running");
      logInfo("Model server running", { port: boundPort, model: config.modelPath });

      try {
        const { saveSettings } = await import("./persistence/settingsRepo");
        await saveSettings({
          lastLoadConfig: persistedConfig,
          ...(thinkingTagOverride ? { lastLoadThinkingTagOverride: thinkingTagOverride } : {}),
        });
      } catch (persistErr: unknown) {
        logWarn(
          "Failed to persist last load configuration after model became ready:",
          persistErr instanceof Error ? persistErr.message : String(persistErr),
        );
      }

      if (loadCancelRequested || proc !== targetProc || targetProc.exitCode !== null) {
        loadCancelRequested = false;
        if (proc === targetProc) {
          await stopCurrentServerProcess();
        }
        throw new LoadCancelledError();
      }

      return boundPort;
    } catch (err) {
      if (tempJinjaPath) {
        activeTempJinjaPath = undefined;
        try {
          await fs.unlink(tempJinjaPath);
        } catch {
          // Temp file may already be gone.
        }
      }
      if (currentStatus !== "running") {
        if (proc) {
          await stopCurrentServerProcess();
        } else {
          resetLoadedModelState();
        }
      }
      throw err;
    } finally {
      loadCancelRequested = false;
      loadingLock = false;
      loadPromise = null;
    }
  };

  loadPromise = runLoad();
  return loadPromise;
}

/**
 * Polls the llama-server health endpoint until the spawned process becomes ready.
 *
 * A cancel requested while the status is still `loading` makes this return
 * `false` so the load rejects instead of publishing a server that is about to stop.
 *
 * @param target - Process instance that should still own the active server state.
 * @param port - Port exposed by the candidate llama-server instance.
 * @returns `true` when the health endpoint responds successfully before timeout or cancel.
 */
async function waitForHealthCheck(
  target: Subprocess<"ignore", "pipe", "pipe">,
  port: number,
  progressOptions?: { stageBytes?: StageByteWeights; useMmap?: boolean },
): Promise<boolean> {
  // A large model on a slow disk can stay healthy-but-not-ready well past a minute.
  // Keep polling while the process is alive and its log or /models/sse stream is still
  // moving. A dead process fails immediately. A quiet process fails after a few minutes.
  // The ceiling stops a load that logs forever without ever opening the port.
  const READY_CEILING_MS = 10 * 60 * 1000;
  const QUIET_FAIL_MS = 3 * 60 * 1000;
  const startedAt = Date.now();
  let lastLogCount = bootLogTotal;
  let lastProgressAt = startedAt;
  let attempt = 0;

  const progressAbort = new AbortController();
  void watchModelLoadProgress({
    port,
    signal: progressAbort.signal,
    stageBytes: progressOptions?.stageBytes,
    useMmap: progressOptions?.useMmap,
    onSnapshot: (snapshot) => {
      if (loadCancelRequested || proc !== target || target.exitCode !== null) return;
      lastProgressAt = Date.now();
      publishLoadProgress(snapshot);
    },
  }).catch(() => {
    // /models/sse is best-effort; health polling remains the readiness source of truth.
  });

  try {
    while (Date.now() - startedAt < READY_CEILING_MS) {
      if (loadCancelRequested || proc !== target || target.exitCode !== null) {
        return false;
      }
      try {
        if (await probeHealthEndpoint(port)) {
          return !loadCancelRequested && proc === target && target.exitCode === null;
        }
      } catch {
        // Ignore network errors while booting
      }

      const now = Date.now();
      const logCount = bootLogTotal;
      if (logCount !== lastLogCount) {
        lastLogCount = logCount;
        lastProgressAt = now;
      } else if (isLoadStalled({ now, startedAt, lastProgressAt, quietFailMs: QUIET_FAIL_MS })) {
        logWarn("llama-server stopped reporting load progress before it became ready", { port });
        return false;
      }

      const delay = attempt < 50 ? 100 : attempt < 130 ? 250 : 500;
      attempt += 1;
      await new Promise((resolve) => setTimeout(resolve, delay));
    }

    logWarn("llama-server was still loading when the readiness ceiling elapsed", { port });
    return false;
  } finally {
    progressAbort.abort();
  }
}

/**
 * Reports whether an exited process is still the active llama-server.
 *
 * Unload and a newer spawn clear `proc` or return to `idle` before the old
 * process's exit promise resolves. Those exits must not reset a live server.
 *
 * @param target - Process whose exit is being handled.
 * @returns `true` when this exit still belongs to the loaded server.
 */
function unexpectedExitStillApplies(target: Subprocess<"ignore", "pipe", "pipe">): boolean {
  // While loadingLock is true, loadModel owns log readers, failure reporting, and retry/cleanup.
  return !loadingLock && proc === target && currentStatus !== "idle";
}

/**
 * Clears loaded-model state when llama-server exits on its own.
 *
 * Unload already nulls `proc` before the process dies, so this handler ignores
 * that exit. A crash after `loading` or `running` aborts generations and
 * broadcasts `idle`.
 *
 * @param target - Process that exited.
 * @param exitCode - Exit code reported by Bun.
 * @returns No return value.
 */
async function handleUnexpectedServerExit(
  target: Subprocess<"ignore", "pipe", "pipe">,
  exitCode: number,
): Promise<void> {
  if (!unexpectedExitStillApplies(target)) return;

  const recentLogs = getBootLogs().slice(-10).join("\n");
  logError("llama-server exited unexpectedly", { exitCode, recentLogs });

  if (!unexpectedExitStillApplies(target)) return;

  try {
    const { abortAllGenerations } = await import("./streamProxy");
    abortAllGenerations("unloaded");
  } catch (err) {
    logError("Failed to abort generations after llama-server exit:", err);
  }
  try {
    const { cancelPendingApprovals } = await import("./tools");
    cancelPendingApprovals(undefined, "unloaded");
  } catch (err) {
    logError("Failed to cancel tool approvals after llama-server exit:", err);
  }

  if (!unexpectedExitStillApplies(target)) return;

  activeServerPid = null;
  cancelActiveLogReaders();
  const tempPath = activeTempJinjaPath;
  activeTempJinjaPath = undefined;
  resetLoadedModelState();
  if (tempPath) {
    Bun.file(tempPath)
      .delete()
      .catch(() => {});
  }
}

/** Maximum response bytes buffered by a single TCP `/health` probe. */
const MAX_HEALTH_PROBE_BYTES = 4096;

/**
 * Performs a quiet HTTP health probe over a raw TCP socket so expected startup
 * connection refusals and 503 responses do not leak noisy console output and so
 * the probe cannot be intercepted by tests that replace `globalThis.fetch`.
 *
 * Resolves immediately once the HTTP status line (`\r\n`) arrives so keep-alive
 * servers never stall the probe until timeout.
 *
 * @param port - Localhost port exposed by the candidate llama-server process.
 * @returns `true` when the health endpoint responds with a 2xx status.
 */
export function probeHealthEndpoint(port: number): Promise<boolean> {
  return new Promise((resolve) => {
    let settled = false;
    let opened: { terminate: () => void } | null = null;
    let timeout: ReturnType<typeof setTimeout> | undefined;
    const decoder = new TextDecoder();
    const finish = (ok: boolean, socket?: { terminate: () => void } | null): void => {
      if (settled) {
        return;
      }
      settled = true;
      if (timeout !== undefined) {
        clearTimeout(timeout);
      }
      resolve(ok);
      try {
        (socket ?? opened)?.terminate();
      } catch {
        // Socket may already be closed.
      }
    };

    let received = "";
    const request = `GET /health HTTP/1.1\r\nHost: 127.0.0.1:${port}\r\nConnection: close\r\n\r\n`;
    timeout = setTimeout(() => {
      finish(false);
    }, 1000);

    void Bun.connect({
      hostname: "127.0.0.1",
      port,
      socket: {
        open(socket) {
          opened = socket;
          if (settled) {
            socket.terminate();
            return;
          }
          socket.write(request);
        },
        data(socket, data) {
          if (settled) {
            socket.terminate();
            return;
          }
          received += decoder.decode(data, { stream: true });
          const state = evaluateHealthResponse(received, received.length >= MAX_HEALTH_PROBE_BYTES);
          if (state !== "incomplete") {
            finish(state === "ok", socket);
          }
        },
        end(socket) {
          received += decoder.decode();
          finish(evaluateHealthResponse(received, true) === "ok", socket);
        },
        close() {
          received += decoder.decode();
          finish(evaluateHealthResponse(received, true) === "ok", null);
        },
        error(socket) {
          finish(false, socket);
        },
        connectError(socket) {
          finish(false, socket);
        },
        timeout(socket) {
          finish(false, socket);
        },
      },
    }).catch(() => {
      finish(false);
    });
  });
}

/**
 * Reads the HTTP status code from a raw response buffer and reports success.
 *
 * @param raw - Bytes received from llama-server as UTF-8 text.
 * @returns `true` when the status is in the 2xx range.
 */
function httpStatusIsSuccess(raw: string): boolean {
  const statusLine = raw.split("\r\n")[0] ?? "";
  const match = /HTTP\/\d(?:\.\d)?\s+(\d{3})/.exec(statusLine);
  if (!match) {
    return false;
  }
  const code = Number(match[1]);
  return code >= 200 && code < 300;
}

/**
 * Decodes an HTTP/1.1 chunked transfer body when complete.
 *
 * @param rawBody - Raw chunked payload after `\r\n\r\n`.
 * @returns Decoded payload when the terminating `0\r\n` chunk has arrived, or `null` if incomplete.
 */
function decodeChunkedBody(rawBody: string): string | null {
  let cursor = 0;
  let decoded = "";
  while (cursor < rawBody.length) {
    const lineEnd = rawBody.indexOf("\r\n", cursor);
    if (lineEnd === -1) return null;
    const sizeHex = rawBody.slice(cursor, lineEnd).split(";")[0]?.trim() ?? "";
    const chunkSize = Number.parseInt(sizeHex, 16);
    if (!Number.isInteger(chunkSize) || chunkSize < 0) return null;
    cursor = lineEnd + 2;
    if (chunkSize === 0) {
      return decoded;
    }
    if (cursor + chunkSize + 2 > rawBody.length) return null;
    decoded += rawBody.slice(cursor, cursor + chunkSize);
    cursor += chunkSize + 2;
  }
  return null;
}

/**
 * Evaluates a raw `/health` HTTP response buffer against llama-server's contract:
 * HTTP 2xx with a JSON body containing `{"status":"ok"}`.
 *
 * @param raw - Accumulated response text from the health socket.
 * @param streamEnded - Whether the socket has closed or hit the byte cap.
 * @returns `"ok"` when verified healthy, `"fail"` when definitively unhealthy, or `"incomplete"` when more bytes are needed.
 */
function evaluateHealthResponse(raw: string, streamEnded: boolean): "ok" | "fail" | "incomplete" {
  const headerEnd = raw.indexOf("\r\n\r\n");
  if (headerEnd === -1) {
    if (raw.includes("\r\n") && !httpStatusIsSuccess(raw)) {
      return "fail";
    }
    return streamEnded ? "fail" : "incomplete";
  }

  const headerBlock = raw.slice(0, headerEnd);
  if (!httpStatusIsSuccess(headerBlock)) {
    return "fail";
  }

  const rawBody = raw.slice(headerEnd + 4);
  const isChunked = /^transfer-encoding:\s*.*chunked/im.test(headerBlock);
  let bodyText: string;

  if (isChunked) {
    const decoded = decodeChunkedBody(rawBody);
    if (decoded === null) {
      return streamEnded ? "fail" : "incomplete";
    }
    bodyText = decoded;
  } else {
    const contentLengthMatch = /^content-length:\s*(\d+)/im.exec(headerBlock);
    if (contentLengthMatch?.[1]) {
      const expectedBytes = Number.parseInt(contentLengthMatch[1], 10);
      const actualBytes = new TextEncoder().encode(rawBody).byteLength;
      if (actualBytes < expectedBytes) {
        return streamEnded ? "fail" : "incomplete";
      }
      bodyText = rawBody;
    } else if (!streamEnded) {
      try {
        const parsed = JSON.parse(rawBody.trim()) as { status?: unknown };
        return parsed && typeof parsed === "object" && parsed.status === "ok" ? "ok" : "fail";
      } catch {
        return "incomplete";
      }
    } else {
      bodyText = rawBody;
    }
  }

  try {
    const parsed = JSON.parse(bodyText.trim()) as { status?: unknown };
    return parsed && typeof parsed === "object" && parsed.status === "ok" ? "ok" : "fail";
  } catch {
    return "fail";
  }
}

/** Log level used when a llama-server line has no structured level of its own. */
type ServerLogLevel = "server" | "info" | "warn" | "error" | "debug";

/**
 * Infers an appropriate console log level from a plain-text llama-server output line
 * so error and warning lines remain visible when the app log level is `"error"` or `"warn"`.
 *
 * @param line - Plain-text log line emitted by llama-server.
 * @param defaultLevel - Fallback level when no explicit severity token is detected.
 * @returns Classified {@link ServerLogLevel}.
 */
function classifyPlainServerLogLine(line: string, defaultLevel: ServerLogLevel): ServerLogLevel {
  if (
    /^(?:E\s|\s*(?:error|fatal)\b[:\s-]|srv\s+.*error)/i.test(line) ||
    /\b(?:CUDA error|out of memory|failed to load model)\b/i.test(line)
  ) {
    return "error";
  }
  if (/^(?:W\s|\s*warn(?:ing)?\b[:\s-])/i.test(line)) {
    return "warn";
  }
  if (/^(?:D\s|\s*(?:debug|trace)\b[:\s-])/i.test(line)) {
    return "debug";
  }
  return defaultLevel;
}

/**
 * Records one llama-server log line and broadcasts it when the level is enabled.
 *
 * Blank lines are ignored. Complete lines and a final partial line share this path
 * so boot-log accounting stays the same for both.
 *
 * @param line - One log line, without a trailing newline.
 * @param defaultLevel - Level used when the line is not structured JSON.
 * @returns No return value.
 */
function handleLogLine(line: string, defaultLevel: ServerLogLevel): void {
  if (!line.trim()) return;

  pushBootLog(line);

  if (line.startsWith("{") && line.endsWith("}")) {
    try {
      const parsed: unknown = JSON.parse(line);
      const record =
        typeof parsed === "object" && parsed !== null ? (parsed as Record<string, unknown>) : null;
      const rawLevel = record?.["level"];
      const level =
        typeof rawLevel === "string" && rawLevel.length > 0 ? rawLevel.toLowerCase() : defaultLevel;
      const rawMessage = record?.["msg"];
      const message = typeof rawMessage === "string" && rawMessage.length > 0 ? rawMessage : line;

      if (
        level === "info" ||
        level === "warn" ||
        level === "error" ||
        level === "debug" ||
        level === "server"
      ) {
        if (shouldEmitLog(level)) {
          broadcastLog(level, message);
        }
      } else if (shouldEmitLog(defaultLevel)) {
        broadcastLog(defaultLevel, message);
      }
      return;
    } catch {
      const classified = classifyPlainServerLogLine(line, defaultLevel);
      if (shouldEmitLog(classified)) {
        broadcastLog(classified, line);
      }
      return;
    }
  }

  const classified = classifyPlainServerLogLine(line, defaultLevel);
  if (shouldEmitLog(classified)) {
    broadcastLog(classified, line);
  }
}

/** Maximum characters buffered without a newline while streaming llama-server logs. */
const MAX_LOG_LINE_BUFFER_CHARS = 64 * 1024;

/**
 * Streams llama-server log output into the WebSocket log broadcast channel.
 *
 * A final line that arrives without a trailing newline is still recorded.
 *
 * @param stream - Process output stream to consume.
 * @param defaultLevel - Log level used when the stream line does not contain structured metadata.
 * @returns A promise that settles once the stream is fully consumed or cancelled.
 */
export async function consumeLogs(
  stream: ReadableStream<Uint8Array> | null,
  defaultLevel: ServerLogLevel,
): Promise<void> {
  if (!stream) return;
  const reader = stream.getReader();
  activeReaders.add(reader);
  const decoder = new TextDecoder();
  let buffer = "";

  try {
    while (true) {
      let done = false;
      let value: Uint8Array | undefined;
      try {
        const res = await reader.read();
        done = res.done;
        value = res.value;
      } catch {
        break;
      }
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";
      for (const line of lines) {
        handleLogLine(line, defaultLevel);
      }
      while (buffer.length > MAX_LOG_LINE_BUFFER_CHARS) {
        handleLogLine(buffer.slice(0, MAX_LOG_LINE_BUFFER_CHARS), defaultLevel);
        buffer = buffer.slice(MAX_LOG_LINE_BUFFER_CHARS);
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) {
      handleLogLine(buffer, defaultLevel);
    }
  } catch {
    // Ignore stream closed errors
  } finally {
    activeReaders.delete(reader);
  }
}

/**
 * Terminates the currently running llama-server process and cleans up its resources.
 * Internal helper shared by {@link loadModel} cleanup and {@link requestUnloadModel}
 * so an in-flight load never deadlocks waiting on itself.
 *
 * @returns A promise that resolves when the current process has stopped.
 */
async function stopCurrentServerProcess(): Promise<void> {
  logInfo("Unloading model...");
  try {
    const { abortAllGenerations } = await import("./streamProxy");
    abortAllGenerations("unloaded");
  } catch (err) {
    logError("Failed to abort active generations before unload:", err);
  }
  const { cancelPendingApprovals } = await import("./tools");
  cancelPendingApprovals(undefined, "unloaded");
  if (!proc) {
    resetLoadedModelState();
    resetTokenCountCache();
    const tempPath = activeTempJinjaPath;
    activeTempJinjaPath = undefined;
    if (tempPath) {
      Bun.file(tempPath)
        .delete()
        .catch(() => {});
    }
    return;
  }

  const target = proc;
  const pid = activeServerPid ?? target.pid ?? null;
  if (currentStatus === "running" && target.exitCode === null) {
    await flushPendingSlotCacheSave().catch(() => {});
  }
  resetLoadedModelState();
  cancelActiveLogReaders();

  try {
    if (process.platform === "win32") {
      await killProcessTreeAsync(pid, true);
      await waitForProcessExit(target, 2000);
    } else {
      await killProcessTreeAsync(pid, false);
      await waitForProcessExit(target, 15_000);
      if (target.exitCode === null) {
        logWarn("Forcing server termination");
        await killProcessTreeAsync(pid, true);
        await waitForProcessExit(target, 2000);
      }
    }
  } finally {
    activeServerPid = null;
    resetTokenCountCache();
    invalidateHardwareCache();
    const tempPath = activeTempJinjaPath;
    activeTempJinjaPath = undefined;
    if (tempPath) {
      Bun.file(tempPath)
        .delete()
        .catch(() => {});
    }
  }
}

/**
 * Terminates the currently running llama-server process.
 *
 * @returns A promise that resolves when the process has been terminated.
 */
export async function unloadModel(): Promise<void> {
  await requestUnloadModel();
}

/**
 * Requests model unload while coalescing concurrent unload attempts into a single promise.
 *
 * If a model load is still in progress (including before `spawn` has run), flags
 * cancellation, stops any spawned child, and awaits the in-flight load promise
 * so subsequent loads never hit a stale `loadingLock`.
 *
 * @returns A promise that resolves when the active process has been stopped and cleanup is complete.
 */
export function requestUnloadModel(): Promise<void> {
  if (loadingLock || currentStatus === "loading") {
    loadCancelRequested = true;
  }
  if (unloadPromise) {
    return unloadPromise;
  }

  const settledLoad = loadPromise ? loadPromise.catch(() => {}) : null;
  unloadPromise = (async () => {
    await stopCurrentServerProcess();
    if (settledLoad) {
      await settledLoad;
      if (proc || currentStatus !== "idle") {
        await stopCurrentServerProcess();
      }
    }
  })().finally(() => {
    unloadPromise = null;
  });

  return unloadPromise;
}
