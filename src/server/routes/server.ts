/**
 * @packageDocumentation
 * Server lifecycle, models, hardware, runtime usage, settings, tools,
 * autoname, and health route handlers.
 */

import path from "node:path";
import { resolveSpecDraftModelPath } from "../../shared/defaults";
import { resolveEnabledLoraAdapters } from "../../shared/llamaArgs";
import { LOAD_PRESET_BOUNDS } from "../../shared/presetBounds";
import { modelPathsMatch } from "../../shared/templateCapabilities";
import type {
  HardwareInfo,
  LoadModelRequest,
  ModelLoadConfig,
  OptimizationGoal,
  ThinkingTagConfig,
} from "../../shared/types";
import { AutonameError, triggerAutoname } from "../autoname";
import { enrichMetadataForOptimization, parseGgufMetadata } from "../ggufReader";
import type { getHardwareInfo } from "../hardwareProbe";
import {
  getActiveLoraAdapters,
  getActiveServerPid,
  getServerStatus,
  LoadCancelledError,
  loadModel,
  requestUnloadModel,
  setActiveLoraAdapters,
} from "../llamaServer";
import { logError, logWarn } from "../logger";
import type { ModelRefreshCoordinator } from "../modelRefreshCoordinator";
import { analyzeAndOptimizeLoadConfig } from "../optimizer";
import { getMetadataForPath } from "../persistence/chatRepo";
import { assertWritableLoadPresetConfig, PresetValidationError } from "../persistence/presetRepo";
import { InvalidSettingsError, loadSettings, saveSettings } from "../persistence/settingsRepo";
import { getAppProcessUsage } from "../processUsage";
import { getUserToolDirectories, listAvailableTools } from "../toolRegistry";
import {
  badRequest,
  getStringField,
  getThinkingTagOverride,
  jsonResponse,
  readJsonObject,
  routeErrorResponse,
} from "./httpHelpers";

/**
 * Reads a file's byte length using native `Bun.file`, returning `0` when absent or unreadable.
 *
 * @param filePath - Optional absolute local file path.
 * @returns Non-negative byte size, or `0` when the file does not exist.
 */
async function safeFileSizeBytes(filePath: string | undefined): Promise<number> {
  if (!filePath || filePath.trim().length === 0) return 0;
  try {
    const file = Bun.file(filePath);
    if (!(await file.exists())) return 0;
    const size = file.size;
    return Number.isFinite(size) && size > 0 ? size : 0;
  } catch {
    return 0;
  }
}

/**
 * Adds back VRAM and RAM currently held by LlamaForge's own running `llama-server`
 * process to the hardware probe snapshot, since loading a new preset unloads the
 * active server first.
 *
 * @param hardware - Raw hardware probe snapshot.
 * @param reclaimVramBytes - VRAM currently attributed to the active `llama-server` process.
 * @param reclaimRamBytes - Host RAM currently attributed to the active `llama-server` process.
 * @returns Adjusted {@link HardwareInfo} clamped within physical hardware limits.
 */
function reclaimActiveServerMemory(
  hardware: HardwareInfo,
  reclaimVramBytes: number,
  reclaimRamBytes: number,
): HardwareInfo {
  if (reclaimVramBytes <= 0 && reclaimRamBytes <= 0) return hardware;

  const adjustedRam =
    hardware.availableRamBytes !== undefined && reclaimRamBytes > 0
      ? Math.min(hardware.totalRamBytes, hardware.availableRamBytes + reclaimRamBytes)
      : hardware.availableRamBytes;

  let adjustedGpus = hardware.gpus;
  if (reclaimVramBytes > 0) {
    const occupiedPerGpu = hardware.gpus.map((gpu) =>
      typeof gpu.freeVramBytes === "number" && gpu.freeVramBytes >= 0
        ? Math.max(0, gpu.vramBytes - gpu.freeVramBytes)
        : 0,
    );
    const totalOccupied = occupiedPerGpu.reduce((acc, v) => acc + v, 0);
    if (totalOccupied > 0) {
      adjustedGpus = hardware.gpus.map((gpu, idx) => {
        const occupied = occupiedPerGpu[idx] ?? 0;
        if (occupied <= 0 || typeof gpu.freeVramBytes !== "number") return gpu;
        const share = Math.round((occupied / totalOccupied) * reclaimVramBytes);
        return {
          ...gpu,
          freeVramBytes: Math.min(gpu.vramBytes, gpu.freeVramBytes + share),
        };
      });
    }
  }

  return {
    ...hardware,
    ...(adjustedRam !== undefined ? { availableRamBytes: adjustedRam } : {}),
    gpus: adjustedGpus,
  };
}

/**
 * Runtime dependencies injected into {@link handleServerRoutes}.
 */
export interface ServerRouteDeps {
  /** Shared coordinator for cached and forced model scans. */
  modelCoordinator: ModelRefreshCoordinator;
  /** Accessor returning the current hardware probe implementation (supports test injection). */
  getHardwareProbe: () => typeof getHardwareInfo;
}

/**
 * Handles `/health`, `/api/models*`, `/api/server/*`, `/api/runtime/usage`,
 * `/api/hardware*`, `/api/settings`, `/api/tools`, and `/api/autoname`.
 *
 * @param req - Incoming HTTP request.
 * @param url - Parsed request URL.
 * @param deps - Model coordinator and hardware probe accessor.
 * @returns A response when matched, or `null` when the route does not match.
 */
export async function handleServerRoutes(
  req: Request,
  url: URL,
  deps: ServerRouteDeps,
): Promise<Response | null> {
  if (req.method === "GET" && url.pathname === "/health") {
    return new Response("OK", { status: 200 });
  }

  if (req.method === "GET" && url.pathname === "/api/models") {
    const currentSettings = await loadSettings();
    const models = await deps.modelCoordinator.getModelsSnapshot(currentSettings.modelsPath);
    return jsonResponse(models);
  }

  if (req.method === "POST" && url.pathname === "/api/models/rescan") {
    const currentSettings = await loadSettings();
    const models = await deps.modelCoordinator.getModelsSnapshot(currentSettings.modelsPath, {
      forceRefresh: true,
      emitBroadcast: true,
    });
    return jsonResponse(models);
  }

  if (req.method === "GET" && url.pathname === "/api/loras") {
    const currentSettings = await loadSettings();
    const adapters = await deps.modelCoordinator.getLorasSnapshot(currentSettings.modelsPath);
    return jsonResponse(adapters);
  }

  if (req.method === "POST" && url.pathname === "/api/server/load") {
    const body = await readJsonObject(req);
    if (body instanceof Response) return body;

    const modelPath = getStringField(body, "modelPath");
    if (!modelPath) {
      return badRequest("server/load requires a valid modelPath string.");
    }

    let thinkingTagOverride: ThinkingTagConfig | undefined;
    try {
      thinkingTagOverride = getThinkingTagOverride(body);
    } catch (err: unknown) {
      return badRequest(err instanceof Error ? err.message : String(err));
    }

    const { thinkingTagOverride: _unusedThinkingTagOverride, ...rawConfigFields } =
      body as unknown as LoadModelRequest;
    const candidateConfig = {
      ...rawConfigFields,
      modelPath,
    };
    try {
      assertWritableLoadPresetConfig(candidateConfig);
    } catch (err: unknown) {
      if (err instanceof PresetValidationError) {
        return badRequest(err.message);
      }
      throw err;
    }

    const curSettings = await loadSettings();
    const modelsRoot = path.resolve(curSettings.modelsPath);
    const resolvedModelPath = path.resolve(modelPath);
    const relativeToModels = path.relative(modelsRoot, resolvedModelPath);
    if (relativeToModels.startsWith("..") || path.isAbsolute(relativeToModels)) {
      logWarn("Model load requested outside the configured models directory", {
        modelPath: resolvedModelPath,
        modelsPath: modelsRoot,
      });
    }
    if (!curSettings.llamaServerPath) {
      return jsonResponse(
        {
          error: "No llama-server binary path configured",
          code: "NOT_CONFIGURED",
        },
        400,
      );
    }
    if (
      typeof curSettings.llamaServerPath !== "string" ||
      curSettings.llamaServerPath.length === 0
    ) {
      return jsonResponse(
        {
          error: "Configured llama-server path is invalid",
          code: "INVALID_PATH",
        },
        400,
      );
    }

    try {
      const loadConfig: ModelLoadConfig = {
        ...(rawConfigFields as ModelLoadConfig),
        modelPath,
      };
      const models = await deps.modelCoordinator.getModelsSnapshot(curSettings.modelsPath);
      const selectedModel = models.find((model) => model.primaryPath === modelPath);
      if (loadConfig.loadMmproj === false) {
        delete loadConfig.mmProjPath;
      } else if (selectedModel?.mmProjPath) {
        loadConfig.mmProjPath = selectedModel.mmProjPath;
      }
      const resolvedDraftPath = resolveSpecDraftModelPath(
        loadConfig.specType,
        loadConfig.specDraftModelPath,
        selectedModel?.draftModelPath,
        selectedModel?.draftSpecType,
      );
      if (resolvedDraftPath) {
        loadConfig.specDraftModelPath = resolvedDraftPath;
      } else if (loadConfig.specType === "off") {
        delete loadConfig.specDraftModelPath;
      }

      const port = await loadModel(
        loadConfig,
        curSettings.llamaServerPath,
        curSettings.llamaPortRangeMin,
        curSettings.llamaPortRangeMax,
        thinkingTagOverride,
        curSettings.logLevel,
      );
      return jsonResponse({ port });
    } catch (err: unknown) {
      if (err instanceof LoadCancelledError) {
        return jsonResponse({ error: err.message, code: "LOAD_CANCELLED" }, 409);
      }
      const errorMsg = err instanceof Error ? err.message : String(err);
      return jsonResponse({ error: errorMsg, code: "LOAD_FAILED" }, 500);
    }
  }

  if (req.method === "POST" && url.pathname === "/api/server/unload") {
    try {
      await requestUnloadModel();
      return jsonResponse({ success: true });
    } catch (err: unknown) {
      logError("Unload failed:", err);
      const message = err instanceof Error ? err.message : "Failed to unload model.";
      return jsonResponse({ error: message }, 500);
    }
  }

  if (req.method === "GET" && url.pathname === "/api/server/status") {
    return jsonResponse(getServerStatus());
  }

  if (req.method === "GET" && url.pathname === "/api/server/lora-adapters") {
    try {
      return jsonResponse(await getActiveLoraAdapters());
    } catch (err: unknown) {
      return routeErrorResponse(err, "Failed to query active LoRA adapters.");
    }
  }

  if (req.method === "POST" && url.pathname === "/api/server/lora-adapters") {
    let rawBody: unknown;
    try {
      rawBody = await req.json();
    } catch {
      return badRequest("Invalid JSON payload for LoRA adapter update.");
    }
    const entries = Array.isArray(rawBody)
      ? rawBody
      : typeof rawBody === "object" &&
          rawBody !== null &&
          Array.isArray((rawBody as Record<string, unknown>)["adapters"])
        ? ((rawBody as Record<string, unknown>)["adapters"] as unknown[])
        : null;
    if (!entries) {
      return badRequest('Expected an array or { "adapters": [...] } of { id, scale } objects.');
    }
    const updates: Array<{ id: number; scale: number }> = [];
    for (let i = 0; i < entries.length; i++) {
      const entry = entries[i];
      if (typeof entry !== "object" || entry === null || Array.isArray(entry)) {
        return badRequest(`adapters[${i}] must be an object with numeric id and scale.`);
      }
      const rec = entry as Record<string, unknown>;
      if (typeof rec["id"] !== "number" || !Number.isInteger(rec["id"]) || rec["id"] < 0) {
        return badRequest(`adapters[${i}].id must be a non-negative integer.`);
      }
      if (
        typeof rec["scale"] !== "number" ||
        !Number.isFinite(rec["scale"]) ||
        rec["scale"] < LOAD_PRESET_BOUNDS.loraScale.min ||
        rec["scale"] > LOAD_PRESET_BOUNDS.loraScale.max
      ) {
        return badRequest(
          `adapters[${i}].scale must be between ${LOAD_PRESET_BOUNDS.loraScale.min} and ${LOAD_PRESET_BOUNDS.loraScale.max}.`,
        );
      }
      updates.push({ id: rec["id"], scale: rec["scale"] });
    }
    try {
      const latest = await setActiveLoraAdapters(updates);
      return jsonResponse(latest);
    } catch (err: unknown) {
      return routeErrorResponse(err, "Failed to apply LoRA adapter scales.");
    }
  }

  if (req.method === "GET" && url.pathname === "/api/runtime/usage") {
    return jsonResponse(await getAppProcessUsage());
  }

  if (req.method === "GET" && url.pathname === "/api/hardware") {
    const hw = await deps.getHardwareProbe()();
    return jsonResponse(hw);
  }

  if (req.method === "POST" && url.pathname === "/api/hardware/optimize") {
    const body = await readJsonObject(req);
    if (body instanceof Response) return body;
    const modelPath = getStringField(body, "modelPath");
    if (!modelPath) {
      return badRequest("hardware/optimize requires a valid modelPath string.");
    }

    const rawGoal = body["goal"];
    let goal: OptimizationGoal = "balanced";
    if (rawGoal !== undefined && rawGoal !== null) {
      if (rawGoal !== "balanced" && rawGoal !== "max_context" && rawGoal !== "max_speed") {
        return badRequest('goal must be "balanced", "max_context", or "max_speed".');
      }
      goal = rawGoal;
    }

    const rawTargetCtx = body["targetContextSize"];
    let targetContextSize: number | "auto" | undefined;
    if (rawTargetCtx !== undefined && rawTargetCtx !== null && rawTargetCtx !== "auto") {
      if (
        typeof rawTargetCtx !== "number" ||
        !Number.isInteger(rawTargetCtx) ||
        rawTargetCtx < LOAD_PRESET_BOUNDS.contextSize.min ||
        rawTargetCtx > LOAD_PRESET_BOUNDS.contextSize.max
      ) {
        return badRequest(
          `targetContextSize must be "auto" or an integer between ${LOAD_PRESET_BOUNDS.contextSize.min} and ${LOAD_PRESET_BOUNDS.contextSize.max}.`,
        );
      }
      targetContextSize = rawTargetCtx;
    }

    const rawLoadMmproj = body["loadMmproj"];
    let explicitLoadMmproj: boolean | undefined;
    if (rawLoadMmproj !== undefined && rawLoadMmproj !== null) {
      if (typeof rawLoadMmproj !== "boolean") {
        return badRequest("loadMmproj must be a boolean when provided.");
      }
      explicitLoadMmproj = rawLoadMmproj;
    }

    const rawCurrentConfig = body["currentConfig"];
    const currentConfig =
      rawCurrentConfig && typeof rawCurrentConfig === "object" && !Array.isArray(rawCurrentConfig)
        ? (rawCurrentConfig as Partial<ModelLoadConfig>)
        : undefined;

    try {
      const probe = deps.getHardwareProbe();
      const explicitMmProjPath =
        typeof currentConfig?.mmProjPath === "string" && currentConfig.mmProjPath.trim().length > 0
          ? currentConfig.mmProjPath.trim()
          : undefined;
      const enabledLoras = currentConfig
        ? resolveEnabledLoraAdapters(currentConfig as ModelLoadConfig)
        : [];
      const explicitDraftPath =
        currentConfig?.specType &&
        currentConfig.specType !== "off" &&
        typeof currentConfig.specDraftModelPath === "string" &&
        currentConfig.specDraftModelPath.trim().length > 0
          ? currentConfig.specDraftModelPath.trim()
          : undefined;

      // Run live hardware probe, active-process memory measurement, GGUF metadata enrichment,
      // and known companion file sizing concurrently.
      const [rawHw, appUsage, rawMetadata, explicitMmprojBytes, explicitDraftBytes, ...loraSizes] =
        await Promise.all([
          probe({ forceRefresh: true }),
          getActiveServerPid() !== null
            ? getAppProcessUsage({ forceRefresh: true }).catch(() => null)
            : Promise.resolve(null),
          (async () => {
            const cached = await getMetadataForPath(modelPath);
            if (cached) {
              return enrichMetadataForOptimization(modelPath, cached);
            }
            try {
              if (await Bun.file(modelPath).exists()) {
                const parsed = await parseGgufMetadata(modelPath);
                return await enrichMetadataForOptimization(modelPath, parsed);
              }
            } catch {
              return null;
            }
            return null;
          })(),
          safeFileSizeBytes(explicitMmProjPath),
          safeFileSizeBytes(explicitDraftPath),
          ...enabledLoras.map((adapter) => safeFileSizeBytes(adapter.path)),
        ]);

      if (!rawMetadata) return jsonResponse({ error: "Model metadata not found" }, 404);

      let metadata = rawMetadata;
      let hw = rawHw;
      if (appUsage && appUsage.llamaServerPid !== null) {
        const reclaimRam = Math.max(0, appUsage.ramBytes - process.memoryUsage().rss);
        hw = reclaimActiveServerMemory(rawHw, Math.max(0, appUsage.vramBytes), reclaimRam);
      }

      let mmprojBytes = explicitMmprojBytes;
      let draftBytes = explicitDraftBytes;
      const needsAutoDraftLookup =
        Boolean(currentConfig?.specType && currentConfig.specType !== "off") && !explicitDraftPath;
      if (!explicitMmProjPath || needsAutoDraftLookup) {
        try {
          const settings = await loadSettings();
          if (settings.modelsPath) {
            const models = await deps.modelCoordinator.getModelsSnapshot(settings.modelsPath);
            const matched = models.find((entry) => modelPathsMatch(entry.primaryPath, modelPath));
            if (matched) {
              if (
                (!metadata.hasVisionEncoder && matched.metadata?.hasVisionEncoder) ||
                (!metadata.hasAudioEncoder && matched.metadata?.hasAudioEncoder)
              ) {
                metadata = {
                  ...metadata,
                  hasVisionEncoder:
                    metadata.hasVisionEncoder || Boolean(matched.metadata?.hasVisionEncoder),
                  hasAudioEncoder:
                    metadata.hasAudioEncoder || Boolean(matched.metadata?.hasAudioEncoder),
                };
              }
              const autoDraftPath = needsAutoDraftLookup
                ? resolveSpecDraftModelPath(
                    currentConfig?.specType,
                    currentConfig?.specDraftModelPath,
                    matched.draftModelPath,
                    matched.draftSpecType,
                  )
                : undefined;
              const [scannedMmprojBytes, scannedDraftBytes] = await Promise.all([
                !explicitMmProjPath && matched.mmProjPath
                  ? safeFileSizeBytes(matched.mmProjPath)
                  : Promise.resolve(0),
                autoDraftPath ? safeFileSizeBytes(autoDraftPath) : Promise.resolve(0),
              ]);
              if (scannedMmprojBytes > 0) mmprojBytes = scannedMmprojBytes;
              if (scannedDraftBytes > 0) draftBytes = scannedDraftBytes;
            }
          }
        } catch {
          // Non-fatal: proceed without scanned companion paths.
        }
      }

      const effectiveLoadMmproj =
        explicitLoadMmproj !== undefined
          ? explicitLoadMmproj
          : typeof currentConfig?.loadMmproj === "boolean"
            ? currentConfig.loadMmproj
            : undefined;

      const loraBytes = loraSizes.reduce((acc, size) => acc + size, 0);

      const optimized = analyzeAndOptimizeLoadConfig(hw, metadata, {
        goal,
        ...(targetContextSize !== undefined ? { targetContextSize } : {}),
        ...(mmprojBytes > 0 ? { mmprojBytes } : {}),
        ...(effectiveLoadMmproj !== undefined ? { loadMmproj: effectiveLoadMmproj } : {}),
        ...(loraBytes > 0 ? { loraBytes } : {}),
        ...(draftBytes > 0 ? { draftBytes } : {}),
        ...(currentConfig?.swaFull === true ? { swaFull: true } : {}),
        ...(currentConfig ? { currentConfig } : {}),
      });
      return jsonResponse(optimized);
    } catch (err: unknown) {
      return routeErrorResponse(err, "Failed to optimize hardware.");
    }
  }

  if (req.method === "GET" && url.pathname === "/api/settings") {
    return jsonResponse(await loadSettings());
  }

  if (req.method === "PUT" && url.pathname === "/api/settings") {
    const body = await readJsonObject(req);
    if (body instanceof Response) return body;
    try {
      await saveSettings(body);
      return jsonResponse({ success: true });
    } catch (err: unknown) {
      if (err instanceof InvalidSettingsError) {
        return badRequest(err.message);
      }
      const errorMsg = err instanceof Error ? err.message : String(err);
      return jsonResponse({ error: errorMsg, code: "SAVE_FAILED" }, 500);
    }
  }

  if (req.method === "GET" && url.pathname === "/api/tools") {
    return jsonResponse({
      tools: await listAvailableTools(),
      directories: getUserToolDirectories(),
    });
  }

  if (req.method === "POST" && url.pathname === "/api/autoname") {
    const body = await readJsonObject(req);
    if (body instanceof Response) return body;
    const chatId = getStringField(body, "chatId");
    if (!chatId) {
      return badRequest("autoname requires a valid chatId.");
    }
    try {
      const name = await triggerAutoname(chatId, { manual: true });
      return jsonResponse({ success: true, ...(name ? { name } : {}) });
    } catch (err: unknown) {
      if (err instanceof AutonameError) {
        return jsonResponse({ error: err.message }, err.statusCode);
      }
      return routeErrorResponse(err, "Failed to name the chat.");
    }
  }

  return null;
}
