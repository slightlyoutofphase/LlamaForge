/**
 * @packageDocumentation
 * Server lifecycle, models, hardware, runtime usage, settings, tools,
 * autoname, and health route handlers.
 */

import path from "node:path";
import { resolveSpecDraftModelPath } from "../../shared/defaults";
import { LOAD_PRESET_BOUNDS } from "../../shared/presetBounds";
import type { LoadModelRequest, ModelLoadConfig, ThinkingTagConfig } from "../../shared/types";
import { AutonameError, triggerAutoname } from "../autoname";
import type { getHardwareInfo } from "../hardwareProbe";
import {
  getActiveLoraAdapters,
  getServerStatus,
  LoadCancelledError,
  loadModel,
  requestUnloadModel,
  setActiveLoraAdapters,
} from "../llamaServer";
import { logError, logWarn } from "../logger";
import type { ModelRefreshCoordinator } from "../modelRefreshCoordinator";
import { scanLoraAdapters } from "../modelScanner";
import { optimizeLoadConfig } from "../optimizer";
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
    const adapters = await scanLoraAdapters(currentSettings.modelsPath);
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

    try {
      const hw = await deps.getHardwareProbe()();
      const metadata = await getMetadataForPath(modelPath);
      if (!metadata) return jsonResponse({ error: "Model metadata not found" }, 404);

      const optimized = optimizeLoadConfig(hw, metadata);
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
