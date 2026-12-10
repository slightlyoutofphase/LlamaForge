/**
 * @packageDocumentation
 * Preset repository — CRUD operations for load, inference, and system presets.
 */

import {
  createDefaultInferenceSampling,
  createDefaultLoadConfig,
  seededLoadContextSize,
} from "../../shared/defaults";
import { applyImageTokenBatchFloor } from "../../shared/imageTokens";
import { INFERENCE_PRESET_BOUNDS, LOAD_PRESET_BOUNDS } from "../../shared/presetBounds";
import {
  allocateUniqueName,
  allocateUniqueNameIntoSet,
  assignUniquePresetNames,
  modelOptionLabels,
  preferredDefaultId,
  resolveStoredPresetName,
} from "../../shared/presetNames";
import {
  analyzeTemplateCapabilities,
  modelPathsMatch,
  normalizeModelPathKey,
} from "../../shared/templateCapabilities";
import { detectThinkingConfig } from "../../shared/thinkingTags";
import {
  DEFAULT_SAMPLER_ORDER,
  SPECULATIVE_DECODE_TYPES,
  type GpuLayersValue,
  type InferencePreset,
  type LoadPreset,
  type LoadPresetUpdate,
  type LoraAdapterConfig,
  type MemoryFitMode,
  type ModelLoadConfig,
  type SamplerName,
  type SystemPromptPreset,
} from "../../shared/types";
import { logInfo, logWarn } from "../logger";
import { getDb } from "./db";

/** Thrown when a load-preset payload cannot be persisted. */
export class PresetValidationError extends Error {
  /**
   * Creates a validation error for load-preset create/update requests.
   *
   * @param message - Human-readable reason the payload was rejected.
   */
  constructor(message: string) {
    super(message);
    this.name = "PresetValidationError";
  }
}

const LOAD_CONFIG_KEYS = new Set([
  "modelPath",
  "mmProjPath",
  "loadMmproj",
  "loraAdapters",
  "specType",
  "specDraftModelPath",
  "specDraftNMax",
  "specDraftNMin",
  "specDraftPMin",
  "contextSize",
  "contextShift",
  "gpuLayers",
  "fit",
  "fitTargetMib",
  "nCpuFfn",
  "cpuMoe",
  "nCpuMoe",
  "moeCacheMib",
  "moeCacheCpuShare",
  "threads",
  "batchSize",
  "microBatchSize",
  "threadsBatch",
  "ropeScaling",
  "ropeFreqBase",
  "ropeFreqScale",
  "kvCacheTypeK",
  "kvCacheTypeV",
  "kvUnified",
  "mlock",
  "noMmap",
  "contBatching",
  "flashAttn",
  "swaFull",
  "noKvOffload",
  "cacheReuse",
  "cacheRamMib",
  "slotCacheEnabled",
  "contextCheckpoints",
  "mainGpu",
  "tensorSplit",
  "numa",
  "logLevel",
  "seedOverride",
  "chatTemplateContent",
  "imageMaxTokens",
  "imageMinTokens",
  "videoFps",
  "presetId",
]);

const KV_CACHE_TYPES = new Set([
  "f16",
  "f32",
  "bf16",
  "q8_0",
  "q4_0",
  "q4_1",
  "iq4_nl",
  "q5_0",
  "q5_1",
]);
const ROPE_SCALING_TYPES = new Set(["none", "linear", "yarn"]);
const FLASH_ATTN_TYPES = new Set(["on", "off", "auto"]);
const FIT_MODES = new Set(["on", "off"]);
const SPEC_TYPES = new Set<string>(SPECULATIVE_DECODE_TYPES);
const NUMA_TYPES = new Set(["distribute", "isolate", "numactl"]);
const REMOTE_URI_SCHEME_RE = /^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//;
const MAX_LORA_ADAPTERS = 32;

type ParsedLoadPresetPayload = {
  config: LoadPreset["config"];
  chatTemplateOverride?: string;
  preserveThinking?: boolean;
  thinkingTagOverride?: LoadPreset["thinkingTagOverride"];
};

/**
 * Checks whether an unknown value matches the thinking-tag override shape stored with load presets.
 *
 * @param value - Unknown payload candidate.
 * @returns `true` when the value is a valid thinking-tag override object.
 */
function isThinkingTagOverride(
  value: unknown,
): value is NonNullable<LoadPreset["thinkingTagOverride"]> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return false;
  }

  const candidate = value as Record<string, unknown>;
  return (
    typeof candidate["openTag"] === "string" &&
    typeof candidate["closeTag"] === "string" &&
    (candidate["enableToken"] === undefined || typeof candidate["enableToken"] === "string")
  );
}

/**
 * Normalizes legacy and current flash-attention fields into the modern preset representation.
 *
 * @param rawConfig - Raw parsed preset config object.
 * @returns Normalized flash-attention value, or `undefined` when none is present.
 */
function normalizeFlashAttnValue(
  rawConfig: Record<string, unknown>,
): LoadPreset["config"]["flashAttn"] | undefined {
  const flashAttn = rawConfig["flashAttn"];
  if (flashAttn === "on" || flashAttn === "off" || flashAttn === "auto") {
    return flashAttn;
  }

  const legacyFlashAttention = rawConfig["flashAttention"];
  if (typeof legacyFlashAttention === "boolean") {
    return legacyFlashAttention ? "on" : "off";
  }

  return undefined;
}

/**
 * Reads a finite number field from a load-preset config.
 *
 * @param value - Raw field value.
 * @param field - Field name used in error messages.
 * @param options - Integer/range constraints and whether invalid values throw.
 * @returns The coerced number, or `undefined` when the field is absent or dropped.
 */
function readNumberField(
  value: unknown,
  field: string,
  options: { integer?: boolean; min?: number; max?: number; strict: boolean },
): number | undefined {
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "number" || !Number.isFinite(value)) {
    if (options.strict) {
      throw new PresetValidationError(
        `Load preset config field "${field}" must be a finite number.`,
      );
    }
    return undefined;
  }
  const numeric = options.integer ? Math.trunc(value) : value;
  if (options.min !== undefined && numeric < options.min) {
    if (options.strict) {
      throw new PresetValidationError(
        `Load preset config field "${field}" must be >= ${options.min}.`,
      );
    }
    return undefined;
  }
  if (options.max !== undefined && numeric > options.max) {
    if (options.strict) {
      throw new PresetValidationError(
        `Load preset config field "${field}" must be <= ${options.max}.`,
      );
    }
    return undefined;
  }
  return numeric;
}

/**
 * Reads a boolean field from a load-preset config.
 *
 * @param value - Raw field value.
 * @param field - Field name used in error messages.
 * @param strict - Whether invalid types throw instead of being dropped.
 * @returns The boolean, or `undefined` when absent or dropped.
 */
function readBooleanField(value: unknown, field: string, strict: boolean): boolean | undefined {
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "boolean") {
    if (strict) {
      throw new PresetValidationError(`Load preset config field "${field}" must be a boolean.`);
    }
    return undefined;
  }
  return value;
}

/**
 * Reads a string field from a load-preset config.
 *
 * @param value - Raw field value.
 * @param field - Field name used in error messages.
 * @param strict - Whether invalid types throw instead of being dropped.
 * @returns The string, or `undefined` when absent or dropped.
 */
function readStringField(value: unknown, field: string, strict: boolean): string | undefined {
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "string") {
    if (strict) {
      throw new PresetValidationError(`Load preset config field "${field}" must be a string.`);
    }
    return undefined;
  }
  return value;
}

/**
 * Reads a string-union field from a load-preset config.
 *
 * @param value - Raw field value.
 * @param field - Field name used in error messages.
 * @param allowed - Allowed string values.
 * @param strict - Whether invalid values throw instead of being dropped.
 * @returns The allowed string, or `undefined` when absent or dropped.
 */
function readEnumField<T extends string>(
  value: unknown,
  field: string,
  allowed: Set<string>,
  strict: boolean,
): T | undefined {
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "string" || !allowed.has(value)) {
    if (strict) {
      throw new PresetValidationError(
        `Load preset config field "${field}" must be one of: ${[...allowed].join(", ")}.`,
      );
    }
    return undefined;
  }
  return value as T;
}

/**
 * Reads a GPU layer offload value (`"auto"`, `"all"`, or an integer layer count).
 *
 * @param value - Raw field value.
 * @param strict - Whether invalid values throw instead of being dropped.
 * @returns Normalized {@link GpuLayersValue}, or `undefined` when absent or dropped.
 */
function readGpuLayersField(value: unknown, strict: boolean): GpuLayersValue | undefined {
  if (value === undefined || value === null) return undefined;
  if (value === "auto" || value === "all") return value;
  if (typeof value === "number" && Number.isFinite(value)) {
    return readNumberField(value, "gpuLayers", {
      ...LOAD_PRESET_BOUNDS.gpuLayers,
      strict,
    });
  }
  if (strict) {
    throw new PresetValidationError(
      `Load preset config field "gpuLayers" must be "auto", "all", or an integer between ${LOAD_PRESET_BOUNDS.gpuLayers.min} and ${LOAD_PRESET_BOUNDS.gpuLayers.max}.`,
    );
  }
  return undefined;
}

/**
 * Reads and validates the `loraAdapters` list on a load preset.
 *
 * Enforces local-only paths without commas (llama-server splits `--lora` on `,`),
 * finite scales within {@link LOAD_PRESET_BOUNDS.loraScale}, and no duplicate paths.
 *
 * @param value - Raw `loraAdapters` payload value.
 * @param strict - Whether malformed entries throw instead of being dropped.
 * @returns Normalized adapter list, or `undefined` when absent or dropped.
 */
function readLoraAdapters(value: unknown, strict: boolean): LoraAdapterConfig[] | undefined {
  if (value === undefined || value === null) return undefined;
  if (!Array.isArray(value)) {
    if (strict) {
      throw new PresetValidationError('Load preset config field "loraAdapters" must be an array.');
    }
    return undefined;
  }
  if (strict && value.length > MAX_LORA_ADAPTERS) {
    throw new PresetValidationError(
      `Load preset config field "loraAdapters" supports at most ${MAX_LORA_ADAPTERS} adapters.`,
    );
  }

  const normalized: LoraAdapterConfig[] = [];
  for (let i = 0; i < Math.min(value.length, MAX_LORA_ADAPTERS); i++) {
    const entry = value[i];
    if (typeof entry !== "object" || entry === null || Array.isArray(entry)) {
      if (strict) {
        throw new PresetValidationError(
          `Load preset config field "loraAdapters[${i}]" must be an object.`,
        );
      }
      continue;
    }
    const candidate = entry as Record<string, unknown>;
    const rawPath = candidate["path"];
    if (typeof rawPath !== "string" || !rawPath.trim()) {
      if (strict) {
        throw new PresetValidationError(
          `Load preset config field "loraAdapters[${i}].path" must be a non-empty local path.`,
        );
      }
      continue;
    }
    const trimmedPath = rawPath.trim();
    if (REMOTE_URI_SCHEME_RE.test(trimmedPath)) {
      if (strict) {
        throw new PresetValidationError(
          `Load preset config field "loraAdapters[${i}].path" must be a local filesystem path.`,
        );
      }
      continue;
    }
    if (trimmedPath.includes(",")) {
      if (strict) {
        throw new PresetValidationError(
          `Load preset config field "loraAdapters[${i}].path" cannot contain commas (",") because llama-server separates multiple adapters by comma.`,
        );
      }
      continue;
    }
    if (normalized.some((existing) => modelPathsMatch(existing.path, trimmedPath))) {
      if (strict) {
        throw new PresetValidationError(
          `Load preset config field "loraAdapters[${i}].path" duplicates an existing adapter path.`,
        );
      }
      continue;
    }

    const rawScale = candidate["scale"];
    const scale =
      rawScale === undefined && !strict
        ? 1
        : readNumberField(rawScale, `loraAdapters[${i}].scale`, {
            ...LOAD_PRESET_BOUNDS.loraScale,
            strict,
          });
    if (scale === undefined) {
      if (strict) {
        throw new PresetValidationError(
          `Load preset config field "loraAdapters[${i}].scale" must be a finite number between ${LOAD_PRESET_BOUNDS.loraScale.min} and ${LOAD_PRESET_BOUNDS.loraScale.max}.`,
        );
      }
      continue;
    }

    const enabled = readBooleanField(candidate["enabled"], `loraAdapters[${i}].enabled`, strict);
    normalized.push({
      path: trimmedPath,
      scale,
      enabled: enabled ?? true,
    });
  }

  return normalized;
}

/**
 * Reads a tensor-split array from a load-preset config.
 *
 * @param value - Raw field value.
 * @param strict - Whether invalid values throw instead of being dropped.
 * @returns Finite number array, or `undefined` when absent or dropped.
 */
function readTensorSplit(value: unknown, strict: boolean): number[] | undefined {
  if (value === undefined || value === null) return undefined;
  if (
    !Array.isArray(value) ||
    value.some((entry) => typeof entry !== "number" || !Number.isFinite(entry))
  ) {
    if (strict) {
      throw new PresetValidationError(
        'Load preset config field "tensorSplit" must be an array of finite numbers.',
      );
    }
    return undefined;
  }
  return value as number[];
}

/**
 * Copies known load-preset config fields with type coercion.
 *
 * @param rawConfig - Raw parsed config object.
 * @param strict - When true, unknown keys and malformed values throw.
 * @returns Whitelisted load preset configuration.
 */
function normalizeLoadPresetConfig(
  rawConfig: Record<string, unknown>,
  strict = false,
): LoadPreset["config"] {
  if (strict) {
    const unknownKeys = Object.keys(rawConfig).filter(
      (key) => key !== "flashAttention" && !LOAD_CONFIG_KEYS.has(key),
    );
    if (unknownKeys.length > 0) {
      throw new PresetValidationError(
        `Unknown load preset config fields: ${unknownKeys.join(", ")}.`,
      );
    }
  }

  const flashAttn =
    normalizeFlashAttnValue(rawConfig) ??
    readEnumField<NonNullable<ModelLoadConfig["flashAttn"]>>(
      rawConfig["flashAttn"],
      "flashAttn",
      FLASH_ATTN_TYPES,
      strict,
    );

  const config: Record<string, unknown> = {};
  const assign = (key: string, value: unknown) => {
    if (value !== undefined) config[key] = value;
  };

  assign("modelPath", readStringField(rawConfig["modelPath"], "modelPath", strict));
  assign("mmProjPath", readStringField(rawConfig["mmProjPath"], "mmProjPath", strict));
  assign("loadMmproj", readBooleanField(rawConfig["loadMmproj"], "loadMmproj", strict));
  assign("loraAdapters", readLoraAdapters(rawConfig["loraAdapters"], strict));
  assign(
    "specType",
    readEnumField<NonNullable<ModelLoadConfig["specType"]>>(
      rawConfig["specType"],
      "specType",
      SPEC_TYPES,
      strict,
    ),
  );
  assign(
    "specDraftModelPath",
    readStringField(rawConfig["specDraftModelPath"], "specDraftModelPath", strict),
  );
  const specDraftNMax = readNumberField(rawConfig["specDraftNMax"], "specDraftNMax", {
    ...LOAD_PRESET_BOUNDS.specDraftNMax,
    strict,
  });
  const specDraftNMin = readNumberField(rawConfig["specDraftNMin"], "specDraftNMin", {
    ...LOAD_PRESET_BOUNDS.specDraftNMin,
    strict,
  });
  if (
    strict &&
    specDraftNMin !== undefined &&
    specDraftNMax !== undefined &&
    specDraftNMin > specDraftNMax
  ) {
    throw new PresetValidationError(
      'Load preset config field "specDraftNMin" must be <= "specDraftNMax".',
    );
  }
  assign("specDraftNMax", specDraftNMax);
  assign("specDraftNMin", specDraftNMin);
  assign(
    "specDraftPMin",
    readNumberField(rawConfig["specDraftPMin"], "specDraftPMin", {
      ...LOAD_PRESET_BOUNDS.specDraftPMin,
      strict,
    }),
  );
  assign(
    "contextSize",
    readNumberField(rawConfig["contextSize"], "contextSize", {
      ...LOAD_PRESET_BOUNDS.contextSize,
      strict,
    }),
  );
  assign("contextShift", readBooleanField(rawConfig["contextShift"], "contextShift", strict));
  assign("gpuLayers", readGpuLayersField(rawConfig["gpuLayers"], strict));
  assign("fit", readEnumField<MemoryFitMode>(rawConfig["fit"], "fit", FIT_MODES, strict));
  assign(
    "fitTargetMib",
    readNumberField(rawConfig["fitTargetMib"], "fitTargetMib", {
      ...LOAD_PRESET_BOUNDS.fitTargetMib,
      strict,
    }),
  );
  assign(
    "nCpuFfn",
    readNumberField(rawConfig["nCpuFfn"], "nCpuFfn", {
      ...LOAD_PRESET_BOUNDS.nCpuFfn,
      strict,
    }),
  );
  const cpuMoe = readBooleanField(rawConfig["cpuMoe"], "cpuMoe", strict);
  const rawNCpuMoe = readNumberField(rawConfig["nCpuMoe"], "nCpuMoe", {
    ...LOAD_PRESET_BOUNDS.nCpuMoe,
    strict,
  });
  if (strict && cpuMoe === true && rawNCpuMoe !== undefined && rawNCpuMoe > 0) {
    throw new PresetValidationError(
      'Load preset config cannot enable both "cpuMoe" and a positive "nCpuMoe".',
    );
  }
  assign("cpuMoe", cpuMoe);
  assign("nCpuMoe", cpuMoe === true && rawNCpuMoe !== undefined && rawNCpuMoe > 0 ? 0 : rawNCpuMoe);
  assign(
    "moeCacheMib",
    readNumberField(rawConfig["moeCacheMib"], "moeCacheMib", {
      ...LOAD_PRESET_BOUNDS.moeCacheMib,
      strict,
    }),
  );
  assign(
    "moeCacheCpuShare",
    readNumberField(rawConfig["moeCacheCpuShare"], "moeCacheCpuShare", {
      ...LOAD_PRESET_BOUNDS.moeCacheCpuShare,
      strict,
    }),
  );
  assign(
    "threads",
    readNumberField(rawConfig["threads"], "threads", {
      ...LOAD_PRESET_BOUNDS.threads,
      strict,
    }),
  );
  assign(
    "batchSize",
    readNumberField(rawConfig["batchSize"], "batchSize", {
      ...LOAD_PRESET_BOUNDS.batchSize,
      strict,
    }),
  );
  assign(
    "microBatchSize",
    readNumberField(rawConfig["microBatchSize"], "microBatchSize", {
      ...LOAD_PRESET_BOUNDS.microBatchSize,
      strict,
    }),
  );
  assign(
    "threadsBatch",
    readNumberField(rawConfig["threadsBatch"], "threadsBatch", {
      ...LOAD_PRESET_BOUNDS.threadsBatch,
      strict,
    }),
  );
  assign(
    "ropeScaling",
    readEnumField<ModelLoadConfig["ropeScaling"]>(
      rawConfig["ropeScaling"],
      "ropeScaling",
      ROPE_SCALING_TYPES,
      strict,
    ),
  );
  assign(
    "ropeFreqBase",
    readNumberField(rawConfig["ropeFreqBase"], "ropeFreqBase", {
      ...LOAD_PRESET_BOUNDS.ropeFreqBase,
      strict,
    }),
  );
  assign(
    "ropeFreqScale",
    readNumberField(rawConfig["ropeFreqScale"], "ropeFreqScale", {
      ...LOAD_PRESET_BOUNDS.ropeFreqScale,
      strict,
    }),
  );
  assign(
    "kvCacheTypeK",
    readEnumField<ModelLoadConfig["kvCacheTypeK"]>(
      rawConfig["kvCacheTypeK"],
      "kvCacheTypeK",
      KV_CACHE_TYPES,
      strict,
    ),
  );
  assign(
    "kvCacheTypeV",
    readEnumField<ModelLoadConfig["kvCacheTypeV"]>(
      rawConfig["kvCacheTypeV"],
      "kvCacheTypeV",
      KV_CACHE_TYPES,
      strict,
    ),
  );
  assign("kvUnified", readBooleanField(rawConfig["kvUnified"], "kvUnified", strict));
  assign("mlock", readBooleanField(rawConfig["mlock"], "mlock", strict));
  assign("noMmap", readBooleanField(rawConfig["noMmap"], "noMmap", strict));
  assign("contBatching", readBooleanField(rawConfig["contBatching"], "contBatching", strict));
  if (flashAttn) assign("flashAttn", flashAttn);
  assign("swaFull", readBooleanField(rawConfig["swaFull"], "swaFull", strict));
  assign("noKvOffload", readBooleanField(rawConfig["noKvOffload"], "noKvOffload", strict));
  assign(
    "cacheReuse",
    readNumberField(rawConfig["cacheReuse"], "cacheReuse", {
      ...LOAD_PRESET_BOUNDS.cacheReuse,
      strict,
    }),
  );
  assign(
    "cacheRamMib",
    readNumberField(rawConfig["cacheRamMib"], "cacheRamMib", {
      ...LOAD_PRESET_BOUNDS.cacheRamMib,
      strict,
    }),
  );
  assign(
    "slotCacheEnabled",
    readBooleanField(rawConfig["slotCacheEnabled"], "slotCacheEnabled", strict),
  );
  assign(
    "contextCheckpoints",
    readNumberField(rawConfig["contextCheckpoints"], "contextCheckpoints", {
      ...LOAD_PRESET_BOUNDS.contextCheckpoints,
      strict,
    }),
  );
  assign(
    "mainGpu",
    readNumberField(rawConfig["mainGpu"], "mainGpu", {
      ...LOAD_PRESET_BOUNDS.mainGpu,
      strict,
    }),
  );
  assign("tensorSplit", readTensorSplit(rawConfig["tensorSplit"], strict));
  assign(
    "numa",
    readEnumField<NonNullable<ModelLoadConfig["numa"]>>(
      rawConfig["numa"],
      "numa",
      NUMA_TYPES,
      strict,
    ),
  );
  assign(
    "logLevel",
    readNumberField(rawConfig["logLevel"], "logLevel", {
      ...LOAD_PRESET_BOUNDS.logLevel,
      strict,
    }),
  );
  assign(
    "seedOverride",
    readNumberField(rawConfig["seedOverride"], "seedOverride", {
      ...LOAD_PRESET_BOUNDS.seedOverride,
      strict,
    }),
  );
  assign(
    "chatTemplateContent",
    readStringField(rawConfig["chatTemplateContent"], "chatTemplateContent", strict),
  );
  assign(
    "imageMaxTokens",
    readNumberField(rawConfig["imageMaxTokens"], "imageMaxTokens", {
      ...LOAD_PRESET_BOUNDS.imageMaxTokens,
      strict,
    }),
  );
  assign(
    "imageMinTokens",
    readNumberField(rawConfig["imageMinTokens"], "imageMinTokens", {
      ...LOAD_PRESET_BOUNDS.imageMinTokens,
      strict,
    }),
  );
  assign(
    "videoFps",
    readNumberField(rawConfig["videoFps"], "videoFps", {
      ...LOAD_PRESET_BOUNDS.videoFps,
      strict,
    }),
  );
  assign("presetId", readStringField(rawConfig["presetId"], "presetId", strict));

  return config as unknown as LoadPreset["config"];
}

/**
 * Rejects unknown or malformed load-preset config objects on write paths.
 *
 * @param config - Candidate config payload from an HTTP body.
 * @returns No return value.
 * @throws {PresetValidationError} If the config is not a plain object or fails validation.
 */
export function assertWritableLoadPresetConfig(config: unknown): void {
  if (typeof config !== "object" || config === null || Array.isArray(config)) {
    throw new PresetValidationError("Load preset config must be a JSON object.");
  }
  normalizeLoadPresetConfig(config as Record<string, unknown>, true);
}

/**
 * Rejects unknown or malformed load-preset create payloads.
 *
 * @param body - Parsed JSON request body.
 * @returns No return value.
 * @throws {PresetValidationError} If required fields are missing or config is invalid.
 */
export function assertWritableLoadPreset(body: unknown): void {
  if (typeof body !== "object" || body === null || Array.isArray(body)) {
    throw new PresetValidationError("Load preset must be a JSON object.");
  }
  const record = body as Record<string, unknown>;
  if (typeof record["name"] !== "string" || record["name"].length === 0) {
    throw new PresetValidationError("Preset creation requires a name.");
  }
  if (record["config"] === undefined) {
    throw new PresetValidationError("Load preset creation requires a config object.");
  }
  assertWritableLoadPresetConfig(record["config"]);
}

/** Numeric sampling keys from {@link createDefaultInferenceSampling}. */
const INFERENCE_NUMERIC_FIELDS: readonly string[] = Object.entries(createDefaultInferenceSampling())
  .filter((entry): entry is [string, number] => typeof entry[1] === "number")
  .map(([key]) => key);

const VALID_SAMPLER_NAMES = new Set<string>(DEFAULT_SAMPLER_ORDER);

/**
 * Validates and filters a stored sampler chain array into valid {@link SamplerName} entries.
 *
 * @param value - Raw sampler list value from persistence or HTTP body.
 * @returns Sanitized non-empty sampler list, or `undefined` when empty/unset.
 */
function sanitizeSamplers(value: unknown): SamplerName[] | undefined {
  if (!Array.isArray(value)) return undefined;
  const filtered = value.filter(
    (entry): entry is SamplerName => typeof entry === "string" && VALID_SAMPLER_NAMES.has(entry),
  );
  return filtered.length > 0 ? filtered : undefined;
}

/**
 * Rejects inference-preset writes that store null or non-finite sampling numbers,
 * out-of-range top-n-sigma / reasoning budget values, or malformed sampler chains.
 *
 * @param body - Parsed JSON request body for create or update.
 * @returns No return value.
 * @throws {PresetValidationError} If a present field fails validation.
 */
export function assertWritableInferencePreset(body: unknown): void {
  if (typeof body !== "object" || body === null || Array.isArray(body)) {
    throw new PresetValidationError("Inference preset must be a JSON object.");
  }
  const record = body as Record<string, unknown>;
  for (const key of INFERENCE_NUMERIC_FIELDS) {
    if (!Object.hasOwn(record, key)) continue;
    const value = record[key];
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new PresetValidationError(`${key} must be a finite number.`);
    }
  }
  if (Object.hasOwn(record, "topNSigma") && record["topNSigma"] !== undefined) {
    const val = record["topNSigma"];
    if (
      typeof val !== "number" ||
      !Number.isFinite(val) ||
      val < INFERENCE_PRESET_BOUNDS.topNSigma.min ||
      val > INFERENCE_PRESET_BOUNDS.topNSigma.max
    ) {
      throw new PresetValidationError(
        `topNSigma must be between ${INFERENCE_PRESET_BOUNDS.topNSigma.min} and ${INFERENCE_PRESET_BOUNDS.topNSigma.max}.`,
      );
    }
  }
  if (Object.hasOwn(record, "reasoningBudget") && record["reasoningBudget"] !== undefined) {
    const val = record["reasoningBudget"];
    if (
      typeof val !== "number" ||
      !Number.isInteger(val) ||
      val < INFERENCE_PRESET_BOUNDS.reasoningBudget.min ||
      val > INFERENCE_PRESET_BOUNDS.reasoningBudget.max
    ) {
      throw new PresetValidationError(
        `reasoningBudget must be an integer between ${INFERENCE_PRESET_BOUNDS.reasoningBudget.min} and ${INFERENCE_PRESET_BOUNDS.reasoningBudget.max}.`,
      );
    }
  }
  if (
    Object.hasOwn(record, "reasoningBudgetMessage") &&
    record["reasoningBudgetMessage"] !== undefined &&
    record["reasoningBudgetMessage"] !== null &&
    typeof record["reasoningBudgetMessage"] !== "string"
  ) {
    throw new PresetValidationError("reasoningBudgetMessage must be a string.");
  }
  if (
    Object.hasOwn(record, "samplers") &&
    record["samplers"] !== undefined &&
    record["samplers"] !== null
  ) {
    const rawSamplers = record["samplers"];
    if (
      !Array.isArray(rawSamplers) ||
      rawSamplers.length === 0 ||
      rawSamplers.some((entry) => typeof entry !== "string" || !VALID_SAMPLER_NAMES.has(entry))
    ) {
      throw new PresetValidationError(
        `samplers must be a non-empty array of valid sampler names (${DEFAULT_SAMPLER_ORDER.join(", ")}).`,
      );
    }
  }
}

/**
 * Rejects system-preset creates that omit a name or a string body.
 *
 * @param body - Parsed JSON request body.
 * @returns No return value.
 * @throws {PresetValidationError} If `name` is empty or `content` is not a string.
 */
export function assertWritableSystemPreset(body: unknown): void {
  if (typeof body !== "object" || body === null || Array.isArray(body)) {
    throw new PresetValidationError("System preset must be a JSON object.");
  }
  const record = body as Record<string, unknown>;
  if (typeof record["name"] !== "string" || record["name"].trim().length === 0) {
    throw new PresetValidationError("Preset creation requires a name.");
  }
  if (typeof record["content"] !== "string") {
    throw new PresetValidationError("System preset content must be a string.");
  }
}

/**
 * Parses the stored JSON payload for a load preset.
 *
 * @param configJson - JSON payload stored in the database.
 * @returns Parsed load preset config plus optional template overrides.
 */
function parseLoadPresetPayload(configJson: string): ParsedLoadPresetPayload {
  const parsed = safeParse<Record<string, unknown>>(configJson, {});
  const parsedConfig = parsed["config"];
  const rawConfig =
    typeof parsedConfig === "object" && parsedConfig !== null && !Array.isArray(parsedConfig)
      ? (parsedConfig as Record<string, unknown>)
      : parsed;
  const chatTemplateOverride = parsed["chatTemplateOverride"];
  const preserveThinking = parsed["preserveThinking"];
  const thinkingTagOverride = parsed["thinkingTagOverride"];

  return {
    config: normalizeLoadPresetConfig(rawConfig),
    ...(typeof chatTemplateOverride === "string" ? { chatTemplateOverride } : {}),
    ...(typeof preserveThinking === "boolean" ? { preserveThinking } : {}),
    ...(isThinkingTagOverride(thinkingTagOverride) ? { thinkingTagOverride } : {}),
  };
}

/**
 * Serializes a load preset payload into the database JSON format.
 *
 * @param payload - Parsed load preset payload.
 * @returns JSON text ready for persistence.
 */
function serializeLoadPresetPayload(payload: ParsedLoadPresetPayload): string {
  return JSON.stringify({
    config: normalizeLoadPresetConfig(payload.config as unknown as Record<string, unknown>),
    ...(payload.chatTemplateOverride !== undefined
      ? { chatTemplateOverride: payload.chatTemplateOverride }
      : {}),
    ...(payload.preserveThinking !== undefined
      ? { preserveThinking: payload.preserveThinking }
      : {}),
    ...(payload.thinkingTagOverride !== undefined
      ? { thinkingTagOverride: payload.thinkingTagOverride }
      : {}),
  });
}

/**
 * Parses JSON safely while logging malformed preset payloads.
 *
 * @param json - Raw JSON string from persistence.
 * @param fallback - Fallback value returned when parsing fails.
 * @returns Parsed JSON value or the provided fallback.
 */
function safeParse<T>(json: string, fallback: T): T {
  try {
    return JSON.parse(json) as T;
  } catch (err) {
    logWarn("[presetRepo] Failed to parse preset config JSON", {
      error: err instanceof Error ? err.message : String(err),
      snippet: json.slice(0, 160),
    });
    return fallback;
  }
}

/**
 * Reads whether the load preset that spawned the running model preserves thinking.
 *
 * Only that preset's stored payload is parsed. A send does not load every preset.
 *
 * @param id - Load preset id from the running model configuration.
 * @returns `true` when the preset enables preserve-thinking.
 */
export function getLoadPresetPreserveThinking(id: string): boolean {
  const row = getDb()
    .query<{ config_json: string }, [string]>("SELECT config_json FROM load_presets WHERE id = ?")
    .get(id);
  if (!row) return false;
  return Boolean(parseLoadPresetPayload(row.config_json).preserveThinking);
}

/**
 * Lists stored preset names without parsing their configuration payloads.
 *
 * @param table - Preset table whose names are required for uniqueness.
 * @param excludeId - Optional row identifier to omit from the result.
 * @returns Names currently stored in that table.
 */
function listPresetNames(
  table: "load_presets" | "inference_presets" | "system_presets",
  excludeId?: string,
): string[] {
  const rows = excludeId
    ? getDb()
        .query<{ name: string }, [string]>(`SELECT name FROM ${table} WHERE id != ?`)
        .all(excludeId)
    : getDb().query<{ name: string }, []>(`SELECT name FROM ${table}`).all();
  return rows.map((row) => row.name);
}

/**
 * Synchronously loads all saved model load presets from SQLite.
 *
 * @returns Array of hydrated {@link LoadPreset} objects.
 */
function getLoadPresetsSync(): LoadPreset[] {
  const rows = getDb()
    .query<
      {
        id: string;
        name: string;
        model_path: string;
        is_default: number;
        is_readonly: number;
        config_json: string;
        created_at: number;
        updated_at: number;
      },
      []
    >("SELECT * FROM load_presets")
    .all();
  return rows.map((r) => {
    const parsed = parseLoadPresetPayload(r.config_json);
    return {
      id: r.id,
      name: r.name,
      modelPath: r.model_path,
      isDefault: Boolean(r.is_default),
      isReadonly: Boolean(r.is_readonly),
      config: {
        ...createDefaultLoadConfig(parsed.config.modelPath || r.model_path || ""),
        ...parsed.config,
      },
      ...(parsed.chatTemplateOverride !== undefined
        ? { chatTemplateOverride: parsed.chatTemplateOverride }
        : {}),
      ...(parsed.preserveThinking !== undefined
        ? { preserveThinking: parsed.preserveThinking }
        : {}),
      ...(parsed.thinkingTagOverride !== undefined
        ? { thinkingTagOverride: parsed.thinkingTagOverride }
        : {}),
      createdAt: r.created_at,
      updatedAt: r.updated_at,
    };
  });
}

/**
 * Retrieves all saved model load presets from the database.
 *
 * @returns A promise resolving to an array of {@link LoadPreset}.
 */
export async function getLoadPresets(): Promise<LoadPreset[]> {
  return getLoadPresetsSync();
}

/**
 * Synchronously loads all saved inference presets from SQLite.
 *
 * @returns Array of hydrated {@link InferencePreset} objects.
 */
function getInferencePresetsSync(): InferencePreset[] {
  const rows = getDb()
    .query<
      {
        id: string;
        name: string;
        source_model_path: string | null;
        is_default: number;
        config_json: string;
        created_at: number;
        updated_at: number;
      },
      []
    >("SELECT * FROM inference_presets")
    .all();
  return rows.map((r) => {
    const parsed = safeParse<Record<string, unknown>>(r.config_json, {});
    const { preserveThinking: _legacyPreserveThinking, ...config } = parsed;
    const sanitizedSamplers = sanitizeSamplers(config["samplers"]);
    const rawBudgetMsg = config["reasoningBudgetMessage"];
    return {
      ...createDefaultInferenceSampling(),
      ...config,
      samplers: sanitizedSamplers,
      reasoningBudgetMessage:
        typeof rawBudgetMsg === "string" && rawBudgetMsg.length > 0 ? rawBudgetMsg : undefined,
      id: r.id,
      name: r.name,
      sourceModelPath: r.source_model_path || undefined,
      isDefault: Boolean(r.is_default),
      createdAt: r.created_at,
      updatedAt: r.updated_at,
    } as InferencePreset;
  });
}

/**
 * Retrieves all saved inference presets from the database.
 *
 * @returns A promise resolving to an array of {@link InferencePreset}.
 */
export async function getInferencePresets(): Promise<InferencePreset[]> {
  return getInferencePresetsSync();
}

/**
 * Synchronously loads all saved system prompt presets from SQLite.
 *
 * @returns Array of {@link SystemPromptPreset} objects.
 */
function getSystemPresetsSync(): SystemPromptPreset[] {
  const rows = getDb()
    .query<
      { id: string; name: string; content: string; created_at: number; updated_at: number },
      []
    >("SELECT * FROM system_presets")
    .all();
  return rows.map((r) => ({
    id: r.id,
    name: r.name,
    content: r.content,
    createdAt: r.created_at,
    updatedAt: r.updated_at,
  }));
}

/**
 * Retrieves all saved system prompt presets from the database.
 *
 * @returns A promise resolving to an array of {@link SystemPromptPreset}.
 */
export async function getSystemPresets(): Promise<SystemPromptPreset[]> {
  return getSystemPresetsSync();
}

/**
 * Inserts a load preset within the caller's active transaction.
 *
 * @param preset - Load preset to insert.
 * @param options - Optional flags; set `nameAlreadyUnique` when the caller already allocated a unique name in this transaction.
 * @returns No return value.
 */
function insertLoadPresetInTransaction(
  preset: LoadPreset,
  options?: { nameAlreadyUnique?: boolean },
): void {
  const db = getDb();
  let {
    id,
    name,
    isDefault,
    isReadonly,
    modelPath,
    createdAt,
    updatedAt,
    config,
    chatTemplateOverride,
    preserveThinking,
    thinkingTagOverride,
  } = preset;
  if (!id) id = Bun.randomUUIDv7();
  if (!createdAt) createdAt = Date.now();
  if (!updatedAt) updatedAt = createdAt;
  if (!options?.nameAlreadyUnique) {
    name = allocateUniqueName(name, listPresetNames("load_presets"));
  }

  const storedModelPath = modelPath || config.modelPath || "";
  const configJson = serializeLoadPresetPayload({
    config: { ...config, modelPath: storedModelPath },
    ...(chatTemplateOverride !== undefined ? { chatTemplateOverride } : {}),
    ...(preserveThinking !== undefined ? { preserveThinking } : {}),
    ...(thinkingTagOverride !== undefined ? { thinkingTagOverride } : {}),
  });
  if (isDefault) {
    db.query("UPDATE load_presets SET is_default = 0, updated_at = ? WHERE is_default = 1").run(
      updatedAt,
    );
  }
  db.query(
    `INSERT INTO load_presets (id, name, model_path, is_default, is_readonly, config_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
  ).run(
    id,
    name,
    storedModelPath,
    isDefault ? 1 : 0,
    isReadonly ? 1 : 0,
    configJson,
    createdAt,
    updatedAt,
  );
}

/**
 * Persists a new load preset to the database.
 *
 * @param preset - Load preset to persist.
 * @returns A promise that resolves once the preset row has been inserted.
 */
export async function createLoadPreset(preset: LoadPreset): Promise<void> {
  const db = getDb();
  db.transaction(() => {
    insertLoadPresetInTransaction(preset);
  })();
}

export type PresetMutationResult = "updated" | "deleted" | "not_found" | "protected";

/**
 * Updates an existing load preset in the database.
 *
 * Validates the merged configuration whenever `updates.config` is supplied so
 * cross-field invariants such as `specDraftNMin <= specDraftNMax` hold across edits.
 *
 * @param id - Identifier of the preset to update.
 * @param updates - Partial load preset fields to merge into the existing row. `chatTemplateOverride: null` clears the saved Jinja override.
 * @returns `updated`, `not_found`, or `protected` when the preset is read-only.
 */
export async function updateLoadPreset(
  id: string,
  updates: LoadPresetUpdate,
): Promise<Exclude<PresetMutationResult, "deleted">> {
  const db = getDb();
  return db.transaction((): Exclude<PresetMutationResult, "deleted"> => {
    const existing = db
      .query<
        { config_json: string; name: string; model_path: string | null; is_readonly: number },
        [string]
      >("SELECT config_json, name, model_path, is_readonly FROM load_presets WHERE id = ?")
      .get(id);
    if (!existing) return "not_found";
    if (existing.is_readonly) return "protected";
    const currentConfig = parseLoadPresetPayload(existing.config_json);
    const overrideProvided = Object.hasOwn(updates, "chatTemplateOverride");
    const nextOverride =
      !overrideProvided || updates.chatTemplateOverride === undefined
        ? currentConfig.chatTemplateOverride
        : updates.chatTemplateOverride === null
          ? undefined
          : updates.chatTemplateOverride;

    const thinkingOverrideProvided = Object.hasOwn(updates, "thinkingTagOverride");
    let nextThinkingTagOverride = currentConfig.thinkingTagOverride;
    if (thinkingOverrideProvided && updates.thinkingTagOverride !== undefined) {
      if (updates.thinkingTagOverride === null) {
        nextThinkingTagOverride = undefined;
      } else if (isThinkingTagOverride(updates.thinkingTagOverride)) {
        nextThinkingTagOverride = updates.thinkingTagOverride;
      } else {
        throw new PresetValidationError(
          'Load preset field "thinkingTagOverride" must be a valid { openTag, closeTag } object or null.',
        );
      }
    }

    const newModelPath =
      updates.modelPath ?? updates.config?.modelPath ?? existing.model_path ?? "";
    const mergedConfig: ModelLoadConfig = {
      ...currentConfig.config,
      ...(updates.config ?? {}),
      modelPath: newModelPath,
    };

    if (updates.config !== undefined) {
      assertWritableLoadPresetConfig(mergedConfig);
    }

    const newConfigJson = serializeLoadPresetPayload({
      config: mergedConfig,
      ...(nextOverride !== undefined ? { chatTemplateOverride: nextOverride } : {}),
      ...((updates.preserveThinking !== undefined
        ? updates.preserveThinking
        : currentConfig.preserveThinking) !== undefined
        ? {
            preserveThinking:
              updates.preserveThinking !== undefined
                ? updates.preserveThinking
                : currentConfig.preserveThinking,
          }
        : {}),
      ...(nextThinkingTagOverride !== undefined
        ? { thinkingTagOverride: nextThinkingTagOverride }
        : {}),
    });

    const takenLoadNames = listPresetNames("load_presets", id);
    const newName = resolveStoredPresetName(
      updates.name ?? existing.name,
      existing.name,
      takenLoadNames,
    );
    db.query(
      "UPDATE load_presets SET name = ?, model_path = ?, config_json = ?, updated_at = ? WHERE id = ?",
    ).run(newName, newModelPath, newConfigJson, Date.now(), id);
    return "updated";
  })();
}

/**
 * Deletes a mutable load preset.
 *
 * @param id - Identifier of the load preset to remove.
 * @returns A promise that resolves once the delete statement has completed.
 */
export async function deleteLoadPreset(id: string): Promise<PresetMutationResult> {
  const db = getDb();
  return db.transaction((): PresetMutationResult => {
    const existing = db
      .query<{ is_readonly: number }, [string]>("SELECT is_readonly FROM load_presets WHERE id = ?")
      .get(id);
    if (!existing) return "not_found";
    if (existing.is_readonly) return "protected";
    db.query("DELETE FROM load_presets WHERE id = ?").run(id);
    return "deleted";
  })();
}

/**
 * Inserts an inference preset within the caller's active transaction.
 *
 * @param preset - Inference preset to insert.
 * @param options - Optional flags; set `nameAlreadyUnique` when the caller already allocated a unique name in this transaction.
 * @returns No return value.
 */
function insertInferencePresetInTransaction(
  preset: InferencePreset,
  options?: { nameAlreadyUnique?: boolean },
): void {
  const db = getDb();
  let { id, name, sourceModelPath, isDefault, createdAt, updatedAt, ...config } = preset;

  if (!id) id = Bun.randomUUIDv7();
  if (!createdAt) createdAt = Date.now();
  if (!updatedAt) updatedAt = createdAt;
  if (!options?.nameAlreadyUnique) {
    name = allocateUniqueName(name, listPresetNames("inference_presets"));
  }

  const configJson = JSON.stringify(config);
  if (isDefault) {
    db.query(
      "UPDATE inference_presets SET is_default = 0, updated_at = ? WHERE is_default = 1",
    ).run(updatedAt);
  }
  db.query(
    `INSERT INTO inference_presets (id, name, source_model_path, is_default, config_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)`,
  ).run(id, name, sourceModelPath || null, isDefault ? 1 : 0, configJson, createdAt, updatedAt);
}

/**
 * Persists a new inference preset to the database.
 *
 * @param preset - Inference preset to persist.
 * @returns A promise that resolves once the preset row has been inserted.
 */
export async function createInferencePreset(preset: InferencePreset): Promise<void> {
  const db = getDb();
  db.transaction(() => {
    insertInferencePresetInTransaction(preset);
  })();
}

/**
 * Updates an existing inference preset in the database.
 *
 * @param id - Identifier of the inference preset to update.
 * @param updates - Partial inference preset fields to merge into the existing row.
 * @returns A promise that resolves once the preset row has been updated.
 */
export async function updateInferencePreset(
  id: string,
  updates: Partial<InferencePreset>,
): Promise<Exclude<PresetMutationResult, "deleted" | "protected">> {
  const db = getDb();
  return db.transaction((): Exclude<PresetMutationResult, "deleted" | "protected"> => {
    const existingRow = db
      .query<{ config_json: string; name: string }, [string]>(
        "SELECT config_json, name FROM inference_presets WHERE id = ?",
      )
      .get(id);
    if (!existingRow) return "not_found";

    const currentConfig = safeParse<Record<string, unknown>>(existingRow.config_json, {});
    const {
      name,
      sourceModelPath,
      isDefault,
      createdAt,
      updatedAt,
      id: _id,
      ...configUpdates
    } = updates;

    const newConfig: Record<string, unknown> = { ...currentConfig, ...configUpdates };
    if (
      Object.hasOwn(configUpdates, "samplers") &&
      (configUpdates.samplers === null || configUpdates.samplers === undefined)
    ) {
      delete newConfig["samplers"];
    }
    if (
      Object.hasOwn(configUpdates, "reasoningBudgetMessage") &&
      (configUpdates.reasoningBudgetMessage === null ||
        configUpdates.reasoningBudgetMessage === undefined ||
        (typeof configUpdates.reasoningBudgetMessage === "string" &&
          configUpdates.reasoningBudgetMessage.trim().length === 0))
    ) {
      delete newConfig["reasoningBudgetMessage"];
    }

    const takenInferenceNames = listPresetNames("inference_presets", id);
    const newName = resolveStoredPresetName(
      name ?? existingRow.name,
      existingRow.name,
      takenInferenceNames,
    );

    db.query(
      "UPDATE inference_presets SET name = ?, config_json = ?, updated_at = ? WHERE id = ?",
    ).run(newName, JSON.stringify(newConfig), Date.now(), id);
    return "updated";
  })();
}

/**
 * Deletes a mutable inference preset.
 *
 * @param id - Identifier of the inference preset to remove.
 * @returns A promise that resolves once the delete statement has completed.
 */
export async function deleteInferencePreset(id: string): Promise<PresetMutationResult> {
  const db = getDb();
  return db.transaction((): PresetMutationResult => {
    const existing = db
      .query<{ is_default: number }, [string]>(
        "SELECT is_default FROM inference_presets WHERE id = ?",
      )
      .get(id);
    if (!existing) return "not_found";
    if (existing.is_default) return "protected";
    db.query("DELETE FROM inference_presets WHERE id = ?").run(id);
    return "deleted";
  })();
}

/**
 * Persists a new system prompt preset to the database.
 *
 * @param preset - System prompt preset to persist.
 * @returns A promise that resolves once the preset row has been inserted.
 */
export async function createSystemPreset(preset: SystemPromptPreset): Promise<void> {
  const db = getDb();
  db.transaction(() => {
    let { id, name, content, createdAt, updatedAt } = preset;
    if (!id) id = Bun.randomUUIDv7();
    if (!createdAt) createdAt = Date.now();
    if (!updatedAt) updatedAt = createdAt;
    name = allocateUniqueName(name, listPresetNames("system_presets"));

    db.query(
      `INSERT INTO system_presets (id, name, content, created_at, updated_at) VALUES (?, ?, ?, ?, ?)`,
    ).run(id, name, content, createdAt, updatedAt);
  })();
}

/**
 * Updates an existing system prompt preset in the database.
 *
 * @param id - Identifier of the system prompt preset to update.
 * @param updates - Partial system preset fields to merge into the existing row.
 * @returns A promise that resolves once the preset row has been updated.
 */
export async function updateSystemPreset(
  id: string,
  updates: Partial<SystemPromptPreset>,
): Promise<Exclude<PresetMutationResult, "deleted" | "protected">> {
  const db = getDb();
  return db.transaction((): Exclude<PresetMutationResult, "deleted" | "protected"> => {
    const existing = db
      .query<{ id: string; name: string }, [string]>(
        "SELECT id, name FROM system_presets WHERE id = ?",
      )
      .get(id);
    if (!existing) return "not_found";
    const setStmts: string[] = [];
    const args: (string | number)[] = [];
    if (updates.name !== undefined) {
      const taken = listPresetNames("system_presets", id);
      setStmts.push("name = ?");
      args.push(resolveStoredPresetName(updates.name, existing.name, taken));
    }
    if (updates.content !== undefined) {
      setStmts.push("content = ?");
      args.push(updates.content);
    }
    if (setStmts.length === 0) return "updated";

    setStmts.push("updated_at = ?");
    args.push(Date.now());
    args.push(id);

    db.query(`UPDATE system_presets SET ${setStmts.join(", ")} WHERE id = ?`).run(...args);
    return "updated";
  })();
}

/**
 * Deletes a system prompt preset.
 *
 * @param id - Identifier of the system prompt preset to remove.
 * @returns A promise that resolves once the delete statement has completed.
 */
export async function deleteSystemPreset(id: string): Promise<PresetMutationResult> {
  const db = getDb();
  return db.transaction((): PresetMutationResult => {
    const existing = db
      .query<{ id: string }, [string]>("SELECT id FROM system_presets WHERE id = ?")
      .get(id);
    if (!existing) return "not_found";
    db.query("DELETE FROM system_presets WHERE id = ?").run(id);
    return "deleted";
  })();
}

/**
 * Writes a repaired preset name.
 *
 * @param table - Preset table that owns the row.
 * @param id - Row to rename.
 * @param name - Unique name to store.
 * @param updatedAt - Timestamp recorded on the row.
 * @returns No return value.
 */
function writePresetName(
  table: "load_presets" | "inference_presets" | "system_presets",
  id: string,
  name: string,
  updatedAt: number,
): void {
  const db = getDb();
  if (table === "load_presets") {
    db.query("UPDATE load_presets SET name = ?, updated_at = ? WHERE id = ?").run(
      name,
      updatedAt,
      id,
    );
    return;
  }
  if (table === "inference_presets") {
    db.query("UPDATE inference_presets SET name = ?, updated_at = ? WHERE id = ?").run(
      name,
      updatedAt,
      id,
    );
    return;
  }
  db.query("UPDATE system_presets SET name = ?, updated_at = ? WHERE id = ?").run(
    name,
    updatedAt,
    id,
  );
}

/**
 * Renames stored presets onto the unique names assigned for that table.
 *
 * @param table - Preset table to update.
 * @param current - Names currently stored.
 * @param assigned - Names those rows should have.
 * @returns The number of rows renamed.
 */
function persistPresetRenames(
  table: "load_presets" | "inference_presets" | "system_presets",
  current: readonly { id: string; name: string }[],
  assigned: Map<string, string>,
): number {
  const now = Date.now();
  let renamed = 0;
  for (const row of current) {
    const next = assigned.get(row.id);
    if (!next || next === row.name) continue;
    writePresetName(table, row.id, next, now);
    renamed += 1;
  }
  if (renamed > 0) {
    logInfo(`Renamed ${renamed} ${table.replaceAll("_", " ")} so every name is unique.`);
  }
  return renamed;
}

/** Lightweight load-preset metadata projection avoiding `config_json` reads/parsing. */
interface LoadPresetMetaRow {
  id: string;
  name: string;
  modelPath: string | null;
  isDefault: boolean;
  isReadonly: boolean;
  createdAt: number;
}

/** Lightweight inference-preset metadata projection avoiding `config_json` reads/parsing. */
interface InferencePresetMetaRow {
  id: string;
  name: string;
  sourceModelPath: string | null;
  isDefault: boolean;
  createdAt: number;
}

/** Lightweight system-preset metadata projection avoiding `content` reads. */
interface SystemPresetMetaRow {
  id: string;
  name: string;
  createdAt: number;
}

/**
 * Reads lightweight load-preset metadata columns without touching `config_json`.
 *
 * @returns All load-preset metadata rows ordered by creation time.
 */
function listLoadPresetMetaSync(): LoadPresetMetaRow[] {
  const rows = getDb()
    .query<
      {
        id: string;
        name: string;
        model_path: string | null;
        is_default: number;
        is_readonly: number;
        created_at: number;
      },
      []
    >(
      "SELECT id, name, model_path, is_default, is_readonly, created_at FROM load_presets ORDER BY created_at ASC",
    )
    .all();
  return rows.map((row) => ({
    id: row.id,
    name: row.name,
    modelPath: row.model_path,
    isDefault: Boolean(row.is_default),
    isReadonly: Boolean(row.is_readonly),
    createdAt: row.created_at,
  }));
}

/**
 * Reads lightweight inference-preset metadata columns without touching `config_json`.
 *
 * @returns All inference-preset metadata rows ordered by creation time.
 */
function listInferencePresetMetaSync(): InferencePresetMetaRow[] {
  const rows = getDb()
    .query<
      {
        id: string;
        name: string;
        source_model_path: string | null;
        is_default: number;
        created_at: number;
      },
      []
    >(
      "SELECT id, name, source_model_path, is_default, created_at FROM inference_presets ORDER BY created_at ASC",
    )
    .all();
  return rows.map((row) => ({
    id: row.id,
    name: row.name,
    sourceModelPath: row.source_model_path,
    isDefault: Boolean(row.is_default),
    createdAt: row.created_at,
  }));
}

/**
 * Reads lightweight system-preset metadata columns without touching `content`.
 *
 * @returns All system-preset metadata rows ordered by creation time.
 */
function listSystemPresetMetaSync(): SystemPresetMetaRow[] {
  const rows = getDb()
    .query<{ id: string; name: string; created_at: number }, []>(
      "SELECT id, name, created_at FROM system_presets ORDER BY created_at ASC",
    )
    .all();
  return rows.map((row) => ({
    id: row.id,
    name: row.name,
    createdAt: row.created_at,
  }));
}

/**
 * Leaves a single marked default in `rows`, updating both SQLite and the in-memory metadata rows.
 *
 * @param table - Target preset table (`load_presets` or `inference_presets`).
 * @param rows - Lightweight preset metadata rows to normalize in place.
 * @param getBoundPath - Accessor for the row's model binding path.
 * @returns Whether any row remains marked as default.
 */
function collapseDuplicateDefaultsInMeta<
  T extends { id: string; isDefault: boolean; isReadonly?: boolean; createdAt: number },
>(
  table: "load_presets" | "inference_presets",
  rows: readonly T[],
  getBoundPath: (row: T) => string | null | undefined,
): boolean {
  const keeper = preferredDefaultId(
    rows.map((row) => ({
      id: row.id,
      isDefault: row.isDefault,
      ...(row.isReadonly !== undefined ? { isReadonly: row.isReadonly } : {}),
      boundPath: getBoundPath(row),
      createdAt: row.createdAt,
    })),
  );
  if (!keeper) return false;
  const now = Date.now();
  const sql =
    table === "load_presets"
      ? "UPDATE load_presets SET is_default = ?, updated_at = ? WHERE id = ?"
      : "UPDATE inference_presets SET is_default = ?, updated_at = ? WHERE id = ?";
  const update = getDb().prepare(sql);
  for (const row of rows) {
    const should = row.id === keeper;
    if (row.isDefault === should) continue;
    update.run(should ? 1 : 0, now, row.id);
    row.isDefault = should;
  }
  return true;
}

/**
 * Ensures each discovered model has a load preset and an inference preset,
 * and that every name in each preset list is unique.
 *
 * Runs atomically in a single SQLite transaction using lightweight metadata
 * projections (skipping `config_json` and `content` deserialization) and O(1)
 * in-memory path/name sets.
 *
 * @param models - Models discovered during the current model scan.
 * @returns A promise that resolves once missing presets exist and names are unique.
 */
export async function ensureModelDefaultPresets(
  models: import("../../shared/types").ModelEntry[],
): Promise<void> {
  const db = getDb();
  db.transaction(() => {
    const loadMeta = listLoadPresetMetaSync();
    const infMeta = listInferencePresetMetaSync();
    const sysMeta = listSystemPresetMetaSync();

    // 1. Repair legacy / duplicate preset names across all three tables in one pass.
    const assignedLoadNames = assignUniquePresetNames(
      loadMeta.map((preset) => ({
        id: preset.id,
        name: preset.name,
        createdAt: preset.createdAt,
        isReadonly: preset.isReadonly,
        modelPath: preset.modelPath,
      })),
      models,
    );
    persistPresetRenames("load_presets", loadMeta, assignedLoadNames);
    for (const row of loadMeta) {
      const next = assignedLoadNames.get(row.id);
      if (next) row.name = next;
    }

    const assignedInfNames = assignUniquePresetNames(
      infMeta.map((preset) => ({
        id: preset.id,
        name: preset.name,
        createdAt: preset.createdAt,
        isReadonly: false,
        modelPath: preset.sourceModelPath,
      })),
      models,
    );
    persistPresetRenames("inference_presets", infMeta, assignedInfNames);
    for (const row of infMeta) {
      const next = assignedInfNames.get(row.id);
      if (next) row.name = next;
    }

    const assignedSysNames = assignUniquePresetNames(
      sysMeta.map((preset) => ({
        id: preset.id,
        name: preset.name,
        createdAt: preset.createdAt,
        modelPath: null,
      })),
      [],
    );
    persistPresetRenames("system_presets", sysMeta, assignedSysNames);

    // 2. Collapse duplicate default flags using the already-loaded metadata rows.
    let hasDefaultLoad = collapseDuplicateDefaultsInMeta(
      "load_presets",
      loadMeta,
      (row) => row.modelPath,
    );
    let hasDefaultInf = collapseDuplicateDefaultsInMeta(
      "inference_presets",
      infMeta,
      (row) => row.sourceModelPath,
    );

    // 3. Seed missing model-bound load and inference presets in O(N) using sets.
    const catalog = models.filter((model) => !model.metadata?.isDraftModel);
    const catalogLabels = modelOptionLabels(catalog);

    const boundLoadPaths = new Set<string>();
    const usedLoadNameKeys = new Set<string>();
    for (const row of loadMeta) {
      const pathKey = normalizeModelPathKey(row.modelPath);
      if (pathKey) boundLoadPaths.add(pathKey);
      const nameKey = row.name.trim().toLowerCase();
      if (nameKey) usedLoadNameKeys.add(nameKey);
    }

    const boundInfPaths = new Set<string>();
    const usedInfNameKeys = new Set<string>();
    for (const row of infMeta) {
      const pathKey = normalizeModelPathKey(row.sourceModelPath);
      if (pathKey) boundInfPaths.add(pathKey);
      const nameKey = row.name.trim().toLowerCase();
      if (nameKey) usedInfNameKeys.add(nameKey);
    }

    for (const m of models) {
      if (!m.metadata || m.metadata.isDraftModel) continue;

      const modelPathKey = normalizeModelPathKey(m.primaryPath);
      const desiredAutoName = catalogLabels.get(m.primaryPath) ?? m.modelName;

      if (!boundLoadPaths.has(modelPathKey)) {
        const baseConfig = createDefaultLoadConfig(m.primaryPath);
        const now = Date.now();
        const uniqueName = allocateUniqueNameIntoSet(desiredAutoName, usedLoadNameKeys);
        const hasVisionProjector = Boolean(m.mmProjPath || m.metadata.hasVisionEncoder);
        const newLoadPreset: LoadPreset = {
          id: Bun.randomUUIDv7(),
          name: uniqueName,
          modelPath: m.primaryPath,
          isDefault: !hasDefaultLoad,
          isReadonly: false,
          chatTemplateOverride: m.metadata.chatTemplate ?? undefined,
          preserveThinking:
            analyzeTemplateCapabilities(m.metadata.chatTemplate ?? "")?.preserveThinkingDefault ??
            false,
          thinkingTagOverride: detectThinkingConfig(m.metadata.architecture),
          config: {
            ...baseConfig,
            mmProjPath: m.mmProjPath,
            contextSize: seededLoadContextSize(m.metadata.contextLength),
            ...(hasVisionProjector
              ? applyImageTokenBatchFloor(
                  baseConfig.batchSize,
                  baseConfig.microBatchSize,
                  baseConfig.imageMaxTokens,
                  m.metadata.architecture,
                )
              : {}),
          },
          createdAt: now,
          updatedAt: now,
        };
        insertLoadPresetInTransaction(newLoadPreset, { nameAlreadyUnique: true });
        if (modelPathKey) boundLoadPaths.add(modelPathKey);
        if (newLoadPreset.isDefault) hasDefaultLoad = true;
      }

      if (!boundInfPaths.has(modelPathKey)) {
        const hasCoreSamplingParams =
          m.metadata.defaultTemperature !== undefined &&
          m.metadata.defaultTopK !== undefined &&
          m.metadata.defaultTopP !== undefined;
        const now = Date.now();
        const uniqueName = allocateUniqueNameIntoSet(desiredAutoName, usedInfNameKeys);

        const newInfPreset: import("../../shared/types").InferencePreset = {
          id: Bun.randomUUIDv7(),
          name: uniqueName,
          sourceModelPath: m.primaryPath,
          isDefault: !hasDefaultInf,
          ...createDefaultInferenceSampling(),
          temperature: m.metadata.defaultTemperature ?? 0.8,
          topK: m.metadata.defaultTopK ?? 40,
          topP: m.metadata.defaultTopP ?? 0.95,
          minP: m.metadata.defaultMinP ?? (hasCoreSamplingParams ? 0 : 0.05),
          repeatPenalty: m.metadata.defaultRepeatPenalty ?? (hasCoreSamplingParams ? 1.0 : 1.1),
          createdAt: now,
          updatedAt: now,
        };
        insertInferencePresetInTransaction(newInfPreset, { nameAlreadyUnique: true });
        if (modelPathKey) boundInfPaths.add(modelPathKey);
        if (newInfPreset.isDefault) hasDefaultInf = true;
      }
    }
  })();
}
