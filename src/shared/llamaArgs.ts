/**
 * @packageDocumentation
 * Pure llama-server CLI argument builder shared between server process spawning
 * and the Load Preset Editor CLI preview so previewed commands never drift from
 * the actual arguments passed to llama-server.
 */

import { clampVideoFps, DEFAULT_VIDEO_FPS } from "./defaults";
import { applyImageTokenBatchFloor, resolveImageMinTokens } from "./imageTokens";
import { isGemma4Architecture } from "./thinkingTags";
import type { AppSettings, GpuLayersValue, LoraAdapterConfig, ModelLoadConfig } from "./types";

/**
 * Options controlling server-runtime fields appended to {@link buildLlamaServerArgs}.
 */
export interface BuildLlamaServerArgsOptions {
  /** Port llama-server binds to (omitted or placeholder in UI previews). */
  port: number;
  /** GGUF model architecture used for Gemma 4 ubatch floor and `--reasoning on`. */
  architecture?: string | undefined;
  /** Optional attachments root passed as `--media-path`. */
  mediaPath?: string | undefined;
  /** Optional disk KV cache directory passed as `--slot-save-path`. */
  slotSavePath?: string | undefined;
  /**
   * Application log level from settings, mapped to llama-server `--log-verbosity` /
   * `--log-verbose` whenever the load preset does not set an explicit numeric override.
   */
  appLogLevel?: AppSettings["logLevel"] | undefined;
}

/**
 * Resolves the llama-server logging CLI flags from an optional per-preset numeric
 * verbosity override and the application-wide log level.
 *
 * Per `llama-server --help`, `--log-verbosity N` accepts `0` (generic), `1` (error),
 * `2` (warning), `3` (info, default), `4` (trace), and `5` (debug), while
 * `--log-verbose` enables full unbounded diagnostic output. When `appLogLevel` is
 * `"off"`, verbosity is set to `1` (errors only) rather than `--log-disable` so
 * startup crash and port-conflict diagnostics remain readable in boot logs while
 * the application logger suppresses broadcasting.
 *
 * @param presetLogLevel - Optional per-preset `--log-verbosity` override (`0..5`).
 * @param appLogLevel - Optional global application log level from settings.
 * @returns Zero, one, or two CLI tokens to append to the llama-server invocation.
 */
export function resolveLlamaServerLogArgs(
  presetLogLevel: number | undefined,
  appLogLevel?: AppSettings["logLevel"] | undefined,
): readonly string[] {
  if (typeof presetLogLevel === "number" && Number.isFinite(presetLogLevel)) {
    const clamped = Math.min(5, Math.max(0, Math.trunc(presetLogLevel)));
    return ["--log-verbosity", String(clamped)];
  }
  switch (appLogLevel) {
    case "off":
    case "error":
      return ["--log-verbosity", "1"];
    case "warn":
      return ["--log-verbosity", "2"];
    case "info":
      return ["--log-verbosity", "3"];
    case "debug":
      return ["--log-verbosity", "5"];
    case "verbose":
      return ["--log-verbose"];
    default:
      return [];
  }
}

/**
 * Maps the load-preset GPU layer setting onto llama-server's `--n-gpu-layers` value.
 *
 * The documented non-numeric values are `"auto"` (default: delegate layer/MoE
 * placement to `--fit`) and `"all"` (offload every layer). Negative numeric
 * values map to `"all"` for backwards compatibility with legacy `-1` presets.
 *
 * @param gpuLayers - Layer offload setting from the load preset.
 * @returns The CLI argument text (`"auto"`, `"all"`, or a non-negative integer string).
 */
export function gpuLayersArgument(gpuLayers: GpuLayersValue | undefined): string {
  if (gpuLayers === undefined || gpuLayers === "auto") return "auto";
  if (gpuLayers === "all") return "all";
  if (!Number.isFinite(gpuLayers)) return "auto";
  if (gpuLayers < 0) return "all";
  return String(Math.trunc(gpuLayers));
}

/**
 * Returns enabled LoRA adapters with valid non-empty comma-free paths from a load config.
 *
 * @param config - Active or candidate load configuration.
 * @returns Ordered list of enabled adapters to pass to llama-server.
 */
export function resolveEnabledLoraAdapters(config: ModelLoadConfig): LoraAdapterConfig[] {
  const raw = config.loraAdapters;
  if (!Array.isArray(raw) || raw.length === 0) return [];
  const enabled: LoraAdapterConfig[] = [];
  for (const entry of raw) {
    if (!entry || entry.enabled === false) continue;
    const trimmedPath = typeof entry.path === "string" ? entry.path.trim() : "";
    if (!trimmedPath || trimmedPath.includes(",")) continue;
    enabled.push({
      path: trimmedPath,
      scale: typeof entry.scale === "number" && Number.isFinite(entry.scale) ? entry.scale : 1,
      enabled: true,
    });
  }
  return enabled;
}

/**
 * Reports whether enabled LoRA adapters need post-boot scale application via
 * `POST /lora-adapters` (true whenever any adapter scale differs from llama-server's
 * default `1.0`).
 *
 * Using `--lora` + `--lora-init-without-apply` + `POST /lora-adapters` avoids
 * llama-server's `--lora-scaled` parser rejecting Windows drive-letter colons (`C:\...`).
 *
 * @param adapters - Enabled LoRA adapters resolved for the load.
 * @returns `true` when at least one adapter uses a non-default scale.
 */
export function needsPostBootLoraScaleApply(adapters: readonly LoraAdapterConfig[]): boolean {
  return adapters.some((adapter) => Math.abs(adapter.scale - 1) > 1e-6);
}

/**
 * Builds the canonical CLI argument array for llama-server from a {@link ModelLoadConfig}.
 *
 * @param config - Load configuration to translate into CLI flags.
 * @param options - Port, architecture, and optional media path.
 * @returns Ordered array of CLI arguments.
 */
export function buildLlamaServerArgs(
  config: ModelLoadConfig,
  options: BuildLlamaServerArgsOptions,
): readonly string[] {
  const { port, architecture, mediaPath, slotSavePath, appLogLevel } = options;
  const hasActiveMmproj = config.loadMmproj !== false && Boolean(config.mmProjPath?.trim());
  const { batchSize, microBatchSize } = applyImageTokenBatchFloor(
    config.batchSize,
    config.microBatchSize,
    hasActiveMmproj ? config.imageMaxTokens : undefined,
    architecture,
  );
  const args: string[] = [
    "--model",
    config.modelPath,
    "--port",
    String(port),
    "--host",
    "127.0.0.1",
    "--parallel",
    "1",
    "--no-webui",
    ...(isGemma4Architecture(architecture) ? (["--reasoning", "on"] as const) : []),
    "--ctx-size",
    String(config.contextSize),
    ...(config.contextShift ? ["--context-shift"] : ["--no-context-shift"]),
    "--n-gpu-layers",
    gpuLayersArgument(config.gpuLayers),
    ...(config.fit === "on" || config.fit === "off" ? (["--fit", config.fit] as const) : []),
    ...(config.fit !== "off" &&
    typeof config.fitTargetMib === "number" &&
    Number.isFinite(config.fitTargetMib) &&
    Math.trunc(config.fitTargetMib) >= 0
      ? (["--fit-target", String(Math.trunc(config.fitTargetMib))] as const)
      : []),
    ...(typeof config.nCpuFfn === "number" &&
    Number.isFinite(config.nCpuFfn) &&
    Math.trunc(config.nCpuFfn) > 0
      ? (["--n-cpu-ffn", String(Math.trunc(config.nCpuFfn))] as const)
      : []),
    "--threads",
    String(config.threads),
    ...(config.threadsBatch !== undefined ? ["--threads-batch", String(config.threadsBatch)] : []),
    "--batch-size",
    String(batchSize),
    "--ubatch-size",
    String(microBatchSize),
    ...(config.ropeScaling !== "none" ? ["--rope-scaling", config.ropeScaling] : []),
    ...(config.ropeFreqBase > 0 ? ["--rope-freq-base", String(config.ropeFreqBase)] : []),
    ...(config.ropeFreqScale > 0 ? ["--rope-freq-scale", String(config.ropeFreqScale)] : []),
    "--cache-type-k",
    config.kvCacheTypeK,
    "--cache-type-v",
    config.kvCacheTypeV,
  ];

  if (config.contBatching) {
    args.push("--cont-batching");
  } else {
    args.push("--no-cont-batching");
  }

  if (config.flashAttn) {
    args.push("--flash-attn", config.flashAttn);
  }

  if (config.swaFull) {
    args.push("--swa-full");
  }

  if (config.noKvOffload) {
    args.push("--no-kv-offload");
  } else {
    args.push("--kv-offload");
  }

  args.push("--cache-reuse", String(config.cacheReuse ?? 0));
  if (typeof config.cacheRamMib === "number" && Number.isFinite(config.cacheRamMib)) {
    args.push("--cache-ram", String(Math.trunc(config.cacheRamMib)));
  }
  args.push("--ctx-checkpoints", String(config.contextCheckpoints ?? 32));

  if (config.cpuMoe) {
    args.push("--cpu-moe");
  } else if (
    typeof config.nCpuMoe === "number" &&
    Number.isFinite(config.nCpuMoe) &&
    Math.trunc(config.nCpuMoe) > 0
  ) {
    args.push("--n-cpu-moe", String(Math.trunc(config.nCpuMoe)));
  }

  if (
    typeof config.moeCacheMib === "number" &&
    Number.isFinite(config.moeCacheMib) &&
    Math.trunc(config.moeCacheMib) > 0
  ) {
    args.push("--moe-cache-mib", String(Math.trunc(config.moeCacheMib)));
    if (
      typeof config.moeCacheCpuShare === "number" &&
      Number.isFinite(config.moeCacheCpuShare) &&
      config.moeCacheCpuShare > 0
    ) {
      const clampedShare = Math.min(1, Math.max(0, config.moeCacheCpuShare));
      args.push("--moe-cache-cpu-share", String(clampedShare));
    }
  }

  if (config.loadMmproj !== false && config.mmProjPath) {
    args.push("--mmproj", config.mmProjPath);
  }
  const enabledLoras = resolveEnabledLoraAdapters(config);
  if (enabledLoras.length > 0) {
    args.push("--lora", enabledLoras.map((adapter) => adapter.path).join(","));
    if (needsPostBootLoraScaleApply(enabledLoras)) {
      args.push("--lora-init-without-apply");
    }
  }
  if (config.mainGpu !== undefined) {
    args.push("--main-gpu", String(config.mainGpu));
  }
  if (config.tensorSplit && config.tensorSplit.length > 0) {
    args.push("--tensor-split", config.tensorSplit.join(","));
  }
  if (config.mlock && config.noMmap) {
    args.push("--load-mode", "mlock");
  } else if (config.mlock) {
    args.push("--load-mode", "mmap+mlock");
  } else if (config.noMmap) {
    args.push("--load-mode", "none");
  }
  if (config.numa !== undefined) {
    args.push("--numa", config.numa);
  }
  const logArgs = resolveLlamaServerLogArgs(config.logLevel, appLogLevel);
  if (logArgs.length > 0) {
    args.push(...logArgs);
  }
  if (config.seedOverride !== undefined) {
    args.push("--seed", String(config.seedOverride));
  }

  if (config.imageMaxTokens !== undefined) {
    args.push(
      "--image-min-tokens",
      String(resolveImageMinTokens(config.imageMaxTokens, config.imageMinTokens)),
    );
    args.push("--image-max-tokens", String(config.imageMaxTokens));
  }

  args.push("--video-fps", String(clampVideoFps(config.videoFps ?? DEFAULT_VIDEO_FPS)));

  if (config.kvUnified !== undefined) {
    args.push(config.kvUnified ? "--kv-unified" : "--no-kv-unified");
  }

  if (config.specType && config.specType !== "off") {
    args.push("--spec-type", config.specType);
    if (config.specDraftModelPath) {
      args.push("--spec-draft-model", config.specDraftModelPath);
    }
    if (config.specDraftNMax !== undefined) {
      args.push("--spec-draft-n-max", String(config.specDraftNMax));
    }
    if (config.specDraftNMin !== undefined) {
      args.push("--spec-draft-n-min", String(config.specDraftNMin));
    }
    if (config.specDraftPMin !== undefined) {
      args.push("--spec-draft-p-min", String(config.specDraftPMin));
    }
  }

  if (mediaPath) {
    args.push("--media-path", mediaPath);
  }
  if (slotSavePath && config.slotCacheEnabled === true) {
    args.push("--slot-save-path", slotSavePath);
  }

  return args;
}

/**
 * Quotes one CLI argument for readable copy-pasteable shell command previews.
 *
 * @param arg - Raw CLI argument string.
 * @returns The original argument when shell-safe, otherwise double-quoted.
 */
function quotePreviewArg(arg: string): string {
  if (arg.length === 0) return '""';
  if (/[\s"'$`]/.test(arg)) {
    return `"${arg.replace(/["\\]/g, (ch) => (ch === '"' ? '\\"' : ch))}"`;
  }
  return arg;
}

/**
 * Formats an executable name and argument array as a single copy-pasteable command string.
 *
 * @param executable - Binary name or path (defaults to `"llama-server"`).
 * @param args - CLI argument array produced by {@link buildLlamaServerArgs}.
 * @returns Formatted CLI preview string.
 */
export function formatLlamaServerCommand(
  args: readonly string[],
  executable = "llama-server",
): string {
  return [quotePreviewArg(executable), ...args.map(quotePreviewArg)].join(" ");
}
