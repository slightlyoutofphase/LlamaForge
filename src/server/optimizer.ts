/**
 * @packageDocumentation
 * Budget-solving hardware auto-optimizer for llama-server model load presets.
 *
 * Uses exact GGUF tensor-layout breakdowns, hybrid sliding-window / shared-KV
 * attention geometry, live free VRAM / available RAM probes, and physical/P-core
 * CPU topology to solve placement (`-ngl`, `--fit`, `--fit-target`, `--n-cpu-ffn`,
 * `--n-cpu-moe`, `--cpu-moe`, `--moe-cache-mib`), KV cache tiering, context window,
 * RAM prompt-cache caps (`--cache-ram`), and thread counts.
 */

import {
  applyImageTokenBatchFloor,
  DEFAULT_IMAGE_MAX_TOKENS,
  DEFAULT_IMAGE_MIN_TOKENS,
} from "../shared/imageTokens";
import type {
  GgufDisplayMetadata,
  GgufLayerTensorBytes,
  HardwareInfo,
  HardwareOptimizationResult,
  ModelLoadConfig,
  OptimizationExplanation,
  OptimizationGoal,
  OptimizationMemoryBudget,
  OptimizationMmprojTradeoff,
  OptimizationStrategy,
} from "../shared/types";

type ConfirmedGpuBackend = "cuda" | "rocm" | "metal" | "vulkan";
type KvQuantType = ModelLoadConfig["kvCacheTypeK"];

/** 1 MiB in bytes. */
const MIB = 1024 * 1024;
/** 1 GiB in bytes. */
const GIB = 1024 * 1024 * 1024;

/** Smooth, human-friendly context size steps evaluated by the solver. */
const CONTEXT_STEPS: readonly number[] = [
  512, 1024, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072,
  196608, 262144,
];

/** Exact bytes-per-element for each llama-server KV cache quantization format. */
const KV_BYTES_PER_ELEMENT: Record<KvQuantType, number> = {
  f32: 4,
  f16: 2,
  bf16: 2,
  q8_0: 34 / 32,
  q5_1: 24 / 32,
  q5_0: 22 / 32,
  q4_1: 20 / 32,
  q4_0: 18 / 32,
  iq4_nl: 18 / 32,
};

interface KvTier {
  readonly k: KvQuantType;
  readonly v: KvQuantType;
  readonly flashAttn: "on" | "auto";
  readonly rank: number;
  readonly label: string;
}

const KV_TIER_F16: KvTier = { k: "f16", v: "f16", flashAttn: "auto", rank: 0, label: "F16 / F16" };
const KV_TIER_Q8: KvTier = { k: "q8_0", v: "q8_0", flashAttn: "on", rank: 1, label: "Q8_0 / Q8_0" };
const KV_TIER_Q8_Q4: KvTier = {
  k: "q8_0",
  v: "q4_0",
  flashAttn: "on",
  rank: 2,
  label: "Q8_0 / Q4_0",
};
const KV_TIER_Q4: KvTier = { k: "q4_0", v: "q4_0", flashAttn: "on", rank: 3, label: "Q4_0 / Q4_0" };

/** Ordered KV cache fidelity tiers from lossless (`f16`) to maximum compression (`q4_0`). */
const KV_TIERS: readonly KvTier[] = [KV_TIER_F16, KV_TIER_Q8, KV_TIER_Q8_Q4, KV_TIER_Q4];

/**
 * Optional inputs refining {@link analyzeAndOptimizeLoadConfig} and {@link optimizeLoadConfig}.
 */
export interface OptimizeLoadOptions {
  /** Tradeoff profile balancing speed, context length, and KV fidelity (default: `"balanced"`). */
  goal?: OptimizationGoal | undefined;
  /** Desired context window in tokens, or `"auto"` to let the solver choose. */
  targetContextSize?: number | "auto" | undefined;
  /** On-disk byte size of the companion multimodal projector (`--mmproj`), if available. */
  mmprojBytes?: number | undefined;
  /** Whether the companion multimodal projector should be loaded (defaults to `true`). */
  loadMmproj?: boolean | undefined;
  /** Combined on-disk byte size of enabled LoRA adapters. */
  loraBytes?: number | undefined;
  /** On-disk byte size of an active speculative decoding draft model. */
  draftBytes?: number | undefined;
  /** Whether `--swa-full` is enabled (disables bounded sliding-window KV savings). */
  swaFull?: boolean | undefined;
  /** Optional existing preset configuration used to preserve user vision budgets and clear stale fields. */
  currentConfig?: Partial<ModelLoadConfig> | undefined;
  /** Host OS platform override (defaults to `process.platform`; injectable for tests). */
  platform?: NodeJS.Platform | undefined;
}

interface InternalOptimizeOptions extends OptimizeLoadOptions {
  /** Internal guard preventing recursive mmproj tradeoff evaluation. */
  skipMmprojTradeoff?: boolean | undefined;
}

interface ResolvedTensorLayout {
  usedExactTensorLayout: boolean;
  totalModelBytes: number;
  nonLayerBytes: number;
  perLayerEmbeddingBytes: number;
  attentionBytes: number;
  denseFfnBytes: number;
  moeExpertBytes: number;
  perLayer: GgufLayerTensorBytes[];
}

interface KvGeometrySummary {
  fullK: number;
  fullV: number;
  swaK: number;
  swaV: number;
  slidingWindowSize: number;
  fullLayerCount: number;
  swaLayerCount: number;
  sharedKvLayers: number;
}

interface SolvedPlacement {
  strategy: OptimizationStrategy;
  gpuLayers: ModelLoadConfig["gpuLayers"];
  fit: "on" | "off";
  fitTargetMib?: number | undefined;
  nCpuFfn: number;
  cpuMoe: boolean;
  nCpuMoe: number;
  moeCacheMib: number;
  moeCacheCpuShare: number;
  contextSize: number;
  kvTier: KvTier;
  flashAttn: "on" | "off" | "auto";
  vramWeightsBytes: number;
  vramKvCacheBytes: number;
  ramWeightsBytes: number;
  ramKvCacheBytes: number;
  ramCompanionBytes: number;
  usedGpu: boolean;
  targetContextShortfall?: boolean | undefined;
  strategyDetail: string;
}

/**
 * Determines whether a GPU backend represents a confirmed accelerator runtime.
 *
 * @param backend - Backend identifier reported by hardware probing.
 * @returns `true` when the backend can safely be treated as GPU-accelerated.
 */
function isConfirmedGpuBackend(
  backend: HardwareInfo["gpus"][number]["backend"],
): backend is ConfirmedGpuBackend {
  return backend === "cuda" || backend === "rocm" || backend === "metal" || backend === "vulkan";
}

/**
 * Formats a byte quantity into a concise GiB or MiB string for optimizer explanations.
 *
 * @param bytes - Non-negative byte count.
 * @returns Human-readable size string (e.g. `"8.4 GiB"` or `"512 MiB"`).
 */
function formatBytes(bytes: number): string {
  const safe = Math.max(0, bytes);
  if (safe >= GIB) {
    return `${(safe / GIB).toFixed(safe >= 10 * GIB ? 1 : 2)} GiB`;
  }
  return `${Math.round(safe / MIB)} MiB`;
}

/**
 * Formats a context length in tokens cleanly (e.g. `32768` -> `"32k"`, `6144` -> `"6,144"`).
 *
 * @param tokens - Token count.
 * @returns Compact token label.
 */
function formatTokens(tokens: number): string {
  if (tokens >= 1024 && tokens % 1024 === 0) {
    return `${tokens / 1024}k`;
  }
  return tokens.toLocaleString("en-US");
}

/**
 * Resolves full-attention and sliding-window KV dimensions per token from model metadata.
 *
 * Uses exact per-layer geometry when extracted by `ggufReader.ts`, falling back cleanly
 * to standard architecture fields when optimizing against legacy cached metadata or fixtures.
 *
 * @param metadata - Target model GGUF metadata.
 * @returns Normalized KV geometry used for exact cache sizing.
 */
function resolveKvGeometry(metadata: GgufDisplayMetadata): KvGeometrySummary {
  const blockCount = Math.max(0, metadata.blockCount ?? 0);
  const sharedKvLayers = Math.min(blockCount, Math.max(0, metadata.sharedKvLayers ?? 0));
  const slidingWindowSize =
    metadata.slidingWindowSize && metadata.slidingWindowSize > 0 ? metadata.slidingWindowSize : 0;

  if (metadata.kvFullKeyDimsPerToken !== undefined || metadata.kvSwaKeyDimsPerToken !== undefined) {
    const fullK = Math.max(0, metadata.kvFullKeyDimsPerToken ?? 0);
    const fullV = Math.max(0, metadata.kvFullValueDimsPerToken ?? fullK);
    const swaK = Math.max(0, metadata.kvSwaKeyDimsPerToken ?? 0);
    const swaV = Math.max(0, metadata.kvSwaValueDimsPerToken ?? swaK);
    const fullLayerCount = Math.max(0, metadata.fullAttentionLayerCount ?? 0);
    const swaLayerCount = Math.max(0, metadata.swaLayerCount ?? 0);
    return {
      fullK,
      fullV,
      swaK,
      swaV,
      slidingWindowSize,
      fullLayerCount,
      swaLayerCount,
      sharedKvLayers,
    };
  }

  const effectiveBlocks = Math.max(0, blockCount - sharedKvLayers);
  const embeddingLength = Math.max(256, metadata.embeddingLength ?? 4096);
  const headCount = Math.max(1, metadata.attentionHeadCount ?? 1);
  const headCountKv = Math.max(1, metadata.attentionHeadCountKv ?? headCount);
  const defaultHeadDim = embeddingLength / headCount;
  const keyLength =
    metadata.attentionKeyLength && metadata.attentionKeyLength > 0
      ? metadata.attentionKeyLength
      : defaultHeadDim;
  const valueLength =
    metadata.attentionValueLength && metadata.attentionValueLength > 0
      ? metadata.attentionValueLength
      : keyLength;
  const keyLengthSwa =
    metadata.attentionKeyLengthSwa && metadata.attentionKeyLengthSwa > 0
      ? metadata.attentionKeyLengthSwa
      : keyLength;
  const valueLengthSwa =
    metadata.attentionValueLengthSwa && metadata.attentionValueLengthSwa > 0
      ? metadata.attentionValueLengthSwa
      : valueLength;

  if (metadata.fullAttentionLayerCount !== undefined || metadata.swaLayerCount !== undefined) {
    const fullLayerCount = Math.max(0, metadata.fullAttentionLayerCount ?? 0);
    const swaLayerCount = Math.max(0, metadata.swaLayerCount ?? 0);
    return {
      fullK: fullLayerCount * headCountKv * keyLength,
      fullV: fullLayerCount * headCountKv * valueLength,
      swaK: swaLayerCount * headCountKv * keyLengthSwa,
      swaV: swaLayerCount * headCountKv * valueLengthSwa,
      slidingWindowSize,
      fullLayerCount,
      swaLayerCount,
      sharedKvLayers,
    };
  }

  return {
    fullK: effectiveBlocks * headCountKv * keyLength,
    fullV: effectiveBlocks * headCountKv * valueLength,
    swaK: 0,
    swaV: 0,
    slidingWindowSize,
    fullLayerCount: effectiveBlocks,
    swaLayerCount: 0,
    sharedKvLayers,
  };
}

/**
 * Estimates total KV cache memory footprint in bytes for a given context length and
 * K/V quantization formats, accounting for hybrid sliding-window attention (SWA),
 * distinct SWA head dimensions (`key_length_swa`/`value_length_swa`), per-layer
 * `head_count_kv`, and KV-shared layers (`shared_kv_layers`).
 *
 * @param metadata - Target model GGUF metadata.
 * @param contextSize - Context window length in tokens.
 * @param kvTypeK - Quantization type for Key cache.
 * @param kvTypeV - Quantization type for Value cache.
 * @param options - Optional micro-batch size (for SWA cell margin) and `--swa-full` flag.
 * @returns Estimated KV cache footprint in bytes.
 */
export function estimateKvCacheBytes(
  metadata: GgufDisplayMetadata,
  contextSize: number,
  kvTypeK: KvQuantType,
  kvTypeV: KvQuantType,
  options?: {
    microBatchSize?: number | undefined;
    swaFull?: boolean | undefined;
    geom?: KvGeometrySummary | undefined;
  },
): number {
  const safeCtx = Math.max(1, Math.trunc(contextSize));
  const geom = options?.geom ?? resolveKvGeometry(metadata);
  const bytesK = KV_BYTES_PER_ELEMENT[kvTypeK] ?? 2;
  const bytesV = KV_BYTES_PER_ELEMENT[kvTypeV] ?? 2;
  const ubatch = Math.max(1, Math.trunc(options?.microBatchSize ?? 512));

  const swaSpan =
    !options?.swaFull && geom.slidingWindowSize > 0
      ? Math.min(safeCtx, geom.slidingWindowSize + ubatch)
      : safeCtx;

  const fullBytes = safeCtx * (geom.fullK * bytesK + geom.fullV * bytesV);
  const swaBytes = swaSpan * (geom.swaK * bytesK + geom.swaV * bytesV);
  // 4% alignment / cell metadata margin matching ggml backend buffer rounding.
  return Math.ceil((fullBytes + swaBytes) * 1.04);
}

/**
 * Resolves exact per-layer and category tensor byte sizes from GGUF metadata, falling
 * back to an architecture-aware analytical estimate when exact tensor headers are absent.
 *
 * @param metadata - Target model GGUF metadata.
 * @returns Unified tensor layout ready for exact VRAM/RAM placement solving.
 */
function resolveTensorLayout(metadata: GgufDisplayMetadata): ResolvedTensorLayout {
  const blockCount = Math.max(0, metadata.blockCount ?? 0);
  const breakdown = metadata.tensorBreakdown;

  if (breakdown && breakdown.totalBytes > 0) {
    let perLayer: GgufLayerTensorBytes[];
    if (breakdown.perLayer && breakdown.perLayer.length > 0) {
      perLayer = breakdown.perLayer;
    } else if (blockCount > 0) {
      const avg: GgufLayerTensorBytes = {
        attentionBytes: breakdown.attentionBytes / blockCount,
        denseFfnBytes: breakdown.denseFfnBytes / blockCount,
        moeExpertBytes: breakdown.moeExpertBytes / blockCount,
      };
      perLayer = Array.from({ length: blockCount }, () => ({ ...avg }));
    } else {
      perLayer = [];
    }

    return {
      usedExactTensorLayout: true,
      totalModelBytes: breakdown.totalBytes,
      nonLayerBytes: breakdown.nonLayerBytes,
      perLayerEmbeddingBytes: breakdown.perLayerEmbeddingBytes,
      attentionBytes: breakdown.attentionBytes,
      denseFfnBytes: breakdown.denseFfnBytes,
      moeExpertBytes: breakdown.moeExpertBytes,
      perLayer,
    };
  }

  // Analytical fallback when optimizing against cached metadata or synthetic test fixtures.
  // Include a conservative 4% buffer for GGUF quantization/padding variance.
  const totalModelBytes = Math.round(Math.max(0, metadata.fileSizeBytes) * 1.04);
  const nonLayerFraction =
    blockCount > 0 ? Math.min(0.18, Math.max(0.05, 1.5 / (blockCount + 1.5))) : 1;
  const nonLayerBytes = Math.round(totalModelBytes * nonLayerFraction);
  const layersTotalBytes = Math.max(0, totalModelBytes - nonLayerBytes);

  const isMoe = (metadata.expertCount ?? 0) > 1;
  let attentionBytes: number;
  let denseFfnBytes: number;
  let moeExpertBytes: number;

  if (isMoe && metadata.expertCount) {
    const moeShare = Math.min(0.92, Math.max(0.65, 1 - 1 / Math.sqrt(metadata.expertCount)));
    moeExpertBytes = Math.round(layersTotalBytes * moeShare);
    const nonMoeLayerBytes = Math.max(0, layersTotalBytes - moeExpertBytes);
    attentionBytes = Math.round(nonMoeLayerBytes * 0.55);
    denseFfnBytes = Math.max(0, nonMoeLayerBytes - attentionBytes);
  } else {
    moeExpertBytes = 0;
    const emb = metadata.embeddingLength ?? 0;
    const ffn = metadata.feedForwardLength ?? 0;
    const heads = Math.max(1, metadata.attentionHeadCount ?? 1);
    const kvHeads = Math.max(1, metadata.attentionHeadCountKv ?? heads);
    const headDim =
      metadata.attentionKeyLength && metadata.attentionKeyLength > 0
        ? metadata.attentionKeyLength
        : emb > 0
          ? emb / heads
          : 128;

    let denseFfnShare = 0.72;
    if (emb > 0 && ffn > 0) {
      const attnParams = emb * (2 * heads * headDim + 2 * kvHeads * headDim);
      const ffnParams = 3 * emb * ffn;
      const denom = attnParams + ffnParams;
      if (denom > 0) {
        denseFfnShare = Math.min(0.85, Math.max(0.55, ffnParams / denom));
      }
    }
    denseFfnBytes = Math.round(layersTotalBytes * denseFfnShare);
    attentionBytes = Math.max(0, layersTotalBytes - denseFfnBytes);
  }

  const perLayer: GgufLayerTensorBytes[] =
    blockCount > 0
      ? Array.from({ length: blockCount }, () => ({
          attentionBytes: attentionBytes / blockCount,
          denseFfnBytes: denseFfnBytes / blockCount,
          moeExpertBytes: moeExpertBytes / blockCount,
        }))
      : [];

  return {
    usedExactTensorLayout: false,
    totalModelBytes,
    nonLayerBytes,
    perLayerEmbeddingBytes: 0,
    attentionBytes,
    denseFfnBytes,
    moeExpertBytes,
    perLayer,
  };
}

/**
 * Finds the largest context length from {@link CONTEXT_STEPS} (plus `capContext`)
 * whose KV cache fits within `budgetBytes`.
 *
 * @param metadata - Target model GGUF metadata.
 * @param budgetBytes - Maximum bytes available for the KV cache.
 * @param kvTier - Candidate KV cache quantization tier.
 * @param capContext - Upper token ceiling (at most model native context).
 * @param ubatch - Micro-batch size for SWA cache span calculation.
 * @param swaFull - Whether `--swa-full` is enabled.
 * @returns Largest fitting context size in tokens, or `null` when even the smallest step exceeds budget.
 */
function largestFittingContext(
  metadata: GgufDisplayMetadata,
  budgetBytes: number,
  kvTier: KvTier,
  capContext: number,
  ubatch: number,
  swaFull: boolean,
  geom?: KvGeometrySummary,
): number | null {
  if (budgetBytes <= 0 || capContext <= 0) return null;
  const resolvedGeom = geom ?? resolveKvGeometry(metadata);
  const candidates: number[] = [];
  for (const step of CONTEXT_STEPS) {
    if (step <= capContext) candidates.push(step);
  }
  if (candidates.length === 0 || candidates[candidates.length - 1] !== capContext) {
    candidates.push(capContext);
  }
  for (let i = candidates.length - 1; i >= 0; i--) {
    const ctx = candidates[i];
    if (ctx === undefined) continue;
    const needed = estimateKvCacheBytes(metadata, ctx, kvTier.k, kvTier.v, {
      microBatchSize: ubatch,
      swaFull,
      geom: resolvedGeom,
    });
    if (needed <= budgetBytes) return ctx;
  }
  return null;
}

/**
 * Estimates GPU compute/activation scratch buffer plus backend runtime overhead.
 *
 * @param confirmedGpuCount - Number of active accelerator GPUs.
 * @param totalVramBytes - Combined VRAM across confirmed GPUs.
 * @param ubatch - Micro-batch size (`--ubatch-size`).
 * @param embeddingLength - Model embedding dimension.
 * @returns Estimated compute and runtime overhead in bytes.
 */
function estimateGpuComputeBytes(
  confirmedGpuCount: number,
  totalVramBytes: number,
  ubatch: number,
  embeddingLength: number,
): number {
  if (confirmedGpuCount <= 0) return 0;
  const perGpuRuntime = Math.min(
    256 * MIB,
    Math.round((totalVramBytes / confirmedGpuCount) * 0.05),
  );
  const runtimeBytes = perGpuRuntime * confirmedGpuCount;
  const activationBytes = Math.min(
    1024 * MIB,
    Math.max(160 * MIB, Math.round(ubatch * embeddingLength * 4 * 10)),
  );
  return runtimeBytes + activationBytes;
}

/**
 * Computes per-GPU VRAM safety margin (smaller when live `freeVramBytes` already
 * accounts for desktop/OS occupancy, larger when only total VRAM is known).
 *
 * @param confirmedGpus - Confirmed accelerator GPUs.
 * @returns Combined reserve margin in bytes.
 */
function computeVramReserveBytes(confirmedGpus: HardwareInfo["gpus"]): number {
  let reserve = 0;
  for (const gpu of confirmedGpus) {
    const hasLiveFree = typeof gpu.freeVramBytes === "number" && gpu.freeVramBytes >= 0;
    if (hasLiveFree) {
      reserve += Math.min(512 * MIB, Math.max(256 * MIB, Math.round(gpu.vramBytes * 0.03)));
    } else {
      reserve += Math.min(768 * MIB, Math.max(384 * MIB, Math.round(gpu.vramBytes * 0.05)));
    }
  }
  return reserve;
}

/**
 * Computes a tuned `--fit-target` margin in MiB for `--fit on` MoE auto-fitting,
 * reclaiming unnecessarily idle VRAM on 6–16 GiB GPUs while leaving llama-server's
 * 1024 MiB default untouched on >= 24 GiB cards.
 *
 * @param totalVramBytes - Total VRAM across confirmed GPUs.
 * @param goal - Active optimization goal.
 * @returns Tuned `--fit-target` in MiB, or `undefined` to keep llama-server's default (`1024`).
 */
function computeTunedFitTargetMib(
  totalVramBytes: number,
  goal: OptimizationGoal,
): number | undefined {
  if (totalVramBytes >= 22 * GIB) return undefined;
  if (totalVramBytes <= 8.5 * GIB) {
    return goal === "balanced" ? 384 : 320;
  }
  if (totalVramBytes <= 13 * GIB) {
    return goal === "balanced" ? 512 : 384;
  }
  return goal === "balanced" ? 768 : 512;
}

/**
 * Computes normalized integer `--tensor-split` weights proportional to each GPU's
 * available VRAM when multiple confirmed GPUs are present.
 *
 * @param confirmedGpus - Confirmed accelerator GPUs (length >= 2).
 * @returns Array of positive integer split weights summing to roughly 100.
 */
function computeTensorSplit(confirmedGpus: HardwareInfo["gpus"]): number[] | undefined {
  if (confirmedGpus.length < 2) return undefined;
  const effective = confirmedGpus.map((gpu) => {
    const raw =
      typeof gpu.freeVramBytes === "number" && gpu.freeVramBytes > 0
        ? Math.min(gpu.vramBytes, gpu.freeVramBytes)
        : gpu.vramBytes;
    return Math.max(1, raw);
  });
  const total = effective.reduce((acc, v) => acc + v, 0);
  if (total <= 0) return undefined;
  return effective.map((v) => Math.max(1, Math.round((v / total) * 100)));
}

/**
 * Solves optimal generation (`--threads`) and prompt-processing (`--threads-batch`)
 * CPU thread counts from probed physical cores, hybrid P-cores, and logical threads.
 *
 * @param hardware - Host hardware snapshot.
 * @param hasCpuWeights - Whether any model weights run on CPU.
 * @returns Recommended `threads`, optional `threadsBatch`, and a short rationale.
 */
function solveCpuThreads(
  hardware: HardwareInfo,
  hasCpuWeights: boolean,
): { threads: number; threadsBatch?: number | undefined; rationale: string } {
  const logical = Math.max(1, Math.trunc(hardware.cpuThreads || 4));
  const physical =
    hardware.cpuPhysicalCores && hardware.cpuPhysicalCores > 0
      ? Math.min(hardware.cpuPhysicalCores, logical)
      : undefined;
  const perfCores =
    hardware.cpuPerformanceCores &&
    hardware.cpuPerformanceCores > 0 &&
    physical !== undefined &&
    hardware.cpuPerformanceCores < physical
      ? hardware.cpuPerformanceCores
      : undefined;

  let threads: number;
  let threadsBatch: number | undefined;
  let rationale: string;

  if (perfCores !== undefined) {
    threads = Math.max(1, perfCores);
    if (hasCpuWeights && physical !== undefined && physical > threads) {
      threadsBatch = Math.min(32, physical);
      rationale = `Pinned decode to ${threads} P-cores to avoid E-core stalls; prompt prefill uses all ${threadsBatch} physical cores.`;
    } else {
      rationale = `Matched ${threads} high-performance CPU P-cores (hybrid CPU detected).`;
    }
  } else if (physical !== undefined) {
    threads = physical <= 4 ? Math.max(1, physical - 1) : Math.min(32, physical);
    if (hasCpuWeights && physical > threads) {
      threadsBatch = physical;
    }
    rationale = `Matched ${threads} physical CPU core${threads === 1 ? "" : "s"} (${physical} physical / ${logical} logical) to avoid SMT contention.`;
  } else {
    threads = logical >= 8 ? Math.min(32, Math.floor(logical / 2)) : Math.max(1, logical - 1);
    rationale = `Estimated ${threads} physical compute thread${threads === 1 ? "" : "s"} from ${logical} logical CPU threads.`;
  }

  return {
    threads,
    ...(threadsBatch !== undefined && threadsBatch !== threads ? { threadsBatch } : {}),
    rationale,
  };
}

/**
 * Evaluates full GPU offload (`-ngl -1`) against the available VRAM budget and goal.
 *
 * @returns A solved placement if full GPU offload satisfies the goal/target, or `null`.
 */
function trySolveFullGpu(params: {
  metadata: GgufDisplayMetadata;
  layout: ResolvedTensorLayout;
  usableVram: number;
  goal: OptimizationGoal;
  explicitCtx: number | undefined;
  maxAllowedContext: number;
  ubatch: number;
  swaFull: boolean;
}): SolvedPlacement | null {
  const { metadata, layout, usableVram, goal, explicitCtx, maxAllowedContext, ubatch, swaFull } =
    params;
  const vramAfterWeights = usableVram - layout.totalModelBytes;
  if (vramAfterWeights <= 0) return null;

  if (explicitCtx !== undefined) {
    for (const tier of KV_TIERS) {
      const kvBytes = estimateKvCacheBytes(metadata, explicitCtx, tier.k, tier.v, {
        microBatchSize: ubatch,
        swaFull,
      });
      if (kvBytes <= vramAfterWeights) {
        return {
          strategy: "full_gpu",
          gpuLayers: -1,
          fit: "off",
          nCpuFfn: 0,
          cpuMoe: false,
          nCpuMoe: 0,
          moeCacheMib: 0,
          moeCacheCpuShare: 0,
          contextSize: explicitCtx,
          kvTier: tier,
          flashAttn: tier.flashAttn,
          vramWeightsBytes: layout.totalModelBytes,
          vramKvCacheBytes: kvBytes,
          ramWeightsBytes: 0,
          ramKvCacheBytes: 0,
          ramCompanionBytes: 0,
          usedGpu: true,
          strategyDetail: `All layers (${formatBytes(layout.totalModelBytes)}) + ${formatTokens(explicitCtx)} ${tier.label} KV fit cleanly in VRAM.`,
        };
      }
    }
    return null;
  }

  const autoCap =
    goal === "max_context"
      ? Math.min(maxAllowedContext, 262144)
      : goal === "max_speed"
        ? Math.min(maxAllowedContext, 32768)
        : Math.min(maxAllowedContext, 65536);

  const f16 = {
    tier: KV_TIER_F16,
    ctx: largestFittingContext(metadata, vramAfterWeights, KV_TIER_F16, autoCap, ubatch, swaFull),
  };
  const q8 = {
    tier: KV_TIER_Q8,
    ctx: largestFittingContext(metadata, vramAfterWeights, KV_TIER_Q8, autoCap, ubatch, swaFull),
  };
  const q8q4 = {
    tier: KV_TIER_Q8_Q4,
    ctx: largestFittingContext(metadata, vramAfterWeights, KV_TIER_Q8_Q4, autoCap, ubatch, swaFull),
  };
  const q4 = {
    tier: KV_TIER_Q4,
    ctx: largestFittingContext(metadata, vramAfterWeights, KV_TIER_Q4, autoCap, ubatch, swaFull),
  };
  const tierResults = [f16, q8, q8q4, q4];

  /**
   * Prevents downgrading KV fidelity when a higher-fidelity tier already achieves
   * at least the same context size (e.g. due to discrete `CONTEXT_STEPS`).
   */
  const upgradeTie = (candidate: { tier: KvTier; ctx: number }): { tier: KvTier; ctx: number } => {
    for (const entry of tierResults) {
      if (
        entry.tier.rank < candidate.tier.rank &&
        entry.ctx !== null &&
        entry.ctx >= candidate.ctx
      ) {
        return { tier: entry.tier, ctx: candidate.ctx };
      }
    }
    return candidate;
  };

  let chosen: { tier: KvTier; ctx: number } | null = null;

  if (goal === "max_context") {
    let bestCtx = 0;
    for (const entry of tierResults) {
      if (entry.ctx !== null && entry.ctx > bestCtx) {
        bestCtx = entry.ctx;
        chosen = { tier: entry.tier, ctx: entry.ctx };
      }
    }
  } else if (goal === "max_speed") {
    const speedFloor = Math.min(maxAllowedContext, 8192);
    const minViable = Math.min(maxAllowedContext, 4096);
    if (f16.ctx !== null && f16.ctx >= speedFloor) {
      chosen = { tier: f16.tier, ctx: Math.min(f16.ctx, Math.min(maxAllowedContext, 16384)) };
    } else if (q8.ctx !== null && q8.ctx >= speedFloor) {
      chosen = upgradeTie({
        tier: q8.tier,
        ctx: Math.min(q8.ctx, Math.min(maxAllowedContext, 16384)),
      });
    } else if (q8q4.ctx !== null && q8q4.ctx >= minViable) {
      chosen = upgradeTie({ tier: q8q4.tier, ctx: q8q4.ctx });
    } else if (q4.ctx !== null && q4.ctx >= minViable) {
      chosen = upgradeTie({ tier: q4.tier, ctx: q4.ctx });
    } else if (q4.ctx !== null && maxAllowedContext < 4096) {
      chosen = upgradeTie({ tier: q4.tier, ctx: q4.ctx });
    }
  } else {
    // Balanced: preserve lossless F16 when >= 32k (or full native context) already fits;
    // otherwise step smoothly to Q8_0/Q8_0 -> Q8_0/Q4_0 -> Q4_0/Q4_0 only when doing so unlocks context.
    const softTarget = Math.min(maxAllowedContext, 32768);
    const goodFloor = Math.min(maxAllowedContext, 8192);
    const minViable = Math.min(maxAllowedContext, 4096);
    if (f16.ctx !== null && f16.ctx >= softTarget) {
      chosen = { tier: f16.tier, ctx: f16.ctx };
    } else if (q8.ctx !== null && q8.ctx >= goodFloor) {
      chosen = upgradeTie({ tier: q8.tier, ctx: q8.ctx });
    } else if (q8q4.ctx !== null && q8q4.ctx >= goodFloor) {
      chosen = upgradeTie({ tier: q8q4.tier, ctx: q8q4.ctx });
    } else if (q4.ctx !== null && q4.ctx >= minViable) {
      chosen = upgradeTie({ tier: q4.tier, ctx: q4.ctx });
    } else if (q8.ctx !== null && q8.ctx >= minViable) {
      chosen = upgradeTie({ tier: q8.tier, ctx: q8.ctx });
    } else if (f16.ctx !== null && f16.ctx >= minViable) {
      chosen = { tier: f16.tier, ctx: f16.ctx };
    } else if (q4.ctx !== null && maxAllowedContext < 4096) {
      chosen = upgradeTie({ tier: q4.tier, ctx: q4.ctx });
    }
  }

  if (!chosen) return null;

  const kvBytes = estimateKvCacheBytes(metadata, chosen.ctx, chosen.tier.k, chosen.tier.v, {
    microBatchSize: ubatch,
    swaFull,
  });

  return {
    strategy: "full_gpu",
    gpuLayers: -1,
    fit: "off",
    nCpuFfn: 0,
    cpuMoe: false,
    nCpuMoe: 0,
    moeCacheMib: 0,
    moeCacheCpuShare: 0,
    contextSize: chosen.ctx,
    kvTier: chosen.tier,
    flashAttn: chosen.tier.flashAttn,
    vramWeightsBytes: layout.totalModelBytes,
    vramKvCacheBytes: kvBytes,
    ramWeightsBytes: 0,
    ramKvCacheBytes: 0,
    ramCompanionBytes: 0,
    usedGpu: true,
    strategyDetail: `Full GPU offload (${formatBytes(layout.totalModelBytes)}) with ${formatTokens(chosen.ctx)} ${chosen.tier.label} KV cache.`,
  };
}

/**
 * Solves MoE placement when a Mixture-of-Experts model exceeds GPU VRAM:
 * uses `--n-gpu-layers auto --fit on` (with tuned `--fit-target`) for `balanced`/`max_context`,
 * and evaluates explicit `--n-cpu-moe` or `--cpu-moe --moe-cache-mib` for `max_speed`.
 *
 * @returns Solved MoE placement.
 */
function solveMoeOffload(params: {
  metadata: GgufDisplayMetadata;
  layout: ResolvedTensorLayout;
  usableVram: number;
  vramTotalBytes: number;
  ramAvailableBytes: number;
  goal: OptimizationGoal;
  explicitCtx: number | undefined;
  maxAllowedContext: number;
  ubatch: number;
  swaFull: boolean;
}): SolvedPlacement | null {
  const {
    metadata,
    layout,
    usableVram,
    vramTotalBytes,
    goal,
    explicitCtx,
    maxAllowedContext,
    ubatch,
    swaFull,
  } = params;
  if (usableVram < GIB) return null;
  const blockCount = layout.perLayer.length;
  const nonMoeBytes = layout.nonLayerBytes + layout.attentionBytes + layout.denseFfnBytes;
  const vramAfterNonMoe = usableVram - nonMoeBytes;
  const fitTargetMib = computeTunedFitTargetMib(vramTotalBytes, goal);

  let chosenTier: KvTier = KV_TIER_Q8; // Q8_0/Q8_0 default for MoE
  let chosenCtx = Math.min(maxAllowedContext, 8192);
  let targetContextShortfall = false;

  const kvAllowanceBytes =
    vramAfterNonMoe > 0
      ? goal === "max_context"
        ? vramAfterNonMoe * 0.85
        : goal === "max_speed"
          ? vramAfterNonMoe * 0.35
          : vramAfterNonMoe * 0.45
      : Math.max(0, usableVram * 0.35);

  if (explicitCtx !== undefined) {
    const hardKvCap = vramAfterNonMoe > 0 ? vramAfterNonMoe : usableVram * 0.5;
    let matched = false;
    for (const tier of KV_TIERS) {
      const needed = estimateKvCacheBytes(metadata, explicitCtx, tier.k, tier.v, {
        microBatchSize: ubatch,
        swaFull,
      });
      if (needed <= hardKvCap) {
        chosenTier = tier;
        chosenCtx = explicitCtx;
        matched = true;
        break;
      }
    }
    if (!matched) {
      const maxFit = largestFittingContext(
        metadata,
        hardKvCap,
        KV_TIER_Q4,
        explicitCtx,
        ubatch,
        swaFull,
      );
      chosenTier = KV_TIER_Q4;
      chosenCtx = maxFit ?? Math.min(maxAllowedContext, 512);
      targetContextShortfall = chosenCtx < explicitCtx;
    }
  } else if (goal === "max_context") {
    const cap = Math.min(maxAllowedContext, 262144);
    let bestCtx = 0;
    for (const tier of KV_TIERS) {
      const ctx = largestFittingContext(metadata, kvAllowanceBytes, tier, cap, ubatch, swaFull);
      if (ctx !== null && ctx > bestCtx) {
        bestCtx = ctx;
        chosenTier = tier;
        chosenCtx = ctx;
      }
    }
    if (bestCtx === 0) {
      chosenTier = KV_TIER_Q4;
      chosenCtx = Math.min(maxAllowedContext, 1024);
    }
  } else if (goal === "max_speed") {
    const cap = Math.min(maxAllowedContext, 16384);
    const q8Ctx = largestFittingContext(
      metadata,
      kvAllowanceBytes,
      KV_TIER_Q8,
      cap,
      ubatch,
      swaFull,
    );
    if (q8Ctx !== null && q8Ctx >= Math.min(maxAllowedContext, 4096)) {
      chosenTier = KV_TIER_Q8;
      chosenCtx = q8Ctx;
    } else {
      const q8q4Ctx = largestFittingContext(
        metadata,
        Math.max(kvAllowanceBytes, vramAfterNonMoe * 0.5),
        KV_TIER_Q8_Q4,
        cap,
        ubatch,
        swaFull,
      );
      if (q8q4Ctx !== null) {
        chosenTier = KV_TIER_Q8_Q4;
        chosenCtx = q8q4Ctx;
      } else {
        chosenTier = KV_TIER_Q4;
        chosenCtx =
          largestFittingContext(
            metadata,
            Math.max(kvAllowanceBytes, vramAfterNonMoe * 0.65),
            KV_TIER_Q4,
            cap,
            ubatch,
            swaFull,
          ) ?? Math.min(maxAllowedContext, 1024);
      }
    }
  } else {
    // Balanced MoE
    const cap = Math.min(maxAllowedContext, 32768);
    const q8Ctx = largestFittingContext(
      metadata,
      kvAllowanceBytes,
      KV_TIER_Q8,
      cap,
      ubatch,
      swaFull,
    );
    if (q8Ctx !== null && q8Ctx >= Math.min(maxAllowedContext, 8192)) {
      chosenTier = KV_TIER_Q8;
      chosenCtx = q8Ctx;
    } else {
      const relaxedBudget = vramAfterNonMoe > 0 ? vramAfterNonMoe * 0.6 : usableVram * 0.4;
      const q8Relaxed = largestFittingContext(
        metadata,
        relaxedBudget,
        KV_TIER_Q8,
        cap,
        ubatch,
        swaFull,
      );
      if (q8Relaxed !== null && q8Relaxed >= Math.min(maxAllowedContext, 4096)) {
        chosenTier = KV_TIER_Q8;
        chosenCtx = q8Relaxed;
      } else {
        const q8q4Ctx = largestFittingContext(
          metadata,
          relaxedBudget,
          KV_TIER_Q8_Q4,
          cap,
          ubatch,
          swaFull,
        );
        if (q8q4Ctx !== null && q8q4Ctx >= Math.min(maxAllowedContext, 4096)) {
          chosenTier = KV_TIER_Q8_Q4;
          chosenCtx = q8q4Ctx;
        } else {
          const q4Ctx = largestFittingContext(
            metadata,
            relaxedBudget,
            KV_TIER_Q4,
            cap,
            ubatch,
            swaFull,
          );
          if (q4Ctx !== null && q4Ctx >= Math.min(maxAllowedContext, 4096)) {
            chosenTier = KV_TIER_Q4;
            chosenCtx = q4Ctx;
          } else if (q8Relaxed !== null && q8Relaxed >= (q4Ctx ?? 0)) {
            chosenTier = KV_TIER_Q8;
            chosenCtx = q8Relaxed;
          } else if (q8q4Ctx !== null && q8q4Ctx >= (q4Ctx ?? 0)) {
            chosenTier = KV_TIER_Q8_Q4;
            chosenCtx = q8q4Ctx;
          } else {
            chosenTier = KV_TIER_Q4;
            chosenCtx = q4Ctx ?? Math.min(maxAllowedContext, 512);
          }
        }
      }
    }
  }

  const kvBytes = estimateKvCacheBytes(metadata, chosenCtx, chosenTier.k, chosenTier.v, {
    microBatchSize: ubatch,
    swaFull,
  });

  // Compute how many suffix MoE expert layers fit in remaining VRAM after non-MoE weights + KV.
  const spareVramForExperts = Math.max(0, vramAfterNonMoe - kvBytes);
  let gpuExpertLayers = 0;
  let gpuExpertBytes = 0;
  for (let i = blockCount - 1; i >= 0; i--) {
    const layerExperts = layout.perLayer[i]?.moeExpertBytes ?? 0;
    if (gpuExpertBytes + layerExperts <= spareVramForExperts) {
      gpuExpertBytes += layerExperts;
      gpuExpertLayers += 1;
    } else {
      break;
    }
  }
  const nCpuMoe = Math.max(0, blockCount - gpuExpertLayers);
  const cpuExpertBytes = Math.max(0, layout.moeExpertBytes - gpuExpertBytes);

  // If every expert layer actually fits in VRAM alongside non-MoE weights and KV,
  // return clean full GPU offload rather than falling into --cpu-moe or zero-spill auto-fit.
  if (blockCount > 0 && nCpuMoe === 0 && vramAfterNonMoe >= layout.moeExpertBytes + kvBytes) {
    return {
      strategy: "full_gpu",
      gpuLayers: -1,
      fit: "off",
      nCpuFfn: 0,
      cpuMoe: false,
      nCpuMoe: 0,
      moeCacheMib: 0,
      moeCacheCpuShare: 0,
      contextSize: chosenCtx,
      kvTier: chosenTier,
      flashAttn: chosenTier.flashAttn,
      vramWeightsBytes: layout.totalModelBytes,
      vramKvCacheBytes: kvBytes,
      ramWeightsBytes: 0,
      ramKvCacheBytes: 0,
      ramCompanionBytes: 0,
      usedGpu: true,
      ...(targetContextShortfall ? { targetContextShortfall: true } : {}),
      strategyDetail: `Full GPU offload (${formatBytes(layout.totalModelBytes)}) with ${formatTokens(chosenCtx)} ${chosenTier.label} KV cache.`,
    };
  }

  // Max-speed mode: use explicit --n-cpu-moe or --cpu-moe + --moe-cache-mib when non-MoE + KV fit cleanly.
  if (goal === "max_speed" && vramAfterNonMoe > kvBytes && blockCount > 0) {
    if (gpuExpertLayers >= 2 && nCpuMoe > 0 && nCpuMoe < blockCount) {
      const leftoverForCache = Math.max(0, spareVramForExperts - gpuExpertBytes);
      const cacheMib =
        leftoverForCache >= 512 * MIB ? Math.floor(leftoverForCache / MIB / 128) * 128 : 0;
      const cacheBytes = cacheMib * MIB;
      return {
        strategy: "moe_explicit_offload",
        gpuLayers: -1,
        fit: "off",
        nCpuFfn: 0,
        cpuMoe: false,
        nCpuMoe,
        moeCacheMib: cacheMib,
        moeCacheCpuShare: cacheMib > 0 ? 0.25 : 0,
        contextSize: chosenCtx,
        kvTier: chosenTier,
        flashAttn: chosenTier.flashAttn,
        vramWeightsBytes: nonMoeBytes + gpuExpertBytes + cacheBytes,
        vramKvCacheBytes: kvBytes,
        ramWeightsBytes: cpuExpertBytes,
        ramKvCacheBytes: 0,
        ramCompanionBytes: 0,
        usedGpu: true,
        ...(targetContextShortfall ? { targetContextShortfall: true } : {}),
        strategyDetail:
          cacheMib > 0
            ? `Explicit MoE placement: kept all attention/KV + top ${gpuExpertLayers} expert layers on GPU (--n-cpu-moe ${nCpuMoe}) plus a ${cacheMib} MiB hot expert cache.`
            : `Explicit MoE placement: kept all attention/KV + top ${gpuExpertLayers} of ${blockCount} expert layers on GPU (--n-cpu-moe ${nCpuMoe}).`,
      };
    }

    if (nCpuMoe > 0 && spareVramForExperts >= 1024 * MIB) {
      const cacheMib = Math.floor(spareVramForExperts / MIB / 128) * 128;
      const cacheBytes = cacheMib * MIB;
      return {
        strategy: "moe_explicit_offload",
        gpuLayers: -1,
        fit: "off",
        nCpuFfn: 0,
        cpuMoe: true,
        nCpuMoe: 0,
        moeCacheMib: cacheMib,
        moeCacheCpuShare: 0.25,
        contextSize: chosenCtx,
        kvTier: chosenTier,
        flashAttn: chosenTier.flashAttn,
        vramWeightsBytes: nonMoeBytes + cacheBytes,
        vramKvCacheBytes: kvBytes,
        ramWeightsBytes: layout.moeExpertBytes,
        ramKvCacheBytes: 0,
        ramCompanionBytes: 0,
        usedGpu: true,
        ...(targetContextShortfall ? { targetContextShortfall: true } : {}),
        strategyDetail: `Explicit MoE GPU cache: kept all attention/KV on GPU with routed experts in RAM (--cpu-moe) and a ${cacheMib} MiB dynamic GPU expert cache.`,
      };
    }
  }

  // Default balanced / max_context MoE strategy: delegate exact tensor spilling to llama-server's --fit solver.
  const estGpuWeights =
    vramAfterNonMoe > 0
      ? nonMoeBytes + gpuExpertBytes
      : Math.max(0, Math.min(nonMoeBytes, usableVram - kvBytes));
  const estRamWeights = Math.max(0, layout.totalModelBytes - estGpuWeights);

  return {
    strategy: "moe_auto_fit",
    gpuLayers: "auto",
    fit: "on",
    ...(fitTargetMib !== undefined ? { fitTargetMib } : {}),
    nCpuFfn: 0,
    cpuMoe: false,
    nCpuMoe: 0,
    moeCacheMib: 0,
    moeCacheCpuShare: 0,
    contextSize: chosenCtx,
    kvTier: chosenTier,
    flashAttn: chosenTier.flashAttn,
    vramWeightsBytes: estGpuWeights,
    vramKvCacheBytes: kvBytes,
    ramWeightsBytes: estRamWeights,
    ramKvCacheBytes: 0,
    ramCompanionBytes: 0,
    usedGpu: true,
    ...(targetContextShortfall ? { targetContextShortfall: true } : {}),
    strategyDetail:
      vramAfterNonMoe > 0
        ? `MoE Auto-Fit keeps attention, shared weights, and KV cache on GPU while spilling ~${formatBytes(estRamWeights)} of routed experts to RAM.`
        : `MoE Auto-Fit offloads ~${formatBytes(estGpuWeights)} to GPU and spills the remaining ~${formatBytes(estRamWeights)} (routed experts and overflow layers) to RAM.`,
  };
}

/**
 * Evaluates `--n-cpu-ffn N` placement for dense models that exceed VRAM while their
 * attention + non-layer weights + KV cache still fit completely on GPU.
 *
 * @returns Solved `dense_n_cpu_ffn` placement, or `null` when attention + KV exceed VRAM.
 */
function trySolveDenseNCpuFfn(params: {
  metadata: GgufDisplayMetadata;
  layout: ResolvedTensorLayout;
  usableVram: number;
  goal: OptimizationGoal;
  explicitCtx: number | undefined;
  maxAllowedContext: number;
  ubatch: number;
  swaFull: boolean;
}): SolvedPlacement | null {
  const { metadata, layout, usableVram, goal, explicitCtx, maxAllowedContext, ubatch, swaFull } =
    params;
  const blockCount = layout.perLayer.length;
  if (blockCount <= 0 || layout.denseFfnBytes <= 0) return null;

  const baseGpuBytes = layout.nonLayerBytes + layout.attentionBytes;
  const budgetForFfnAndKv = usableVram - baseGpuBytes;
  if (budgetForFfnAndKv <= 0) return null;

  let chosenTier: KvTier | null = null;
  let chosenCtx: number | null = null;

  if (explicitCtx !== undefined) {
    // Dense weights already overflow VRAM here, so start at Q8_0 rather than letting F16 KV starve GPU FFN layers.
    for (const tier of KV_TIERS.slice(1)) {
      const kvBytes = estimateKvCacheBytes(metadata, explicitCtx, tier.k, tier.v, {
        microBatchSize: ubatch,
        swaFull,
      });
      if (kvBytes <= budgetForFfnAndKv) {
        chosenTier = tier;
        chosenCtx = explicitCtx;
        break;
      }
    }
    if (!chosenTier || chosenCtx === null) return null;
  } else if (goal === "max_context") {
    const kvBudget = budgetForFfnAndKv * 0.78;
    const cap = Math.min(maxAllowedContext, 131072);
    let bestCtx = 0;
    for (const tier of KV_TIERS) {
      const ctx = largestFittingContext(metadata, kvBudget, tier, cap, ubatch, swaFull);
      if (ctx !== null && ctx > bestCtx) {
        bestCtx = ctx;
        chosenTier = tier;
        chosenCtx = ctx;
      }
    }
    if (!chosenTier || chosenCtx === null) return null;
  } else {
    const kvShare = goal === "max_speed" ? 0.35 : 0.45;
    const cap =
      goal === "max_speed" ? Math.min(maxAllowedContext, 8192) : Math.min(maxAllowedContext, 16384);
    const preferredBudget = budgetForFfnAndKv * kvShare;
    const floorCtx = Math.min(maxAllowedContext, 4096);

    for (const tier of KV_TIERS.slice(1)) {
      const ctx = largestFittingContext(metadata, preferredBudget, tier, cap, ubatch, swaFull);
      if (ctx !== null && ctx >= floorCtx) {
        chosenTier = tier;
        chosenCtx = ctx;
        break;
      }
    }
    if (!chosenTier || chosenCtx === null) {
      // Relax KV share if model is tight so we still preserve a practical context window.
      for (const tier of KV_TIERS.slice(1)) {
        const ctx = largestFittingContext(
          metadata,
          budgetForFfnAndKv * 0.85,
          tier,
          cap,
          ubatch,
          swaFull,
        );
        if (ctx !== null && ctx >= Math.min(maxAllowedContext, 2048)) {
          chosenTier = tier;
          chosenCtx = ctx;
          break;
        }
      }
    }
    if (!chosenTier || chosenCtx === null) return null;
  }

  const kvBytes = estimateKvCacheBytes(metadata, chosenCtx, chosenTier.k, chosenTier.v, {
    microBatchSize: ubatch,
    swaFull,
  });
  const vramForFfn = Math.max(0, budgetForFfnAndKv - kvBytes);

  // `--n-cpu-ffn N` keeps the first N layers' FFN on CPU and the remaining suffix on GPU.
  let gpuFfnLayers = 0;
  let gpuFfnBytes = 0;
  for (let i = blockCount - 1; i >= 0; i--) {
    const layerFfn = layout.perLayer[i]?.denseFfnBytes ?? 0;
    if (gpuFfnBytes + layerFfn <= vramForFfn) {
      gpuFfnBytes += layerFfn;
      gpuFfnLayers += 1;
    } else {
      break;
    }
  }

  const nCpuFfn = Math.max(0, blockCount - gpuFfnLayers);
  if (nCpuFfn <= 0) return null; // Everything fits; handled by full_gpu

  const cpuFfnBytes = Math.max(0, layout.denseFfnBytes - gpuFfnBytes);

  return {
    strategy: "dense_n_cpu_ffn",
    gpuLayers: -1,
    fit: "off",
    nCpuFfn,
    cpuMoe: false,
    nCpuMoe: 0,
    moeCacheMib: 0,
    moeCacheCpuShare: 0,
    contextSize: chosenCtx,
    kvTier: chosenTier,
    flashAttn: chosenTier.flashAttn,
    vramWeightsBytes: baseGpuBytes + gpuFfnBytes,
    vramKvCacheBytes: kvBytes,
    ramWeightsBytes: cpuFfnBytes,
    ramKvCacheBytes: 0,
    ramCompanionBytes: 0,
    usedGpu: true,
    strategyDetail: `Kept 100% of attention and KV cache on GPU while offloading the first ${nCpuFfn} of ${blockCount} dense FFN blocks to CPU (--n-cpu-ffn ${nCpuFfn}).`,
  };
}

/**
 * Solves layer-by-layer partial GPU offload (`0 < gpuLayers < blockCount`) when a
 * dense model is far larger than VRAM (e.g. a 70B model on a 16–24 GiB card).
 *
 * Reserves per-layer KV cache before counting layers so context never collapses.
 *
 * @returns Solved `dense_partial_gpu` placement, or `null` when not even 1 layer fits.
 */
function trySolveDensePartialGpu(params: {
  metadata: GgufDisplayMetadata;
  layout: ResolvedTensorLayout;
  usableVram: number;
  ramAvailableBytes: number;
  goal: OptimizationGoal;
  explicitCtx: number | undefined;
  maxAllowedContext: number;
  ubatch: number;
  swaFull: boolean;
}): SolvedPlacement | null {
  const {
    metadata,
    layout,
    usableVram,
    ramAvailableBytes,
    goal,
    explicitCtx,
    maxAllowedContext,
    ubatch,
    swaFull,
  } = params;
  const blockCount = layout.perLayer.length;
  if (blockCount <= 0 || usableVram <= 0) return null;

  const kvTier: KvTier =
    goal === "max_context"
      ? KV_TIER_Q4
      : explicitCtx !== undefined && explicitCtx >= 32768
        ? KV_TIER_Q8_Q4
        : KV_TIER_Q8;

  const targetCtx =
    explicitCtx ??
    Math.min(
      maxAllowedContext,
      goal === "max_context" ? 16384 : goal === "max_speed" ? 4096 : 8192,
    );

  const kvAtTarget = estimateKvCacheBytes(metadata, targetCtx, kvTier.k, kvTier.v, {
    microBatchSize: ubatch,
    swaFull,
  });
  const kvPerLayer = kvAtTarget / blockCount;

  // Walk from the last block backwards (matching llama.cpp's suffix offload order).
  // Account for ~1.06 safety padding on partial layer buffers to prevent CUDA allocation spikes,
  // while keeping unpadded raw bytes for accurate VRAM/RAM budget reporting.
  let gpuLayers = 0;
  let paddedGpuWeightBytes = 0;
  let rawGpuWeightBytes = 0;
  let gpuKvBytes = 0;
  for (let i = blockCount - 1; i >= 0; i--) {
    const layer = layout.perLayer[i];
    if (!layer) continue;
    const layerRaw = layer.attentionBytes + layer.denseFfnBytes + layer.moeExpertBytes;
    const layerPadded = layerRaw * 1.06;
    if (paddedGpuWeightBytes + layerPadded + gpuKvBytes + kvPerLayer <= usableVram) {
      paddedGpuWeightBytes += layerPadded;
      rawGpuWeightBytes += layerRaw;
      gpuKvBytes += kvPerLayer;
      gpuLayers += 1;
    } else {
      break;
    }
  }

  if (gpuLayers <= 0) return null;
  if (gpuLayers >= blockCount) gpuLayers = blockCount - 1;

  const cpuWeightBytes = Math.max(0, layout.totalModelBytes - rawGpuWeightBytes);
  const gpuShare = gpuLayers / blockCount;
  const cpuShare = 1 - gpuShare;

  // Check if leftover VRAM + available RAM allow expanding context above `targetCtx` (when auto).
  const maxKvCapVram = Math.max(0, usableVram - paddedGpuWeightBytes);
  const ramOverhead = Math.min(2 * GIB, Math.max(512 * MIB, cpuWeightBytes * 0.05));
  const maxKvCapRam = Math.max(0, ramAvailableBytes - cpuWeightBytes - ramOverhead);

  const fitsBothVramAndRam = (ctx: number, tier: KvTier): boolean => {
    const totalKv = estimateKvCacheBytes(metadata, ctx, tier.k, tier.v, {
      microBatchSize: ubatch,
      swaFull,
    });
    return totalKv * gpuShare <= maxKvCapVram && totalKv * cpuShare <= maxKvCapRam;
  };

  let finalCtx = targetCtx;
  let finalTier = kvTier;
  let targetContextShortfall = false;

  if (explicitCtx !== undefined) {
    let matched = false;
    for (const tier of KV_TIERS.slice(1)) {
      if (fitsBothVramAndRam(explicitCtx, tier)) {
        finalTier = tier;
        finalCtx = explicitCtx;
        matched = true;
        break;
      }
    }
    if (!matched) {
      finalTier = KV_TIER_Q4;
      const candidates = [...CONTEXT_STEPS.filter((c) => c <= explicitCtx), explicitCtx];
      let best = Math.min(maxAllowedContext, 512);
      for (const c of candidates) {
        if (fitsBothVramAndRam(c, finalTier)) best = c;
      }
      finalCtx = best;
      targetContextShortfall = finalCtx < explicitCtx;
    }
  } else {
    const cap =
      goal === "max_context"
        ? Math.min(maxAllowedContext, 65536)
        : goal === "max_speed"
          ? Math.min(maxAllowedContext, 8192)
          : Math.min(maxAllowedContext, 16384);
    const candidates = [...CONTEXT_STEPS.filter((c) => c <= cap), cap];
    let best = Math.min(maxAllowedContext, 512);
    for (const c of candidates) {
      if (fitsBothVramAndRam(c, finalTier)) best = c;
    }
    finalCtx = best;
  }

  const finalTotalKv = estimateKvCacheBytes(metadata, finalCtx, finalTier.k, finalTier.v, {
    microBatchSize: ubatch,
    swaFull,
  });

  return {
    strategy: "dense_partial_gpu",
    gpuLayers,
    fit: "off",
    nCpuFfn: 0,
    cpuMoe: false,
    nCpuMoe: 0,
    moeCacheMib: 0,
    moeCacheCpuShare: 0,
    contextSize: finalCtx,
    kvTier: finalTier,
    flashAttn: finalTier.flashAttn,
    vramWeightsBytes: Math.round(rawGpuWeightBytes),
    vramKvCacheBytes: Math.round(finalTotalKv * gpuShare),
    ramWeightsBytes: Math.round(cpuWeightBytes),
    ramKvCacheBytes: Math.round(finalTotalKv * cpuShare),
    ramCompanionBytes: 0,
    usedGpu: true,
    ...(targetContextShortfall ? { targetContextShortfall: true } : {}),
    strategyDetail: `Partial GPU offload: ${gpuLayers} of ${blockCount} layers on GPU (${formatBytes(rawGpuWeightBytes)}) with remaining ${blockCount - gpuLayers} layers in system RAM.`,
  };
}

/**
 * Solves CPU-only execution (`gpuLayers: 0`) when no confirmed GPU is available
 * or GPU VRAM is completely exhausted.
 *
 * @returns Solved `cpu_only` placement.
 */
function solveCpuOnly(params: {
  metadata: GgufDisplayMetadata;
  layout: ResolvedTensorLayout;
  ramAvailableBytes: number;
  companionBytes: number;
  goal: OptimizationGoal;
  explicitCtx: number | undefined;
  maxAllowedContext: number;
  ubatch: number;
  swaFull: boolean;
}): SolvedPlacement {
  const {
    metadata,
    layout,
    ramAvailableBytes,
    companionBytes,
    goal,
    explicitCtx,
    maxAllowedContext,
    ubatch,
    swaFull,
  } = params;

  const cpuScratchBytes = Math.min(1024 * MIB, Math.max(192 * MIB, layout.totalModelBytes * 0.04));
  const ramForKv = Math.max(
    0,
    ramAvailableBytes - layout.totalModelBytes - companionBytes - cpuScratchBytes,
  );

  // On CPU, F16 KV avoids software dequantization latency unless RAM is tight or max_context needs Q8_0.
  const f16Tier = KV_TIER_F16;
  const q8Tier = KV_TIER_Q8;

  let chosenTier: KvTier = f16Tier;
  let chosenCtx: number;
  let targetContextShortfall = false;

  if (explicitCtx !== undefined) {
    const f16Bytes = estimateKvCacheBytes(metadata, explicitCtx, f16Tier.k, f16Tier.v, {
      microBatchSize: ubatch,
      swaFull,
    });
    const q8Bytes = estimateKvCacheBytes(metadata, explicitCtx, q8Tier.k, q8Tier.v, {
      microBatchSize: ubatch,
      swaFull,
    });
    if (f16Bytes <= ramForKv) {
      chosenTier = f16Tier;
      chosenCtx = explicitCtx;
    } else if (q8Bytes <= ramForKv) {
      chosenTier = q8Tier;
      chosenCtx = explicitCtx;
    } else {
      chosenTier = q8Tier;
      chosenCtx =
        largestFittingContext(metadata, ramForKv, q8Tier, explicitCtx, ubatch, swaFull) ??
        Math.min(maxAllowedContext, 512);
      targetContextShortfall = chosenCtx < explicitCtx;
    }
  } else {
    const cap =
      goal === "max_context"
        ? Math.min(maxAllowedContext, 131072)
        : goal === "max_speed"
          ? Math.min(maxAllowedContext, 8192)
          : Math.min(maxAllowedContext, 32768);
    const f16Ctx = largestFittingContext(metadata, ramForKv, f16Tier, cap, ubatch, swaFull);
    const q8Ctx = largestFittingContext(metadata, ramForKv, q8Tier, cap, ubatch, swaFull);

    if (goal === "max_context" && q8Ctx !== null && q8Ctx > (f16Ctx ?? 0)) {
      chosenTier = q8Tier;
      chosenCtx = q8Ctx;
    } else if (f16Ctx !== null && f16Ctx >= Math.min(maxAllowedContext, 4096)) {
      chosenTier = f16Tier;
      chosenCtx = f16Ctx;
    } else if (q8Ctx !== null && q8Ctx > (f16Ctx ?? 0)) {
      chosenTier = q8Tier;
      chosenCtx = q8Ctx;
    } else {
      chosenTier = f16Tier;
      chosenCtx = f16Ctx ?? Math.min(maxAllowedContext, 512);
    }
  }

  const kvBytes = estimateKvCacheBytes(metadata, chosenCtx, chosenTier.k, chosenTier.v, {
    microBatchSize: ubatch,
    swaFull,
  });

  return {
    strategy: "cpu_only",
    gpuLayers: 0,
    fit: "off",
    nCpuFfn: 0,
    cpuMoe: false,
    nCpuMoe: 0,
    moeCacheMib: 0,
    moeCacheCpuShare: 0,
    contextSize: chosenCtx,
    kvTier: chosenTier,
    flashAttn: chosenTier.k === "f16" && chosenTier.v === "f16" ? "off" : "auto",
    vramWeightsBytes: 0,
    vramKvCacheBytes: 0,
    ramWeightsBytes: layout.totalModelBytes,
    ramKvCacheBytes: kvBytes,
    ramCompanionBytes: companionBytes,
    usedGpu: false,
    ...(targetContextShortfall ? { targetContextShortfall: true } : {}),
    strategyDetail: `CPU-only execution (${formatBytes(layout.totalModelBytes)} weights + ${formatTokens(chosenCtx)} ${chosenTier.label} KV in host RAM).`,
  };
}

/**
 * Shared precomputed hardware and model geometry context used by placement solving
 * so both primary analysis and `--mmproj` tradeoff checks avoid recomputing tensor layouts
 * and KV geometry.
 */
interface PlacementSolveContext {
  metadata: GgufDisplayMetadata;
  layout: ResolvedTensorLayout;
  hasGpu: boolean;
  confirmedGpuCount: number;
  vramTotalBytes: number;
  vramBudgetBytes: number;
  vramReserveBytes: number;
  ramAvailableBytes: number;
  isMoe: boolean;
  maxAllowedContext: number;
  embeddingLength: number;
  goal: OptimizationGoal;
  explicitCtx: number | undefined;
  swaFull: boolean;
  loraEffectiveBytes: number;
  draftEffectiveBytes: number;
  preferredImageMaxTokens: number | undefined;
}

/**
 * Solves layer/MoE/KV placement for a given `--mmproj` toggle and effective projector footprint,
 * returning the chosen {@link SolvedPlacement} plus the companion/compute overheads used.
 *
 * @param ctx - Precomputed hardware and model layout context.
 * @param loadMmproj - Whether the multimodal projector is enabled for this scenario.
 * @param mmprojEffectiveBytes - Effective VRAM/RAM bytes reserved for the projector.
 * @returns Solved placement and effective overhead byte counts.
 */
function solvePlacementForMmproj(
  ctx: PlacementSolveContext,
  loadMmproj: boolean,
  mmprojEffectiveBytes: number,
): {
  solved: SolvedPlacement;
  imageBudget: number | undefined;
  vramComputeBytes: number;
  vramCompanionBytes: number;
} {
  const {
    metadata,
    layout,
    hasGpu,
    confirmedGpuCount,
    vramTotalBytes,
    vramBudgetBytes,
    vramReserveBytes,
    ramAvailableBytes,
    isMoe,
    maxAllowedContext,
    embeddingLength,
    goal,
    explicitCtx,
    swaFull,
    loraEffectiveBytes,
    draftEffectiveBytes,
    preferredImageMaxTokens,
  } = ctx;

  const baseBatchSize = hasGpu ? (vramTotalBytes < 4 * GIB ? 1024 : 2048) : 512;
  const baseMicroBatchSize = hasGpu ? (vramTotalBytes < 4 * GIB ? 256 : 512) : 128;
  const activeVision = metadata.hasVisionEncoder && loadMmproj;
  const imageBudget = activeVision
    ? (preferredImageMaxTokens ?? DEFAULT_IMAGE_MAX_TOKENS)
    : undefined;
  const flooredBatch = applyImageTokenBatchFloor(
    baseBatchSize,
    baseMicroBatchSize,
    imageBudget,
    metadata.architecture,
  );

  const vramComputeBytes = estimateGpuComputeBytes(
    confirmedGpuCount,
    vramTotalBytes,
    flooredBatch.microBatchSize,
    embeddingLength,
  );

  const companionBytes = mmprojEffectiveBytes + loraEffectiveBytes + draftEffectiveBytes;
  const vramCompanionBytes = hasGpu ? companionBytes : 0;

  const usableVram = Math.max(
    0,
    vramBudgetBytes - vramReserveBytes - vramComputeBytes - vramCompanionBytes,
  );

  let solved: SolvedPlacement | null = null;
  if (hasGpu && usableVram > 0) {
    const fullGpuCandidate = trySolveFullGpu({
      metadata,
      layout,
      usableVram,
      goal,
      explicitCtx,
      maxAllowedContext,
      ubatch: flooredBatch.microBatchSize,
      swaFull,
    });

    const maxCtxNeedsMoreRoom =
      goal === "max_context" &&
      explicitCtx === undefined &&
      fullGpuCandidate !== null &&
      fullGpuCandidate.contextSize < Math.min(maxAllowedContext, 16384);

    if (fullGpuCandidate && !maxCtxNeedsMoreRoom) {
      solved = fullGpuCandidate;
    } else {
      let spilledCandidate: SolvedPlacement | null = null;
      if (isMoe) {
        spilledCandidate = solveMoeOffload({
          metadata,
          layout,
          usableVram,
          vramTotalBytes,
          ramAvailableBytes,
          goal,
          explicitCtx,
          maxAllowedContext,
          ubatch: flooredBatch.microBatchSize,
          swaFull,
        });
      } else {
        spilledCandidate =
          trySolveDenseNCpuFfn({
            metadata,
            layout,
            usableVram,
            goal,
            explicitCtx,
            maxAllowedContext,
            ubatch: flooredBatch.microBatchSize,
            swaFull,
          }) ??
          trySolveDensePartialGpu({
            metadata,
            layout,
            usableVram,
            ramAvailableBytes,
            goal,
            explicitCtx,
            maxAllowedContext,
            ubatch: flooredBatch.microBatchSize,
            swaFull,
          });
      }

      if (
        fullGpuCandidate &&
        (!spilledCandidate ||
          spilledCandidate.contextSize < Math.round(fullGpuCandidate.contextSize * 1.5))
      ) {
        solved = fullGpuCandidate;
      } else {
        solved = spilledCandidate;
      }
    }
  }

  if (!solved) {
    const cpuFloored = applyImageTokenBatchFloor(512, 128, imageBudget, metadata.architecture);
    solved = solveCpuOnly({
      metadata,
      layout,
      ramAvailableBytes,
      companionBytes,
      goal,
      explicitCtx,
      maxAllowedContext,
      ubatch: cpuFloored.microBatchSize,
      swaFull,
    });
  }

  return { solved, imageBudget, vramComputeBytes, vramCompanionBytes };
}

/**
 * Evaluates whether disabling `--mmproj` materially improves GPU offload, context window,
 * or KV fidelity under VRAM pressure using placement-only solving (skipping full result assembly).
 *
 * @param ctx - Precomputed placement solve context shared with the primary solve.
 * @param options - Caller optimization options.
 * @param primary - Primary solved placement with `--mmproj` enabled.
 * @returns A concise {@link OptimizationMmprojTradeoff} when disabling the projector unlocks a meaningful win.
 */
function evaluateMmprojTradeoff(
  ctx: PlacementSolveContext,
  options: InternalOptimizeOptions,
  primary: SolvedPlacement,
): OptimizationMmprojTradeoff | undefined {
  const mmprojBytes = options.mmprojBytes ?? 0;
  if (
    options.skipMmprojTradeoff ||
    options.loadMmproj === false ||
    mmprojBytes <= 0 ||
    ctx.vramTotalBytes <= 0
  ) {
    return undefined;
  }

  const alreadyUnconstrained =
    primary.strategy === "full_gpu" &&
    primary.kvTier.k === "f16" &&
    primary.kvTier.v === "f16" &&
    primary.contextSize >= Math.min(ctx.maxAllowedContext, 32768);
  if (alreadyUnconstrained) return undefined;

  const { solved: textOnly } = solvePlacementForMmproj(ctx, false, 0);

  const wins: string[] = [];
  if (primary.strategy !== "full_gpu" && textOnly.strategy === "full_gpu") {
    wins.push("full GPU offload (100% in VRAM)");
  } else if (
    primary.strategy === "dense_n_cpu_ffn" &&
    textOnly.strategy === "dense_n_cpu_ffn" &&
    primary.nCpuFfn - textOnly.nCpuFfn >= 2
  ) {
    const gained = primary.nCpuFfn - textOnly.nCpuFfn;
    wins.push(`${gained} more FFN layers on GPU`);
  } else if (
    primary.strategy === "dense_partial_gpu" &&
    textOnly.strategy === "dense_partial_gpu" &&
    typeof textOnly.gpuLayers === "number" &&
    typeof primary.gpuLayers === "number" &&
    textOnly.gpuLayers - primary.gpuLayers >= 2
  ) {
    wins.push(`${textOnly.gpuLayers - primary.gpuLayers} more GPU layers`);
  }

  const primaryCtx = primary.contextSize;
  const textOnlyCtx = textOnly.contextSize;
  if (textOnlyCtx >= Math.round(primaryCtx * 1.25) && textOnlyCtx > primaryCtx) {
    wins.push(`${formatTokens(primaryCtx)} → ${formatTokens(textOnlyCtx)} context`);
  }

  if (textOnly.kvTier.rank < primary.kvTier.rank) {
    wins.push(
      `higher-fidelity ${textOnly.kvTier.k.toUpperCase()}/${textOnly.kvTier.v.toUpperCase()} KV cache`,
    );
  }

  if (wins.length === 0) return undefined;

  return {
    mmprojBytes,
    summary: `Disabling the ${formatBytes(mmprojBytes)} vision/audio projector unlocks ${wins.join(" and ")}.`,
  };
}

/**
 * Computes a complete, transparent hardware optimization analysis for a target model,
 * including suggested load parameters, VRAM/RAM memory budgets, placement strategy,
 * structured rationales, and optional `--mmproj` tradeoff analysis.
 *
 * @param hardware - Probed system hardware information.
 * @param metadata - GGUF metadata for the target model.
 * @param options - Optional goal, target context, companion sizes, and platform settings.
 * @returns Full {@link HardwareOptimizationResult} ready for UI inspection and preset application.
 */
export function analyzeAndOptimizeLoadConfig(
  hardware: HardwareInfo,
  metadata: GgufDisplayMetadata,
  options: InternalOptimizeOptions = {},
): HardwareOptimizationResult {
  const goal: OptimizationGoal = options.goal ?? "balanced";
  const swaFull = options.swaFull === true;
  const platform = options.platform ?? process.platform;
  const loadMmproj = options.loadMmproj !== false;

  const confirmedGpus = hardware.gpus.filter(
    (gpu) => isConfirmedGpuBackend(gpu.backend) && gpu.vramBytes > 0,
  );
  const hasGpu = confirmedGpus.length > 0;
  const hasUnconfirmedWmiGpu =
    !hasGpu && hardware.gpus.some((gpu) => gpu.backend === "unknown" && gpu.vramBytes > 0);

  const vramTotalBytes = confirmedGpus.reduce((acc, g) => acc + Math.max(0, g.vramBytes), 0);
  const vramBudgetBytes = confirmedGpus.reduce((acc, g) => {
    const effective =
      typeof g.freeVramBytes === "number" && g.freeVramBytes >= 0
        ? Math.min(g.vramBytes, g.freeVramBytes)
        : g.vramBytes;
    return acc + Math.max(0, effective);
  }, 0);
  const hasLiveVram = confirmedGpus.some(
    (g) => typeof g.freeVramBytes === "number" && g.freeVramBytes >= 0,
  );

  const ramTotalBytes = Math.max(0, hardware.totalRamBytes);
  const hasLiveRam =
    typeof hardware.availableRamBytes === "number" && hardware.availableRamBytes > 0;
  const ramAvailableBytes = hasLiveRam
    ? Math.min(ramTotalBytes, hardware.availableRamBytes ?? ramTotalBytes)
    : Math.max(0, ramTotalBytes - Math.min(4 * GIB, Math.round(ramTotalBytes * 0.2)));

  const layout = resolveTensorLayout(metadata);
  const kvGeom = resolveKvGeometry(metadata);
  const isMoe = (metadata.expertCount ?? 0) > 1 || layout.moeExpertBytes > 0;
  const maxAllowedContext = Math.max(1, metadata.contextLength ?? 4096);
  const embeddingLength = Math.max(256, metadata.embeddingLength ?? 4096);

  const rawRequestedCtx =
    typeof options.targetContextSize === "number" &&
    Number.isFinite(options.targetContextSize) &&
    options.targetContextSize > 0
      ? Math.trunc(options.targetContextSize)
      : undefined;
  const explicitCtx =
    rawRequestedCtx !== undefined ? Math.min(rawRequestedCtx, maxAllowedContext) : undefined;
  const requestedCtxCappedToNative =
    rawRequestedCtx !== undefined && rawRequestedCtx > maxAllowedContext;

  const currentCfg = options.currentConfig;
  const preferredImageMaxTokens =
    typeof currentCfg?.imageMaxTokens === "number" &&
    Number.isFinite(currentCfg.imageMaxTokens) &&
    currentCfg.imageMaxTokens > 0
      ? Math.trunc(currentCfg.imageMaxTokens)
      : undefined;
  const preferredImageMinTokens =
    typeof currentCfg?.imageMinTokens === "number" &&
    Number.isFinite(currentCfg.imageMinTokens) &&
    currentCfg.imageMinTokens > 0
      ? Math.trunc(currentCfg.imageMinTokens)
      : undefined;
  const hasMmprojCapability =
    (options.mmprojBytes ?? 0) > 0 ||
    metadata.hasVisionEncoder ||
    metadata.hasAudioEncoder ||
    Boolean(currentCfg?.mmProjPath?.trim());

  const vramReserveBytes = computeVramReserveBytes(confirmedGpus);
  const mmprojEffectiveBytes =
    loadMmproj && (options.mmprojBytes ?? 0) > 0
      ? Math.round((options.mmprojBytes ?? 0) * 1.15)
      : 0;
  const loraEffectiveBytes =
    (options.loraBytes ?? 0) > 0 ? Math.round((options.loraBytes ?? 0) * 1.05) : 0;
  const draftEffectiveBytes =
    (options.draftBytes ?? 0) > 0 ? Math.round((options.draftBytes ?? 0) * 1.15) : 0;

  const solveContext: PlacementSolveContext = {
    metadata,
    layout,
    hasGpu,
    confirmedGpuCount: confirmedGpus.length,
    vramTotalBytes,
    vramBudgetBytes,
    vramReserveBytes,
    ramAvailableBytes,
    isMoe,
    maxAllowedContext,
    embeddingLength,
    goal,
    explicitCtx,
    swaFull,
    loraEffectiveBytes,
    draftEffectiveBytes,
    preferredImageMaxTokens,
  };

  const { solved, imageBudget, vramComputeBytes, vramCompanionBytes } = solvePlacementForMmproj(
    solveContext,
    loadMmproj,
    mmprojEffectiveBytes,
  );

  // Final batch sizes matching the actual execution regime (GPU vs CPU-only), clamped so
  // batch sizes never exceed the chosen context window (before Gemma 4's vision ubatch floor).
  const rawBaseBatch = solved.usedGpu ? (vramTotalBytes < 4 * GIB ? 1024 : 2048) : 512;
  const rawBaseUbatch = solved.usedGpu ? (vramTotalBytes < 4 * GIB ? 256 : 512) : 128;
  const finalBaseBatch = Math.min(solved.contextSize, rawBaseBatch);
  const finalBaseUbatch = Math.min(finalBaseBatch, rawBaseUbatch);
  const finalBatch = applyImageTokenBatchFloor(
    finalBaseBatch,
    finalBaseUbatch,
    imageBudget,
    metadata.architecture,
  );

  // CPU threading from physical / P-core counts.
  const hasCpuWeights = solved.ramWeightsBytes > 0;
  const threadPlan = solveCpuThreads(hardware, hasCpuWeights);
  const resolvedThreadsBatch = threadPlan.threadsBatch ?? threadPlan.threads;

  // On Apple Silicon unified memory, GPU-allocated weights/KV/companions share host RAM.
  const isUnifiedMetal =
    platform === "darwin" &&
    confirmedGpus.some((gpu) => gpu.backend === "metal") &&
    vramTotalBytes >= ramTotalBytes * 0.5;
  const unifiedGpuRamBytes =
    isUnifiedMetal && solved.usedGpu
      ? solved.vramWeightsBytes + solved.vramKvCacheBytes + vramCompanionBytes
      : 0;

  // Host RAM prompt cache (--cache-ram) protection against swapping on tight RAM hosts.
  const ramLeftAfterLoad = Math.max(
    0,
    ramAvailableBytes -
      solved.ramWeightsBytes -
      solved.ramKvCacheBytes -
      solved.ramCompanionBytes -
      unifiedGpuRamBytes -
      2 * GIB,
  );
  let cacheRamMib: number | undefined;
  if (ramLeftAfterLoad < 10 * GIB) {
    if (ramLeftAfterLoad >= 4 * GIB) cacheRamMib = 4096;
    else if (ramLeftAfterLoad >= 2 * GIB) cacheRamMib = 2048;
    else if (ramLeftAfterLoad >= 1 * GIB) cacheRamMib = 1024;
    else if (ramLeftAfterLoad >= 512 * MIB) cacheRamMib = 512;
    else cacheRamMib = 0;
  }

  const totalKvBytes = solved.vramKvCacheBytes + solved.ramKvCacheBytes;
  const ramPromptCacheBytes =
    cacheRamMib !== undefined
      ? cacheRamMib * MIB
      : Math.min(8192 * MIB, Math.max(totalKvBytes * 2, 512 * MIB));

  // Platform-aware mlock:
  // - Never on Linux (64 KB default RLIMIT_MEMLOCK causes startup failure).
  // - Never when 100% GPU offloaded (no host weights to pin).
  // - On Windows/macOS with CPU-resident weights and >= 8 GiB spare RAM, enable mlock
  //   to protect mmap-backed CPU/MoE weights from OS pageouts.
  const mlockHeadroom =
    ramAvailableBytes -
    solved.ramWeightsBytes -
    solved.ramKvCacheBytes -
    solved.ramCompanionBytes -
    unifiedGpuRamBytes;
  const mlock =
    platform !== "linux" &&
    hasCpuWeights &&
    mlockHeadroom >= 8 * GIB &&
    solved.ramWeightsBytes + unifiedGpuRamBytes <= ramTotalBytes * 0.6;

  // Multi-GPU proportional split across confirmed accelerators.
  const tensorSplit = solved.usedGpu ? computeTensorSplit(confirmedGpus) : undefined;

  const includeMoeFields =
    isMoe ||
    Boolean(currentCfg?.cpuMoe) ||
    (currentCfg?.nCpuMoe ?? 0) > 0 ||
    (currentCfg?.moeCacheMib ?? 0) > 0 ||
    (currentCfg?.moeCacheCpuShare ?? 0) > 0;
  const includeDenseFfnField = !isMoe || (currentCfg?.nCpuFfn ?? 0) > 0;
  const includeLoadMmproj = hasMmprojCapability && options.loadMmproj !== undefined;
  const shouldClearNoKvOffload = solved.vramKvCacheBytes > 0 && currentCfg?.noKvOffload === true;
  const resolvedImageMinTokens =
    imageBudget !== undefined
      ? Math.max(1, Math.min(preferredImageMinTokens ?? DEFAULT_IMAGE_MIN_TOKENS, imageBudget))
      : undefined;

  const clearFields: Array<keyof ModelLoadConfig> = [];
  if (solved.fitTargetMib === undefined && currentCfg?.fitTargetMib !== undefined) {
    clearFields.push("fitTargetMib");
  }
  if (cacheRamMib === undefined && currentCfg?.cacheRamMib !== undefined) {
    clearFields.push("cacheRamMib");
  }
  if (
    tensorSplit === undefined &&
    Array.isArray(currentCfg?.tensorSplit) &&
    currentCfg.tensorSplit.length > 0
  ) {
    clearFields.push("tensorSplit");
  }

  const suggested: Partial<ModelLoadConfig> = {
    gpuLayers: solved.gpuLayers,
    fit: solved.fit,
    ...(solved.fitTargetMib !== undefined ? { fitTargetMib: solved.fitTargetMib } : {}),
    ...(includeDenseFfnField ? { nCpuFfn: solved.nCpuFfn } : {}),
    ...(includeMoeFields
      ? {
          cpuMoe: solved.cpuMoe,
          nCpuMoe: solved.nCpuMoe,
          moeCacheMib: solved.moeCacheMib,
          moeCacheCpuShare: solved.moeCacheCpuShare,
        }
      : {}),
    contextSize: solved.contextSize,
    kvCacheTypeK: solved.kvTier.k,
    kvCacheTypeV: solved.kvTier.v,
    flashAttn: solved.flashAttn,
    ...(shouldClearNoKvOffload ? { noKvOffload: false } : {}),
    threads: threadPlan.threads,
    threadsBatch: resolvedThreadsBatch,
    batchSize: finalBatch.batchSize,
    microBatchSize: finalBatch.microBatchSize,
    mlock,
    ...(cacheRamMib !== undefined ? { cacheRamMib } : {}),
    ...(tensorSplit !== undefined ? { tensorSplit } : {}),
    ...(includeLoadMmproj ? { loadMmproj: options.loadMmproj } : {}),
    ...(imageBudget !== undefined && resolvedImageMinTokens !== undefined
      ? { imageMaxTokens: imageBudget, imageMinTokens: resolvedImageMinTokens }
      : {}),
  };

  // Build transparent, hardware-grounded explanations and warnings.
  const explanations: OptimizationExplanation[] = [];

  explanations.push({
    field: "gpuLayers",
    summary: solved.strategyDetail,
    detail: layout.usedExactTensorLayout
      ? `Measured directly from GGUF tensor headers (${formatBytes(layout.totalModelBytes)} total).`
      : `Estimated from file size (${formatBytes(metadata.fileSizeBytes)}) and model architecture metadata.`,
    kind: "change",
  });

  if (solved.fit === "on" && solved.fitTargetMib !== undefined) {
    explanations.push({
      field: "fitTargetMib",
      summary: `Tuned --fit-target to ${solved.fitTargetMib} MiB (down from 1024 MiB default).`,
      detail: `Reclaims ${1024 - solved.fitTargetMib} MiB of GPU VRAM for extra MoE experts or context headroom.`,
      kind: "change",
    });
  }

  const swaNotes: string[] = [];
  if (kvGeom.swaLayerCount > 0 && kvGeom.slidingWindowSize > 0 && !swaFull) {
    swaNotes.push(
      `${kvGeom.fullLayerCount} full + ${kvGeom.swaLayerCount} sliding-window (${formatTokens(kvGeom.slidingWindowSize)} span) layers`,
    );
  }
  if (kvGeom.sharedKvLayers > 0) {
    swaNotes.push(`${kvGeom.sharedKvLayers} KV-shared layers`);
  }
  explanations.push({
    field: "contextSize",
    summary: `Sized context to ${formatTokens(solved.contextSize)} tokens with ${solved.kvTier.label} KV cache (${formatBytes(totalKvBytes)}).`,
    ...(swaNotes.length > 0
      ? { detail: `Exact hybrid KV geometry (${swaNotes.join(", ")}) reduced KV cache footprint.` }
      : {}),
    kind: "change",
  });

  explanations.push({
    field: "threads",
    summary:
      threadPlan.threadsBatch !== undefined
        ? `Set ${threadPlan.threads} generation threads and ${threadPlan.threadsBatch} prompt-batch threads.`
        : `Set ${threadPlan.threads} CPU compute threads.`,
    detail: threadPlan.rationale,
    kind: "change",
  });

  if (cacheRamMib !== undefined) {
    explanations.push({
      field: "cacheRamMib",
      summary:
        cacheRamMib === 0
          ? "Disabled RAM prompt cache (--cache-ram 0) to protect tight system memory."
          : `Capped RAM prompt cache to ${cacheRamMib} MiB (default 8192 MiB) to prevent swapping.`,
      detail: `${formatBytes(ramAvailableBytes)} available RAM with ${formatBytes(solved.ramWeightsBytes + solved.ramKvCacheBytes)} needed for CPU-resident weights and KV.`,
      kind: "change",
    });
  }

  if (mlock) {
    explanations.push({
      field: "mlock",
      summary: "Enabled mlock (lock in RAM) to keep CPU-resident weights from paging out.",
      detail: `${formatBytes(mlockHeadroom)} of free host RAM remains after locking ${formatBytes(solved.ramWeightsBytes)}.`,
      kind: "change",
    });
  }

  if (shouldClearNoKvOffload) {
    explanations.push({
      field: "noKvOffload",
      summary: "Re-enabled GPU KV cache offload (unchecked Disable KV Offload).",
      detail:
        "Your preset had --no-kv-offload enabled, which would keep KV cache in RAM instead of VRAM.",
      kind: "change",
    });
  }

  if (tensorSplit !== undefined) {
    explanations.push({
      field: "tensorSplit",
      summary: `Split weights proportionally across ${confirmedGpus.length} GPUs (${tensorSplit.join(" / ")}).`,
      detail: "Weighted by each GPU's live available VRAM to prevent uneven OOMs.",
      kind: "change",
    });
  }

  // Warnings for real-world hardware constraints.
  if (hasUnconfirmedWmiGpu) {
    explanations.push({
      field: "general",
      summary: "GPU accelerator runtime (CUDA/ROCm/Metal) was not confirmed — defaulting to CPU.",
      detail: "WMI display adapter entries alone do not confirm compute acceleration.",
      kind: "warning",
    });
  }

  if (hasLiveVram && vramTotalBytes > 0) {
    const occupiedVram = vramTotalBytes - vramBudgetBytes;
    if (occupiedVram >= Math.max(2 * GIB, vramTotalBytes * 0.25)) {
      explanations.push({
        field: "general",
        summary: `Other apps are currently using ${formatBytes(occupiedVram)} of VRAM.`,
        detail: `Budgeted against ${formatBytes(vramBudgetBytes)} live free VRAM out of ${formatBytes(vramTotalBytes)} total.`,
        kind: "warning",
      });
    }
  }

  if (requestedCtxCappedToNative && rawRequestedCtx !== undefined) {
    explanations.push({
      field: "contextSize",
      summary: `Requested ${formatTokens(rawRequestedCtx)} context exceeds this model's native ${formatTokens(maxAllowedContext)} limit; capped to ${formatTokens(maxAllowedContext)}.`,
      kind: "warning",
    });
  }

  if (solved.targetContextShortfall && explicitCtx !== undefined) {
    explanations.push({
      field: "contextSize",
      summary: `Requested ${formatTokens(explicitCtx)} context exceeded available memory; lowered to ${formatTokens(solved.contextSize)}.`,
      kind: "warning",
    });
  }

  if (solved.ramWeightsBytes > ramAvailableBytes && solved.ramWeightsBytes > 0) {
    explanations.push({
      field: "general",
      summary: `CPU-resident weights (${formatBytes(solved.ramWeightsBytes)}) exceed available RAM (${formatBytes(ramAvailableBytes)}).`,
      detail: "Expect heavy OS disk paging and slow token generation.",
      kind: "warning",
    });
  }

  const budget: OptimizationMemoryBudget = {
    vramBudgetBytes,
    vramTotalBytes,
    vramWeightsBytes: solved.vramWeightsBytes,
    vramKvCacheBytes: solved.vramKvCacheBytes,
    vramCompanionBytes: solved.usedGpu ? vramCompanionBytes : 0,
    vramComputeBytes: solved.usedGpu ? vramComputeBytes : 0,
    vramReserveBytes: solved.usedGpu ? vramReserveBytes : 0,
    ramTotalBytes,
    ramAvailableBytes,
    ramWeightsBytes: solved.ramWeightsBytes,
    ramKvCacheBytes: solved.ramKvCacheBytes,
    ...(solved.ramCompanionBytes > 0 ? { ramCompanionBytes: solved.ramCompanionBytes } : {}),
    ramPromptCacheBytes,
  };

  const result: HardwareOptimizationResult = {
    config: suggested,
    goal,
    strategy: solved.strategy,
    budget,
    explanations,
    hardware,
    usedExactTensorLayout: layout.usedExactTensorLayout,
    ...(clearFields.length > 0 ? { clearFields } : {}),
    ...(metadata.contextLength !== undefined ? { modelContextLength: metadata.contextLength } : {}),
  };

  const mmprojTradeoff = evaluateMmprojTradeoff(solveContext, options, solved);
  if (mmprojTradeoff) {
    result.mmprojTradeoff = mmprojTradeoff;
    result.explanations.push({
      field: "loadMmproj",
      summary: mmprojTradeoff.summary,
      kind: "tip",
    });
  }

  return result;
}

/**
 * Calculates optimized load parameters for a given model on specific hardware.
 *
 * Convenience wrapper around {@link analyzeAndOptimizeLoadConfig} returning only
 * the suggested partial {@link ModelLoadConfig}.
 *
 * @param hardware - Probed system hardware information.
 * @param metadata - GGUF metadata for the target model.
 * @param options - Optional optimization goal, target context, and companion overhead settings.
 * @returns Suggested partial {@link ModelLoadConfig} with optimized fields.
 */
export function optimizeLoadConfig(
  hardware: HardwareInfo,
  metadata: GgufDisplayMetadata,
  options?: OptimizeLoadOptions,
): Partial<ModelLoadConfig> {
  return analyzeAndOptimizeLoadConfig(hardware, metadata, options).config;
}
