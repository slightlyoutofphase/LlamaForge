/**
 * @packageDocumentation
 * Optimization algorithm for suggesting model load parameters based on hardware capabilities.
 */

import {
  applyImageTokenBatchFloor,
  DEFAULT_IMAGE_MAX_TOKENS,
  DEFAULT_IMAGE_MIN_TOKENS,
} from "../shared/imageTokens";
import type { GgufDisplayMetadata, HardwareInfo, ModelLoadConfig } from "../shared/types";

type ConfirmedGpuBackend = "cuda" | "rocm" | "metal" | "vulkan";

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

/** Bytes per KV element for `f16` cache. */
const KV_F16_BYTES_PER_ELEMENT = 2;
/** Bytes per KV element for ggml `Q8_0` cache (34 bytes per 32-element block). */
const KV_Q8_0_BYTES_PER_ELEMENT = 34 / 32;

/**
 * Calculates optimized load parameters for a given model on specific hardware.
 *
 * @param hardware - Probed system hardware information.
 * @param metadata - GGUF metadata for the target model.
 * @returns Suggested partial {@link ModelLoadConfig} with optimized fields.
 */
export function optimizeLoadConfig(
  hardware: HardwareInfo,
  metadata: GgufDisplayMetadata,
): Partial<ModelLoadConfig> {
  const suggested: Partial<ModelLoadConfig> = {};

  const confirmedGpus = hardware.gpus.filter((gpu) => isConfirmedGpuBackend(gpu.backend));
  const hasGpu = confirmedGpus.length > 0;
  suggested.flashAttn = hasGpu ? "auto" : "off";

  const totalVram = confirmedGpus.reduce((acc, g) => acc + Math.max(0, g.vramBytes), 0);
  const blockCount = Math.max(0, metadata.blockCount ?? 0);
  const contextLength = Math.max(1, metadata.contextLength ?? 4096);
  const embeddingLength = Math.max(256, metadata.embeddingLength ?? 4096);
  const attentionHeadCount = Math.max(1, metadata.attentionHeadCount ?? 1);
  const attentionHeadCountKv = Math.max(1, metadata.attentionHeadCountKv ?? attentionHeadCount);

  const runtimeReserveBytes = 512 * 1024 * 1024;
  const layerSizeOverhead = 1.1;
  const headDim = embeddingLength / attentionHeadCount;
  const keyLength =
    metadata.attentionKeyLength && metadata.attentionKeyLength > 0
      ? metadata.attentionKeyLength
      : headDim;
  const valueLength =
    metadata.attentionValueLength && metadata.attentionValueLength > 0
      ? metadata.attentionValueLength
      : keyLength;
  const kvDimsPerTokenPerLayer = attentionHeadCountKv * (keyLength + valueLength);
  const baselineContextTokens = Math.min(4096, contextLength);
  const bytesPerLayer =
    blockCount > 0 && metadata.fileSizeBytes > 0
      ? (metadata.fileSizeBytes / blockCount) * layerSizeOverhead
      : 0;

  const computeOffloadLayers = (
    kvElementSize: number,
  ): { gpuLayers: number; bytesPerCtxToken: number } => {
    const bytesPerCtxToken =
      blockCount > 0 ? blockCount * kvDimsPerTokenPerLayer * kvElementSize : 1;
    const kvReserveBytes = blockCount > 0 ? baselineContextTokens * bytesPerCtxToken : 0;
    const availableForWeights = Math.max(0, totalVram - runtimeReserveBytes - kvReserveBytes);
    let layers = 0;
    if (hasGpu && bytesPerLayer > 0) {
      layers = Math.floor(availableForWeights / bytesPerLayer);
      layers = Math.max(0, Math.min(layers, blockCount));
    }
    return { gpuLayers: layers, bytesPerCtxToken };
  };

  // Match the KV element size used for VRAM budgeting to the KV cache quantization we emit.
  const q8Estimate = computeOffloadLayers(KV_Q8_0_BYTES_PER_ELEMENT);
  const isMoe = (metadata.expertCount ?? 0) > 1;
  const fitsAllLayers = blockCount > 0 && q8Estimate.gpuLayers >= blockCount;
  const useAutoFitMoe = hasGpu && isMoe && !fitsAllLayers;
  const useQuantizedKv =
    useAutoFitMoe || (blockCount > 0 && q8Estimate.gpuLayers > blockCount * 0.5);
  const selected = useQuantizedKv ? q8Estimate : computeOffloadLayers(KV_F16_BYTES_PER_ELEMENT);

  const gpuLayers = selected.gpuLayers;
  const bytesPerCtxToken = selected.bytesPerCtxToken;
  // When an MoE model exceeds VRAM, let llama-server's --fit solver keep attention,
  // shared dense weights, and KV cache on GPU while spilling routed experts to RAM.
  // When every transformer block fits in VRAM, use -1 ("all") so output.weight is
  // also offloaded to GPU instead of remaining on CPU.
  if (useAutoFitMoe) {
    suggested.gpuLayers = "auto";
    suggested.fit = "on";
  } else {
    suggested.gpuLayers = blockCount > 0 && gpuLayers >= blockCount ? -1 : gpuLayers;
  }
  suggested.cpuMoe = false;
  suggested.nCpuMoe = 0;
  suggested.moeCacheMib = 0;
  suggested.moeCacheCpuShare = 0;

  const threadCount = Math.max(1, Math.min(Math.max(1, hardware.cpuThreads - 1), 8));
  suggested.threads = threadCount;

  suggested.contextSize = Math.min(4096, contextLength);
  if (blockCount > 0 && metadata.contextLength) {
    const weightBytes = gpuLayers * (metadata.fileSizeBytes / blockCount) * layerSizeOverhead;
    const ramHeadroom = Math.max(
      0,
      hardware.totalRamBytes - metadata.fileSizeBytes - 2 * 1024 * 1024 * 1024,
    );
    const headroom = useAutoFitMoe
      ? Math.max(0, (totalVram - runtimeReserveBytes) * 0.35)
      : gpuLayers > 0
        ? Math.max(0, totalVram - weightBytes - runtimeReserveBytes)
        : ramHeadroom;
    let suggestedCtx = Math.floor(headroom / Math.max(1, bytesPerCtxToken));
    suggestedCtx = Math.min(suggestedCtx, contextLength);
    if (suggestedCtx >= 32768) suggested.contextSize = 32768;
    else if (suggestedCtx >= 16384) suggested.contextSize = 16384;
    else if (suggestedCtx >= 8192) suggested.contextSize = 8192;
    else if (suggestedCtx >= 4096) suggested.contextSize = 4096;
    else if (suggestedCtx >= 2048) suggested.contextSize = 2048;
    else if (suggestedCtx >= 1024) suggested.contextSize = 1024;
    else suggested.contextSize = Math.min(contextLength, Math.max(512, suggestedCtx));
  }

  const useGpuLoad = useAutoFitMoe || gpuLayers > 0;
  const batchSize = useGpuLoad ? 2048 : 512;
  const microBatchSize = useGpuLoad ? 512 : 128;

  const imageBudget = metadata.hasVisionEncoder ? DEFAULT_IMAGE_MAX_TOKENS : undefined;
  if (imageBudget !== undefined) {
    suggested.imageMaxTokens = imageBudget;
    suggested.imageMinTokens = DEFAULT_IMAGE_MIN_TOKENS;
  }
  const floored = applyImageTokenBatchFloor(
    batchSize,
    microBatchSize,
    imageBudget,
    metadata.architecture,
  );
  suggested.batchSize = floored.batchSize;
  suggested.microBatchSize = floored.microBatchSize;

  // Never auto-enable mlock: Linux defaults to a 64 KB RLIMIT_MEMLOCK which
  // causes llama-server startup to fail, and locking multi-GB weights risks desktop stalls.
  suggested.mlock = false;

  if (useQuantizedKv) {
    suggested.kvCacheTypeK = "q8_0";
    suggested.kvCacheTypeV = "q8_0";
    // Quantized V cache requires Flash Attention explicitly enabled in llama-server.
    suggested.flashAttn = "on";
  } else {
    suggested.kvCacheTypeK = "f16";
    suggested.kvCacheTypeV = "f16";
  }

  return suggested;
}
