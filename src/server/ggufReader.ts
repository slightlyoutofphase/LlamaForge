/**
 * @packageDocumentation
 * GGUF metadata parsing using @huggingface/gguf.
 */
import path from "node:path";
import { gguf, type GGUFTensorInfo } from "@huggingface/gguf";
import { templateSupportsToolCalling } from "../shared/templateCapabilities";
import type {
  GgufDisplayMetadata,
  GgufLayerTensorBytes,
  GgufTensorBreakdown,
} from "../shared/types";
import { updateCachedGgufMetadataPreservingMmproj } from "./persistence/chatRepo";

const BLK_TENSOR_RE = /^blk\.(\d+)\.(.+)$/;
const PER_LAYER_TENSOR_RE = /per_layer_/i;
const MOE_EXPERT_SUFFIX_RE = /(?:^|\.)ffn_.*_exps(?:\.|$)|(?:^|\.)ffn_(?:gate|up|down)\.\d+\./;
const DENSE_FFN_SUFFIX_RE = /(?:^|\.)ffn_(?:gate|up|down|gate_up)(?:_shexp)?(?:\.|$)/;
const RECURRENT_LAYER_SUFFIX_RE = /(?:^|\.)(?:ssm_|shortconv_|time_mix_|rwkv_)/;
const SPLIT_SHARD_PARSE_CONCURRENCY = 4;

/**
 * Schema version of parsed KV geometry (`kvFullKeyDimsPerToken`, SWA, recurrent/SSM layers).
 * Bumping this forces {@link enrichMetadataForOptimization} to refresh older cached rows.
 */
export const KV_GEOMETRY_VERSION = 2;

/**
 * llama.cpp `LlamaFileType` names, in the same display style as the GGUF reader.
 * Removed ids (4–6 and 33–35) are omitted so they fall through to `TYPE_<n>`.
 */
const QUANT_NAMES: Record<number, string> = {
  0: "F32",
  1: "F16",
  2: "Q4_0",
  3: "Q4_1",
  7: "Q8_0",
  8: "Q5_0",
  9: "Q5_1",
  10: "Q2_K",
  11: "Q3_K_S",
  12: "Q3_K_M",
  13: "Q3_K_L",
  14: "Q4_K_S",
  15: "Q4_K_M",
  16: "Q5_K_S",
  17: "Q5_K_M",
  18: "Q6_K",
  19: "IQ2_XXS",
  20: "IQ2_XS",
  21: "Q2_K_S",
  22: "IQ3_XS",
  23: "IQ3_XXS",
  24: "IQ1_S",
  25: "IQ4_NL",
  26: "IQ3_S",
  27: "IQ3_M",
  28: "IQ2_S",
  29: "IQ2_M",
  30: "IQ4_XS",
  31: "IQ1_M",
  32: "BF16",
  36: "TQ1_0",
  37: "TQ2_0",
  38: "MXFP4_MOE",
  39: "NVFP4",
  40: "Q1_0",
  41: "Q2_0",
  42: "F8_E4M3",
};

/**
 * Maps a GGUF `general.file_type` id to its quantization label.
 *
 * Unknown and removed ids use the `TYPE_<n>` fallback.
 *
 * @param fileType - Numeric file type from the GGUF header.
 * @returns The display label for that file type.
 */
export function describeGgufQuantization(fileType: number): string {
  return QUANT_NAMES[fileType] ?? `TYPE_${String(fileType)}`;
}

/**
 * Interprets a GGUF scalar as an enabled boolean flag.
 * GGUF bools are often encoded as integer `0`/`1` rather than JSON booleans.
 *
 * @param value - Raw metadata value from `@huggingface/gguf`.
 * @returns `true` when the value represents an enabled flag.
 */
function ggufFlagEnabled(value: unknown): boolean {
  return value === true || value === 1 || value === 1n || value === "true" || value === "1";
}

/**
 * Reads a GGUF boolean when the key is present.
 *
 * An explicit `false` must stay false. Callers use `undefined` to mean the key
 * was absent and a filename or architecture fallback is allowed.
 *
 * @param value - Raw metadata value for the flag.
 * @returns The flag, or `undefined` when the key is missing.
 */
function readOptionalGgufFlag(value: unknown): boolean | undefined {
  if (value === undefined || value === null) return undefined;
  return ggufFlagEnabled(value);
}

/**
 * Reads a numeric GGUF metadata field that may be either a scalar number/bigint
 * or a per-layer numeric array (common in hybrid/heterogeneous architectures).
 *
 * For arrays, returns the arithmetic mean across finite non-negative entries so
 * downstream per-block formulas (`blockCount * perBlockValue`) preserve the exact
 * model-wide total even when some layers have `0` (e.g. SSM/Mamba layers).
 *
 * @param value - Raw metadata value from `@huggingface/gguf`.
 * @param requirePositive - When `true`, returns `undefined` if the resulting value is `<= 0`.
 * @returns Scalar or per-layer mean value, or `undefined` when absent/invalid.
 */
function readGgufNumericOrAverage(value: unknown, requirePositive = false): number | undefined {
  if (typeof value === "number") {
    if (!Number.isFinite(value)) return undefined;
    return requirePositive && value <= 0 ? undefined : value;
  }
  if (typeof value === "bigint") {
    const num = Number(value);
    if (!Number.isFinite(num)) return undefined;
    return requirePositive && num <= 0 ? undefined : num;
  }
  if (Array.isArray(value) || ArrayBuffer.isView(value)) {
    const items = Array.isArray(value)
      ? value
      : Array.from(value as unknown as ArrayLike<number | bigint>);
    let sum = 0;
    let count = 0;
    for (const item of items) {
      const num = typeof item === "bigint" ? Number(item) : typeof item === "number" ? item : NaN;
      if (Number.isFinite(num) && num >= 0) {
        sum += num;
        count += 1;
      }
    }
    if (count === 0) return undefined;
    const avg = sum / count;
    if (requirePositive && avg <= 0) return undefined;
    return avg;
  }
  return undefined;
}

/** Matches URI schemes such as `http://` or `https://` that would trigger network fetches. */
const REMOTE_URI_SCHEME_RE = /^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//;

/**
 * Ensures a GGUF path refers to a local filesystem path rather than a remote URL.
 *
 * `@huggingface/gguf` still performs HTTP(S) fetches when `allowLocalFile: true` is
 * passed if the string begins with a URL scheme. Rejecting schemes keeps LlamaForge
 * strictly offline.
 *
 * @param filePath - Candidate GGUF path.
 * @returns No return value.
 * @throws {Error} If the path is empty or uses a URI scheme such as `http://` or `https://`.
 */
export function assertLocalGgufPath(filePath: string): void {
  if (!filePath || typeof filePath !== "string" || !filePath.trim()) {
    throw new Error("GGUF path must be a non-empty local filesystem path.");
  }
  if (REMOTE_URI_SCHEME_RE.test(filePath.trim())) {
    throw new Error(`Remote GGUF URIs are not permitted in offline mode: ${filePath}`);
  }
}

/**
 * GGML quantization type traits: `[blockElements, typeSizeBytes]`.
 * Matches `ggml/src/ggml.c` (`type_traits`) so exact tensor payload sizes are
 * computed directly from GGUF headers without reading weight data.
 */
const GGML_QUANT_TRAITS: Readonly<Record<number, readonly [number, number]>> = {
  0: [1, 4], // F32
  1: [1, 2], // F16
  2: [32, 18], // Q4_0
  3: [32, 20], // Q4_1
  6: [32, 22], // Q5_0
  7: [32, 24], // Q5_1
  8: [32, 34], // Q8_0
  9: [32, 36], // Q8_1
  10: [256, 84], // Q2_K
  11: [256, 110], // Q3_K
  12: [256, 144], // Q4_K
  13: [256, 176], // Q5_K
  14: [256, 210], // Q6_K
  15: [256, 292], // Q8_K
  16: [256, 66], // IQ2_XXS
  17: [256, 74], // IQ2_XS
  18: [256, 98], // IQ3_XXS
  19: [256, 50], // IQ1_S
  20: [32, 18], // IQ4_NL
  21: [256, 110], // IQ3_S
  22: [256, 82], // IQ2_S
  23: [256, 136], // IQ4_XS
  24: [1, 1], // I8
  25: [1, 2], // I16
  26: [1, 4], // I32
  27: [1, 8], // I64
  28: [1, 8], // F64
  29: [256, 56], // IQ1_M
  30: [1, 2], // BF16
  34: [256, 54], // TQ1_0
  35: [256, 66], // TQ2_0
  39: [32, 17], // MXFP4
  40: [64, 36], // NVFP4
  41: [128, 18], // Q1_0
  42: [32, 10], // Q2_0
  43: [1, 1], // F8_E4M3
};

/**
 * Estimates one GGUF tensor's payload size in bytes from its shape and GGML dtype,
 * falling back to the shard offset gap for newer/unknown quantization types.
 *
 * @param tensor - Tensor descriptor from a GGUF header.
 * @param offsetDeltaBytes - Optional byte distance to the next tensor in the same shard.
 * @returns Non-negative byte size.
 */
export function computeGgufTensorBytes(
  tensor: Pick<GGUFTensorInfo, "shape" | "dtype">,
  offsetDeltaBytes?: number,
): number {
  let elementCount = 1;
  if (Array.isArray(tensor.shape) && tensor.shape.length > 0) {
    for (const dim of tensor.shape) {
      const n = Number(dim);
      if (!Number.isFinite(n) || n <= 0) {
        elementCount = 0;
        break;
      }
      elementCount *= n;
    }
  } else {
    elementCount = 0;
  }

  const traits = GGML_QUANT_TRAITS[Number(tensor.dtype)];
  if (traits && elementCount > 0) {
    const [blockSize, typeSize] = traits;
    return Math.ceil(elementCount / blockSize) * typeSize;
  }
  if (
    typeof offsetDeltaBytes === "number" &&
    Number.isFinite(offsetDeltaBytes) &&
    offsetDeltaBytes > 0
  ) {
    return offsetDeltaBytes;
  }
  return elementCount > 0 ? Math.ceil(elementCount * 0.6) : 0;
}

/**
 * Classifies and sums GGUF tensor descriptors into non-layer, attention, dense FFN,
 * and routed MoE expert byte totals (including per-layer breakdowns for exact prefix offload).
 *
 * @param tensorInfos - Tensor descriptors from one GGUF header.
 * @param blockCount - Transformer block count, when known.
 * @param shardFileSizeBytes - Optional on-disk size of this shard for last-tensor fallback.
 * @param tensorDataOffset - Optional byte offset where tensor payload begins in the shard.
 * @returns Aggregated {@link GgufTensorBreakdown}, or `undefined` when no tensors are present.
 */
export function summarizeGgufTensorBreakdown(
  tensorInfos: readonly GGUFTensorInfo[] | undefined,
  blockCount?: number,
  shardFileSizeBytes?: number,
  tensorDataOffset?: bigint,
): GgufTensorBreakdown | undefined {
  if (!Array.isArray(tensorInfos) || tensorInfos.length === 0) {
    return undefined;
  }

  // Only sort by offset and compute byte gaps when at least one tensor uses an
  // unknown future dtype outside `GGML_QUANT_TRAITS`.
  let offsetDeltaByName: Map<string, number> | null = null;
  let hasUnknownDtype = false;
  for (let i = 0; i < tensorInfos.length; i++) {
    const tensor = tensorInfos[i];
    if (tensor && !GGML_QUANT_TRAITS[Number(tensor.dtype)]) {
      hasUnknownDtype = true;
      break;
    }
  }
  if (hasUnknownDtype) {
    const sorted = [...tensorInfos].sort((a, b) =>
      a.offset < b.offset ? -1 : a.offset > b.offset ? 1 : 0,
    );
    offsetDeltaByName = new Map<string, number>();
    for (let i = 0; i < sorted.length; i++) {
      const cur = sorted[i];
      if (!cur) continue;
      const next = sorted[i + 1];
      if (next && next.offset >= cur.offset) {
        offsetDeltaByName.set(cur.name, Number(next.offset - cur.offset));
      } else if (
        shardFileSizeBytes !== undefined &&
        tensorDataOffset !== undefined &&
        shardFileSizeBytes > Number(tensorDataOffset)
      ) {
        const remaining = shardFileSizeBytes - Number(tensorDataOffset) - Number(cur.offset);
        if (remaining > 0) offsetDeltaByName.set(cur.name, remaining);
      }
    }
  }

  const initialLayerCount =
    typeof blockCount === "number" && blockCount > 0 ? Math.trunc(blockCount) : 0;
  const perLayer: GgufLayerTensorBytes[] = Array.from({ length: initialLayerCount }, () => ({
    attentionBytes: 0,
    denseFfnBytes: 0,
    moeExpertBytes: 0,
  }));

  let totalBytes = 0;
  let nonLayerBytes = 0;
  let perLayerEmbeddingBytes = 0;
  let attentionBytes = 0;
  let denseFfnBytes = 0;
  let moeExpertBytes = 0;

  for (let i = 0; i < tensorInfos.length; i++) {
    const tensor = tensorInfos[i];
    if (!tensor) continue;
    const bytes = computeGgufTensorBytes(
      tensor,
      offsetDeltaByName ? offsetDeltaByName.get(tensor.name) : undefined,
    );
    totalBytes += bytes;

    const match = BLK_TENSOR_RE.exec(tensor.name);
    if (!match?.[1] || !match[2]) {
      nonLayerBytes += bytes;
      if (PER_LAYER_TENSOR_RE.test(tensor.name)) {
        perLayerEmbeddingBytes += bytes;
      }
      continue;
    }

    const layerIdx = Number.parseInt(match[1], 10);
    while (perLayer.length <= layerIdx) {
      perLayer.push({
        attentionBytes: 0,
        denseFfnBytes: 0,
        moeExpertBytes: 0,
      });
    }
    const suffix = match[2];
    const layer = perLayer[layerIdx];

    if (MOE_EXPERT_SUFFIX_RE.test(suffix)) {
      moeExpertBytes += bytes;
      if (layer) layer.moeExpertBytes += bytes;
    } else if (DENSE_FFN_SUFFIX_RE.test(suffix)) {
      denseFfnBytes += bytes;
      if (layer) layer.denseFfnBytes += bytes;
    } else {
      attentionBytes += bytes;
      if (layer) layer.attentionBytes += bytes;
    }
  }

  return {
    totalBytes,
    nonLayerBytes,
    perLayerEmbeddingBytes,
    attentionBytes,
    denseFfnBytes,
    moeExpertBytes,
    ...(perLayer.length > 0 ? { perLayer } : {}),
    shardCount: 1,
  };
}

/**
 * Merges tensor breakdowns parsed from individual shards of a split GGUF model.
 *
 * @param breakdowns - Non-empty list of per-shard breakdowns.
 * @returns Combined breakdown covering every shard.
 */
export function mergeGgufTensorBreakdowns(
  breakdowns: readonly GgufTensorBreakdown[],
): GgufTensorBreakdown | undefined {
  if (breakdowns.length === 0) return undefined;
  let maxLayers = 0;
  for (const b of breakdowns) {
    if (b.perLayer && b.perLayer.length > maxLayers) {
      maxLayers = b.perLayer.length;
    }
  }
  const perLayer: GgufLayerTensorBytes[] = Array.from({ length: maxLayers }, () => ({
    attentionBytes: 0,
    denseFfnBytes: 0,
    moeExpertBytes: 0,
  }));

  let totalBytes = 0;
  let nonLayerBytes = 0;
  let perLayerEmbeddingBytes = 0;
  let attentionBytes = 0;
  let denseFfnBytes = 0;
  let moeExpertBytes = 0;

  for (const b of breakdowns) {
    totalBytes += b.totalBytes;
    nonLayerBytes += b.nonLayerBytes;
    perLayerEmbeddingBytes += b.perLayerEmbeddingBytes;
    attentionBytes += b.attentionBytes;
    denseFfnBytes += b.denseFfnBytes;
    moeExpertBytes += b.moeExpertBytes;
    if (b.perLayer) {
      for (let i = 0; i < b.perLayer.length; i++) {
        const src = b.perLayer[i];
        const dst = perLayer[i];
        if (!src || !dst) continue;
        dst.attentionBytes += src.attentionBytes;
        dst.denseFfnBytes += src.denseFfnBytes;
        dst.moeExpertBytes += src.moeExpertBytes;
      }
    }
  }

  return {
    totalBytes,
    nonLayerBytes,
    perLayerEmbeddingBytes,
    attentionBytes,
    denseFfnBytes,
    moeExpertBytes,
    ...(perLayer.length > 0 ? { perLayer } : {}),
    shardCount: breakdowns.length,
  };
}

/**
 * Extracts a per-layer numeric array from a GGUF metadata value when it is an array,
 * or returns `undefined` for scalar values.
 *
 * @param value - Raw metadata value.
 * @returns Numeric array when array-like, otherwise `undefined`.
 */
function readPerLayerNumericArray(value: unknown): number[] | undefined {
  if (!Array.isArray(value) && !ArrayBuffer.isView(value)) return undefined;
  const items = Array.isArray(value)
    ? value
    : Array.from(value as unknown as ArrayLike<number | bigint | boolean>);
  return items.map((item) => {
    if (typeof item === "boolean") return item ? 1 : 0;
    if (typeof item === "bigint") return Number(item);
    if (typeof item === "number" && Number.isFinite(item)) return item;
    return 0;
  });
}

/**
 * Identifies block indices that contain recurrent / SSM / linear-attention tensors
 * (e.g. Qwen 3.5 Gated DeltaNet `ssm_*`, Mamba, Jamba, LFM2 `shortconv_*`, RWKV `time_mix_*`).
 *
 * Recurrent layers hold a fixed-size state independent of `n_ctx` and allocate zero KV cache.
 *
 * @param tensorInfos - Tensor descriptors from a GGUF header, when available.
 * @returns Set of zero-based recurrent layer indices.
 */
function detectRecurrentLayersFromTensors(
  tensorInfos: readonly GGUFTensorInfo[] | undefined,
): Set<number> {
  const recurrent = new Set<number>();
  if (!Array.isArray(tensorInfos)) return recurrent;
  for (let i = 0; i < tensorInfos.length; i++) {
    const tensor = tensorInfos[i];
    if (!tensor) continue;
    const match = BLK_TENSOR_RE.exec(tensor.name);
    if (!match?.[1] || !match[2]) continue;
    if (RECURRENT_LAYER_SUFFIX_RE.test(match[2])) {
      recurrent.add(Number.parseInt(match[1], 10));
    }
  }
  return recurrent;
}

/**
 * Computes exact full-attention, sliding-window, and recurrent/SSM KV geometry per token,
 * accounting for per-layer `head_count_kv` arrays, `sliding_window_pattern`,
 * `key_length_swa`/`value_length_swa`, hybrid SSM/DeltaNet `full_attention_interval`,
 * actual per-layer `ssm_*` tensors, and Gemma 4 `shared_kv_layers`.
 *
 * @param params - Parsed architecture hyperparameters and optional tensor descriptors.
 * @returns Layer counts, fixed recurrent state bytes, and per-token K/V element totals.
 */
function computeKvGeometry(params: {
  arch: string;
  blockCount: number | undefined;
  embeddingLength: number | undefined;
  headCount: number | undefined;
  rawHeadCountKv: unknown;
  scalarHeadCountKv: number | undefined;
  keyLengthFull: number | undefined;
  valueLengthFull: number | undefined;
  keyLengthSwa: number | undefined;
  valueLengthSwa: number | undefined;
  slidingWindowSize: number | undefined;
  rawSlidingWindowPattern: unknown;
  fullAttentionInterval: number | undefined;
  sharedKvLayers: number | undefined;
  hasSsmMetadata: boolean;
  ssmStateSize: number | undefined;
  ssmInnerSize: number | undefined;
  ssmConvKernel: number | undefined;
  tensorInfos: readonly GGUFTensorInfo[] | undefined;
}): {
  fullAttentionLayerCount?: number;
  swaLayerCount?: number;
  recurrentLayerCount?: number;
  recurrentStateBytes?: number;
  kvFullKeyDimsPerToken?: number;
  kvFullValueDimsPerToken?: number;
  kvSwaKeyDimsPerToken?: number;
  kvSwaValueDimsPerToken?: number;
} {
  const {
    arch,
    blockCount,
    embeddingLength,
    headCount,
    rawHeadCountKv,
    scalarHeadCountKv,
    keyLengthFull,
    valueLengthFull,
    keyLengthSwa,
    valueLengthSwa,
    slidingWindowSize,
    rawSlidingWindowPattern,
    fullAttentionInterval,
    sharedKvLayers,
    hasSsmMetadata,
    ssmStateSize,
    ssmInnerSize,
    ssmConvKernel,
    tensorInfos,
  } = params;

  if (!blockCount || blockCount <= 0) return {};
  const blocks = Math.trunc(blockCount);
  const shared =
    sharedKvLayers && sharedKvLayers > 0 ? Math.min(blocks, Math.trunc(sharedKvLayers)) : 0;
  const activeBlockLimit = Math.max(0, blocks - shared);

  const fallbackHeadDim =
    embeddingLength && headCount && headCount > 0 ? embeddingLength / headCount : undefined;
  const kFull = keyLengthFull ?? fallbackHeadDim;
  const vFull = valueLengthFull ?? kFull;
  const kSwa = keyLengthSwa ?? kFull;
  const vSwa = valueLengthSwa ?? vFull;

  if (!kFull || !vFull || !kSwa || !vSwa) return {};

  const kvHeadArray = readPerLayerNumericArray(rawHeadCountKv);
  const fallbackKvHeads = scalarHeadCountKv ?? headCount ?? 0;
  const swaPatternArray = readPerLayerNumericArray(rawSlidingWindowPattern);
  const swaPatternScalar =
    typeof rawSlidingWindowPattern === "number" || typeof rawSlidingWindowPattern === "bigint"
      ? Number(rawSlidingWindowPattern)
      : undefined;
  const hasSwa = typeof slidingWindowSize === "number" && slidingWindowSize > 0;
  const archLower = arch.toLowerCase();
  const recurrentFromTensors = detectRecurrentLayersFromTensors(tensorInfos);

  const isRecurrentLayer = (layerIdx: number): boolean => {
    if (recurrentFromTensors.size > 0) {
      return recurrentFromTensors.has(layerIdx);
    }
    // Metadata fallback for hybrid SSM / Gated DeltaNet architectures (e.g. Qwen 3.5, Qwen3-Next,
    // Jamba, Granite Hybrid) when tensor headers are unavailable (e.g. synthetic fixtures).
    if (hasSsmMetadata && !hasSwa) {
      if (fullAttentionInterval && fullAttentionInterval > 1) {
        return (layerIdx + 1) % fullAttentionInterval !== 0;
      }
      // Pure SSM model (no attention KV heads).
      if (fallbackKvHeads <= 0) return true;
    }
    return false;
  };

  const isSwaLayer = (layerIdx: number): boolean => {
    if (!hasSwa) return false;
    if (swaPatternArray && layerIdx < swaPatternArray.length) {
      return (swaPatternArray[layerIdx] ?? 0) !== 0;
    }
    if (swaPatternScalar && swaPatternScalar > 1) {
      return (layerIdx + 1) % swaPatternScalar !== 0;
    }
    if (fullAttentionInterval && fullAttentionInterval > 1) {
      return (layerIdx + 1) % fullAttentionInterval !== 0;
    }
    if (archLower === "gemma2") {
      return layerIdx % 2 === 0;
    }
    if (archLower === "gemma3" || archLower === "gemma3n" || archLower === "gemma4") {
      return (layerIdx + 1) % 6 !== 0;
    }
    return true;
  };

  let fullAttentionLayerCount = 0;
  let swaLayerCount = 0;
  let recurrentLayerCount = 0;
  let kvFullKeyDimsPerToken = 0;
  let kvFullValueDimsPerToken = 0;
  let kvSwaKeyDimsPerToken = 0;
  let kvSwaValueDimsPerToken = 0;

  for (let i = 0; i < activeBlockLimit; i++) {
    if (isRecurrentLayer(i)) {
      recurrentLayerCount += 1;
      continue;
    }
    const kvHeads = kvHeadArray ? (kvHeadArray[i] ?? 0) : fallbackKvHeads;
    if (!Number.isFinite(kvHeads) || kvHeads <= 0) {
      if (hasSsmMetadata) recurrentLayerCount += 1;
      continue;
    }
    if (isSwaLayer(i)) {
      swaLayerCount += 1;
      kvSwaKeyDimsPerToken += kvHeads * kSwa;
      kvSwaValueDimsPerToken += kvHeads * vSwa;
    } else {
      fullAttentionLayerCount += 1;
      kvFullKeyDimsPerToken += kvHeads * kFull;
      kvFullValueDimsPerToken += kvHeads * vFull;
    }
  }

  let recurrentStateBytes = 0;
  if (recurrentLayerCount > 0) {
    const stateDim = ssmStateSize ?? 128;
    const innerDim = ssmInnerSize ?? (embeddingLength ? embeddingLength * 2 : 2048);
    const convKernel = Math.max(1, ssmConvKernel ?? 4);
    // F32 recurrent state + short conv ring buffer per recurrent layer (fixed, independent of n_ctx).
    const perLayerStateBytes = stateDim * innerDim * 4 + (convKernel - 1) * innerDim * 2 * 4;
    recurrentStateBytes = Math.ceil(recurrentLayerCount * perLayerStateBytes * 1.05);
  }

  return {
    fullAttentionLayerCount,
    swaLayerCount,
    ...(recurrentLayerCount > 0 ? { recurrentLayerCount, recurrentStateBytes } : {}),
    kvFullKeyDimsPerToken,
    kvFullValueDimsPerToken,
    kvSwaKeyDimsPerToken,
    kvSwaValueDimsPerToken,
  };
}

/**
 * Parses a GGUF file and extracts display metadata, KV geometry, and exact tensor breakdown.
 *
 * @param fileAbsolutePath - The absolute path to the local GGUF file.
 * @returns A promise that resolves to the {@link GgufDisplayMetadata} extracted from the file.
 * @throws {Error} If the GGUF file cannot be parsed or access is denied.
 */
export async function parseGgufMetadata(fileAbsolutePath: string): Promise<GgufDisplayMetadata> {
  assertLocalGgufPath(fileAbsolutePath);
  const parsed = (await gguf(fileAbsolutePath, { allowLocalFile: true })) as {
    metadata: Record<string, string | number | bigint | boolean | unknown>;
    tensorInfos?: GGUFTensorInfo[];
    tensorDataOffset?: bigint;
  };
  const { metadata, tensorInfos, tensorDataOffset } = parsed;

  const arch = String(metadata?.["general.architecture"] || "unknown");

  const ctx = metadata?.[`${arch}.context_length`];
  const emb = metadata?.[`${arch}.embedding_length`];
  const headCount = metadata?.[`${arch}.attention.head_count`];
  const headCountKv = metadata?.[`${arch}.attention.head_count_kv`];
  const keyLen = metadata?.[`${arch}.attention.key_length`];
  const valueLen = metadata?.[`${arch}.attention.value_length`];
  const keyLenSwa = metadata?.[`${arch}.attention.key_length_swa`];
  const valueLenSwa = metadata?.[`${arch}.attention.value_length_swa`];
  const slidingWindow = metadata?.[`${arch}.attention.sliding_window`];
  const slidingWindowPattern = metadata?.[`${arch}.attention.sliding_window_pattern`];
  const fullAttentionIntervalRaw = metadata?.[`${arch}.full_attention_interval`];
  const ssmStateSizeRaw = metadata?.[`${arch}.ssm.state_size`];
  const ssmInnerSizeRaw = metadata?.[`${arch}.ssm.inner_size`];
  const ssmConvKernelRaw = metadata?.[`${arch}.ssm.conv_kernel`];
  const hasSsmMetadata =
    ssmStateSizeRaw !== undefined ||
    ssmInnerSizeRaw !== undefined ||
    ssmConvKernelRaw !== undefined ||
    metadata?.[`${arch}.ssm.time_step_rank`] !== undefined ||
    metadata?.[`${arch}.ssm.group_count`] !== undefined;
  const perLayerInputEmb = metadata?.[`${arch}.embedding_length_per_layer_input`];
  const sharedKv = metadata?.[`${arch}.attention.shared_kv_layers`];
  const blockCount = metadata?.[`${arch}.block_count`];
  const expertCountRaw = metadata?.[`${arch}.expert_count`];
  const expertUsedCountRaw = metadata?.[`${arch}.expert_used_count`];
  const ffLen = metadata?.[`${arch}.feed_forward_length`];

  const explicitVision = readOptionalGgufFlag(metadata?.["clip.has_vision_encoder"]);
  const explicitAudio = readOptionalGgufFlag(metadata?.["clip.has_audio_encoder"]);
  const projectorType = String(metadata?.["clip.projector_type"] ?? "").toLowerCase();
  const hasVision =
    explicitVision ?? (arch === "clip" || metadata?.["clip.projector_type"] !== undefined);
  const hasAudio = explicitAudio ?? projectorType.includes("audio");
  const generalType = String(metadata?.["general.type"] ?? "").toLowerCase();
  const adapterType = String(metadata?.["adapter.type"] ?? "").toLowerCase();
  const isLoraAdapter = generalType === "adapter" || adapterType === "lora";
  const rawBaseModelName = metadata?.["general.base_model.0.name"];
  const baseModelName =
    typeof rawBaseModelName === "string" && rawBaseModelName.trim().length > 0
      ? rawBaseModelName.trim()
      : undefined;

  const chatTemplate =
    typeof metadata?.["tokenizer.chat_template"] === "string"
      ? (metadata["tokenizer.chat_template"] as string)
      : undefined;

  const parsedEmbeddingLength = readGgufNumericOrAverage(emb, true);
  const parsedHeadCount = readGgufNumericOrAverage(headCount, true);
  const parsedHeadCountKv = readGgufNumericOrAverage(headCountKv, true);
  const parsedBlockCount = readGgufNumericOrAverage(blockCount, true);
  const attentionKeyLength = readGgufNumericOrAverage(keyLen, true);
  const attentionValueLength = readGgufNumericOrAverage(valueLen, true);
  const attentionKeyLengthSwa = readGgufNumericOrAverage(keyLenSwa, true);
  const attentionValueLengthSwa = readGgufNumericOrAverage(valueLenSwa, true);
  const slidingWindowSize = readGgufNumericOrAverage(slidingWindow, true);
  const fullAttentionInterval = readGgufNumericOrAverage(fullAttentionIntervalRaw, true);
  const ssmStateSize = readGgufNumericOrAverage(ssmStateSizeRaw, true);
  const ssmInnerSize = readGgufNumericOrAverage(ssmInnerSizeRaw, true);
  const ssmConvKernel = readGgufNumericOrAverage(ssmConvKernelRaw, true);
  const perLayerInputEmbeddingLength = readGgufNumericOrAverage(perLayerInputEmb, true);
  const sharedKvLayers = readGgufNumericOrAverage(sharedKv, true);
  const parsedExpertCount = readGgufNumericOrAverage(expertCountRaw, true);
  const parsedExpertUsedCount = readGgufNumericOrAverage(expertUsedCountRaw, true);
  const parsedFeedForward = readGgufNumericOrAverage(ffLen, true);

  const kvGeometry = computeKvGeometry({
    arch,
    blockCount: parsedBlockCount,
    embeddingLength: parsedEmbeddingLength,
    headCount: parsedHeadCount,
    rawHeadCountKv: headCountKv,
    scalarHeadCountKv: parsedHeadCountKv,
    keyLengthFull: attentionKeyLength,
    valueLengthFull: attentionValueLength,
    keyLengthSwa: attentionKeyLengthSwa,
    valueLengthSwa: attentionValueLengthSwa,
    slidingWindowSize,
    rawSlidingWindowPattern: slidingWindowPattern,
    fullAttentionInterval,
    sharedKvLayers,
    hasSsmMetadata,
    ssmStateSize,
    ssmInnerSize,
    ssmConvKernel,
    tensorInfos,
  });

  let shardSizeBytes: number | undefined;
  try {
    const fileSize = Bun.file(fileAbsolutePath).size;
    if (Number.isFinite(fileSize) && fileSize > 0) shardSizeBytes = fileSize;
  } catch {
    // Non-existent synthetic path in unit tests.
  }

  const tensorBreakdown = summarizeGgufTensorBreakdown(
    tensorInfos,
    parsedBlockCount,
    shardSizeBytes,
    tensorDataOffset,
  );

  return {
    architecture: arch,
    name: String(metadata?.["general.name"] || "Unknown"),
    fileSizeBytes: 0, // This should be populated by the caller using fs.statSync
    contextLength: readGgufNumericOrAverage(ctx, true),
    embeddingLength: parsedEmbeddingLength,
    attentionHeadCount: parsedHeadCount,
    attentionHeadCountKv: parsedHeadCountKv,
    ...(attentionKeyLength !== undefined ? { attentionKeyLength } : {}),
    ...(attentionValueLength !== undefined ? { attentionValueLength } : {}),
    ...(attentionKeyLengthSwa !== undefined ? { attentionKeyLengthSwa } : {}),
    ...(attentionValueLengthSwa !== undefined ? { attentionValueLengthSwa } : {}),
    ...(slidingWindowSize !== undefined ? { slidingWindowSize } : {}),
    ...(kvGeometry.fullAttentionLayerCount !== undefined
      ? { fullAttentionLayerCount: kvGeometry.fullAttentionLayerCount }
      : {}),
    ...(kvGeometry.swaLayerCount !== undefined ? { swaLayerCount: kvGeometry.swaLayerCount } : {}),
    ...(kvGeometry.recurrentLayerCount !== undefined
      ? { recurrentLayerCount: kvGeometry.recurrentLayerCount }
      : {}),
    ...(kvGeometry.recurrentStateBytes !== undefined
      ? { recurrentStateBytes: kvGeometry.recurrentStateBytes }
      : {}),
    kvGeometryVersion: KV_GEOMETRY_VERSION,
    ...(kvGeometry.kvFullKeyDimsPerToken !== undefined
      ? { kvFullKeyDimsPerToken: kvGeometry.kvFullKeyDimsPerToken }
      : {}),
    ...(kvGeometry.kvFullValueDimsPerToken !== undefined
      ? { kvFullValueDimsPerToken: kvGeometry.kvFullValueDimsPerToken }
      : {}),
    ...(kvGeometry.kvSwaKeyDimsPerToken !== undefined
      ? { kvSwaKeyDimsPerToken: kvGeometry.kvSwaKeyDimsPerToken }
      : {}),
    ...(kvGeometry.kvSwaValueDimsPerToken !== undefined
      ? { kvSwaValueDimsPerToken: kvGeometry.kvSwaValueDimsPerToken }
      : {}),
    ...(perLayerInputEmbeddingLength !== undefined ? { perLayerInputEmbeddingLength } : {}),
    ...(sharedKvLayers !== undefined ? { sharedKvLayers } : {}),
    blockCount: parsedBlockCount,
    ...(parsedExpertCount !== undefined ? { expertCount: Math.round(parsedExpertCount) } : {}),
    ...(parsedExpertUsedCount !== undefined
      ? { expertUsedCount: Math.round(parsedExpertUsedCount) }
      : {}),
    feedForwardLength: parsedFeedForward !== undefined ? Math.round(parsedFeedForward) : undefined,
    quantType:
      typeof metadata?.["general.file_type"] === "number"
        ? describeGgufQuantization(metadata["general.file_type"] as number)
        : undefined,
    ...(tensorBreakdown ? { tensorBreakdown } : {}),
    hasVisionEncoder: hasVision,
    hasAudioEncoder: hasAudio,
    hasToolCalling: templateSupportsToolCalling(chatTemplate),
    isDraftModel: false,
    ...(isLoraAdapter ? { isLoraAdapter: true } : {}),
    ...(baseModelName !== undefined ? { baseModelName } : {}),
    defaultTemperature:
      typeof metadata?.["tokenizer.ggml.sampling.temperature"] === "number"
        ? (metadata["tokenizer.ggml.sampling.temperature"] as number)
        : typeof metadata?.["general.sampling.temperature"] === "number"
          ? (metadata["general.sampling.temperature"] as number)
          : typeof metadata?.["general.sampling.temp"] === "number"
            ? (metadata["general.sampling.temp"] as number)
            : undefined,
    defaultTopK:
      typeof metadata?.["tokenizer.ggml.sampling.top_k"] === "number"
        ? (metadata["tokenizer.ggml.sampling.top_k"] as number)
        : typeof metadata?.["general.sampling.top_k"] === "number"
          ? (metadata["general.sampling.top_k"] as number)
          : undefined,
    defaultTopP:
      typeof metadata?.["tokenizer.ggml.sampling.top_p"] === "number"
        ? (metadata["tokenizer.ggml.sampling.top_p"] as number)
        : typeof metadata?.["general.sampling.top_p"] === "number"
          ? (metadata["general.sampling.top_p"] as number)
          : undefined,
    defaultMinP:
      typeof metadata?.["tokenizer.ggml.sampling.min_p"] === "number"
        ? (metadata["tokenizer.ggml.sampling.min_p"] as number)
        : typeof metadata?.["general.sampling.min_p"] === "number"
          ? (metadata["general.sampling.min_p"] as number)
          : undefined,
    defaultRepeatPenalty:
      typeof metadata?.["tokenizer.ggml.sampling.penalty_repeat"] === "number"
        ? (metadata["tokenizer.ggml.sampling.penalty_repeat"] as number)
        : typeof metadata?.["general.sampling.penalty_repeat"] === "number"
          ? (metadata["general.sampling.penalty_repeat"] as number)
          : undefined,
    chatTemplate,
  };
}

/**
 * Enumerates sibling shard paths for a split GGUF (`name-00001-of-00003.gguf`),
 * or returns `[fileAbsolutePath]` for a standalone GGUF.
 *
 * @param fileAbsolutePath - Absolute path to the primary GGUF file.
 * @returns Ordered list of shard paths belonging to this model.
 */
function resolveGgufShardPaths(fileAbsolutePath: string): string[] {
  const match = /^(.*)-(\d+)-of-(\d+)(\.gguf)$/i.exec(path.basename(fileAbsolutePath));
  if (!match?.[1] || !match[2] || !match[3] || !match[4]) {
    return [fileAbsolutePath];
  }
  const index = Number(match[2]);
  const count = Number(match[3]);
  if (
    !Number.isInteger(index) ||
    !Number.isInteger(count) ||
    index !== 1 ||
    count < 2 ||
    count > 256
  ) {
    return [fileAbsolutePath];
  }
  const dir = path.dirname(fileAbsolutePath);
  const stem = match[1];
  const idxWidth = match[2].length;
  const countWidth = match[3].length;
  const ext = match[4];
  const paths: string[] = [];
  for (let i = 1; i <= count; i++) {
    paths.push(
      path.join(
        dir,
        `${stem}-${String(i).padStart(idxWidth, "0")}-of-${String(count).padStart(countWidth, "0")}${ext}`,
      ),
    );
  }
  return paths;
}

/**
 * Enriches cached GGUF metadata on demand with exact KV geometry and full-model
 * tensor byte breakdowns (spanning every shard of a split GGUF) for hardware
 * optimization.
 *
 * Gracefully falls back to `cachedMetadata` whenever the file is absent on disk
 * (such as unit tests using synthetic paths).
 *
 * @param fileAbsolutePath - Absolute path to the primary GGUF file.
 * @param cachedMetadata - Previously cached display metadata.
 * @returns Enriched metadata preserving file size and companion encoder flags.
 */
export async function enrichMetadataForOptimization(
  fileAbsolutePath: string,
  cachedMetadata: GgufDisplayMetadata,
): Promise<GgufDisplayMetadata> {
  const shardPaths = resolveGgufShardPaths(fileAbsolutePath);
  const isSplit = shardPaths.length > 1;
  const missingSplitShards =
    isSplit &&
    cachedMetadata.tensorBreakdown !== undefined &&
    ((cachedMetadata.tensorBreakdown.shardCount ?? 1) < shardPaths.length ||
      cachedMetadata.tensorBreakdown.totalBytes < cachedMetadata.fileSizeBytes * 0.85);
  const needsHeaderRefresh =
    cachedMetadata.tensorBreakdown === undefined ||
    cachedMetadata.kvFullKeyDimsPerToken === undefined ||
    (cachedMetadata.kvGeometryVersion ?? 0) < KV_GEOMETRY_VERSION ||
    cachedMetadata.fileSizeBytes <= 0 ||
    missingSplitShards;

  if (!needsHeaderRefresh) {
    return cachedMetadata;
  }

  try {
    const primaryFile = Bun.file(fileAbsolutePath);
    if (!(await primaryFile.exists())) {
      return cachedMetadata;
    }
    const freshPrimary = await parseGgufMetadata(fileAbsolutePath);
    const breakdowns: GgufTensorBreakdown[] = [];
    if (freshPrimary.tensorBreakdown) {
      breakdowns.push(freshPrimary.tensorBreakdown);
    }
    let combinedFileSizeBytes =
      Number.isFinite(primaryFile.size) && primaryFile.size > 0 ? primaryFile.size : 0;

    if (isSplit) {
      const siblingPaths = shardPaths.slice(1);
      const blockCount = freshPrimary.blockCount ?? cachedMetadata.blockCount;
      const siblingBreakdowns = new Array<GgufTensorBreakdown | undefined>(siblingPaths.length);
      const siblingSizes = new Array<number>(siblingPaths.length).fill(0);
      let nextIdx = 0;
      const workerCount = Math.min(SPLIT_SHARD_PARSE_CONCURRENCY, siblingPaths.length);
      await Promise.all(
        Array.from({ length: workerCount }, async () => {
          while (true) {
            const currentIdx = nextIdx++;
            if (currentIdx >= siblingPaths.length) break;
            const shardPath = siblingPaths[currentIdx];
            if (!shardPath) continue;
            try {
              const shardFile = Bun.file(shardPath);
              if (!(await shardFile.exists())) continue;
              const shardParsed = (await gguf(shardPath, { allowLocalFile: true })) as {
                tensorInfos?: GGUFTensorInfo[];
                tensorDataOffset?: bigint;
              };
              const shardSize = shardFile.size;
              if (Number.isFinite(shardSize) && shardSize > 0) {
                siblingSizes[currentIdx] = shardSize;
              }
              siblingBreakdowns[currentIdx] = summarizeGgufTensorBreakdown(
                shardParsed.tensorInfos,
                blockCount,
                shardSize > 0 ? shardSize : undefined,
                shardParsed.tensorDataOffset,
              );
            } catch {
              // Skip unreadable sibling shard; primary breakdown still applies.
            }
          }
        }),
      );
      for (const size of siblingSizes) combinedFileSizeBytes += size;
      for (const shardBreakdown of siblingBreakdowns) {
        if (shardBreakdown) breakdowns.push(shardBreakdown);
      }
    }

    const mergedBreakdown = mergeGgufTensorBreakdowns(breakdowns);
    const resolvedFileSizeBytes =
      cachedMetadata.fileSizeBytes > 0
        ? cachedMetadata.fileSizeBytes
        : combinedFileSizeBytes > 0
          ? combinedFileSizeBytes
          : cachedMetadata.fileSizeBytes;
    const enriched: GgufDisplayMetadata = {
      ...cachedMetadata,
      fileSizeBytes: resolvedFileSizeBytes,
      ...(freshPrimary.attentionKeyLength !== undefined
        ? { attentionKeyLength: freshPrimary.attentionKeyLength }
        : {}),
      ...(freshPrimary.attentionValueLength !== undefined
        ? { attentionValueLength: freshPrimary.attentionValueLength }
        : {}),
      ...(freshPrimary.attentionKeyLengthSwa !== undefined
        ? { attentionKeyLengthSwa: freshPrimary.attentionKeyLengthSwa }
        : {}),
      ...(freshPrimary.attentionValueLengthSwa !== undefined
        ? { attentionValueLengthSwa: freshPrimary.attentionValueLengthSwa }
        : {}),
      ...(freshPrimary.slidingWindowSize !== undefined
        ? { slidingWindowSize: freshPrimary.slidingWindowSize }
        : {}),
      ...(freshPrimary.fullAttentionLayerCount !== undefined
        ? { fullAttentionLayerCount: freshPrimary.fullAttentionLayerCount }
        : {}),
      ...(freshPrimary.swaLayerCount !== undefined
        ? { swaLayerCount: freshPrimary.swaLayerCount }
        : {}),
      ...(freshPrimary.recurrentLayerCount !== undefined
        ? { recurrentLayerCount: freshPrimary.recurrentLayerCount }
        : {}),
      ...(freshPrimary.recurrentStateBytes !== undefined
        ? { recurrentStateBytes: freshPrimary.recurrentStateBytes }
        : {}),
      kvGeometryVersion: KV_GEOMETRY_VERSION,
      ...(freshPrimary.kvFullKeyDimsPerToken !== undefined
        ? { kvFullKeyDimsPerToken: freshPrimary.kvFullKeyDimsPerToken }
        : {}),
      ...(freshPrimary.kvFullValueDimsPerToken !== undefined
        ? { kvFullValueDimsPerToken: freshPrimary.kvFullValueDimsPerToken }
        : {}),
      ...(freshPrimary.kvSwaKeyDimsPerToken !== undefined
        ? { kvSwaKeyDimsPerToken: freshPrimary.kvSwaKeyDimsPerToken }
        : {}),
      ...(freshPrimary.kvSwaValueDimsPerToken !== undefined
        ? { kvSwaValueDimsPerToken: freshPrimary.kvSwaValueDimsPerToken }
        : {}),
      ...(freshPrimary.sharedKvLayers !== undefined
        ? { sharedKvLayers: freshPrimary.sharedKvLayers }
        : {}),
      ...(freshPrimary.perLayerInputEmbeddingLength !== undefined
        ? { perLayerInputEmbeddingLength: freshPrimary.perLayerInputEmbeddingLength }
        : {}),
      ...(freshPrimary.expertCount !== undefined ? { expertCount: freshPrimary.expertCount } : {}),
      ...(freshPrimary.expertUsedCount !== undefined
        ? { expertUsedCount: freshPrimary.expertUsedCount }
        : {}),
      ...(mergedBreakdown ? { tensorBreakdown: mergedBreakdown } : {}),
    };

    try {
      const stat = await primaryFile.stat();
      await updateCachedGgufMetadataPreservingMmproj(fileAbsolutePath, stat.mtimeMs, enriched);
    } catch {
      // Cache persistence is best-effort (e.g. unit tests without an open DB).
    }

    return enriched;
  } catch {
    return cachedMetadata;
  }
}
