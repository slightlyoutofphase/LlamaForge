/**
 * @packageDocumentation
 * GGUF metadata parsing using @huggingface/gguf.
 */
import { gguf } from "@huggingface/gguf";
import { templateSupportsToolCalling } from "../shared/templateCapabilities";
import type { GgufDisplayMetadata } from "../shared/types";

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
 * Parses a GGUF file and extracts display metadata.
 *
 * @param fileAbsolutePath - The absolute path to the local GGUF file.
 * @returns A promise that resolves to the {@link GgufDisplayMetadata} extracted from the file.
 * @throws {Error} If the GGUF file cannot be parsed or access is denied.
 */
export async function parseGgufMetadata(fileAbsolutePath: string): Promise<GgufDisplayMetadata> {
  assertLocalGgufPath(fileAbsolutePath);
  const { metadata } = (await gguf(fileAbsolutePath, { allowLocalFile: true })) as {
    metadata: Record<string, string | number | bigint | boolean | unknown>;
  };

  const arch = String(metadata?.["general.architecture"] || "unknown");

  const ctx = metadata?.[`${arch}.context_length`];
  const emb = metadata?.[`${arch}.embedding_length`];
  const headCount = metadata?.[`${arch}.attention.head_count`];
  const headCountKv = metadata?.[`${arch}.attention.head_count_kv`];
  const keyLen = metadata?.[`${arch}.attention.key_length`];
  const valueLen = metadata?.[`${arch}.attention.value_length`];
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

  const attentionKeyLength = readGgufNumericOrAverage(keyLen, true);
  const attentionValueLength = readGgufNumericOrAverage(valueLen, true);
  const perLayerInputEmbeddingLength = readGgufNumericOrAverage(perLayerInputEmb, true);
  const sharedKvLayers = readGgufNumericOrAverage(sharedKv, true);
  const parsedExpertCount = readGgufNumericOrAverage(expertCountRaw, true);
  const parsedExpertUsedCount = readGgufNumericOrAverage(expertUsedCountRaw, true);
  const parsedFeedForward = readGgufNumericOrAverage(ffLen, true);

  return {
    architecture: arch,
    name: String(metadata?.["general.name"] || "Unknown"),
    fileSizeBytes: 0, // This should be populated by the caller using fs.statSync
    contextLength: readGgufNumericOrAverage(ctx, true),
    embeddingLength: readGgufNumericOrAverage(emb, true),
    attentionHeadCount: readGgufNumericOrAverage(headCount, true),
    attentionHeadCountKv: readGgufNumericOrAverage(headCountKv, true),
    ...(attentionKeyLength !== undefined ? { attentionKeyLength } : {}),
    ...(attentionValueLength !== undefined ? { attentionValueLength } : {}),
    ...(perLayerInputEmbeddingLength !== undefined ? { perLayerInputEmbeddingLength } : {}),
    ...(sharedKvLayers !== undefined ? { sharedKvLayers } : {}),
    blockCount: readGgufNumericOrAverage(blockCount, true),
    ...(parsedExpertCount !== undefined ? { expertCount: Math.round(parsedExpertCount) } : {}),
    ...(parsedExpertUsedCount !== undefined
      ? { expertUsedCount: Math.round(parsedExpertUsedCount) }
      : {}),
    feedForwardLength: parsedFeedForward !== undefined ? Math.round(parsedFeedForward) : undefined,
    quantType:
      typeof metadata?.["general.file_type"] === "number"
        ? describeGgufQuantization(metadata["general.file_type"] as number)
        : undefined,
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
