/**
 * @packageDocumentation
 * Shared data structures and WebSocket frame definitions.
 * Provides a unified type system for both server (Bun) and client (Vite).
 */

/**
 * llama-server `--spec-type` values supported by load presets.
 * `off` omits the flag entirely.
 */
export type SpeculativeDecodeType =
  "off" | "draft-simple" | "draft-mtp" | "draft-dflash" | "draft-dspark" | "draft-eagle3";

/**
 * `--spec-type` values that load a sidecar draft GGUF via `--spec-draft-model`.
 */
export type DraftSpeculativeType = Exclude<SpeculativeDecodeType, "off">;

/**
 * Sidecar draft types that cannot be loaded as a simple draft model.
 */
export type SpecializedDraftSpecType = Exclude<DraftSpeculativeType, "draft-simple">;

/**
 * Draft `--spec-type` values accepted by llama-server for a sidecar GGUF.
 */
export const DRAFT_SPEC_TYPES: readonly DraftSpeculativeType[] = [
  "draft-simple",
  "draft-mtp",
  "draft-dflash",
  "draft-dspark",
  "draft-eagle3",
];

/**
 * Specialized sidecar types that must not be injected into `draft-simple` mode.
 */
export const SPECIALIZED_DRAFT_SPEC_TYPES: readonly SpecializedDraftSpecType[] = [
  "draft-mtp",
  "draft-dflash",
  "draft-dspark",
  "draft-eagle3",
];

/**
 * Every speculative decoding mode persistable on a load preset, including Off.
 */
export const SPECULATIVE_DECODE_TYPES: readonly SpeculativeDecodeType[] = [
  "off",
  ...DRAFT_SPEC_TYPES,
];

/**
 * GPU layer offload target for llama-server `--n-gpu-layers`.
 * - `"auto"`: delegates layer and MoE placement to llama-server's `--fit` solver.
 * - `"all"` or `-1`: offloads every layer to GPU.
 * - Non-negative integer (`0..10000`): offloads that exact number of layers.
 */
export type GpuLayersValue = number | "auto" | "all";

/**
 * Automatic device-memory fitting mode passed as llama-server `--fit`.
 */
export type MemoryFitMode = "on" | "off";

/**
 * One LoRA adapter entry attached to a model load preset.
 */
export interface LoraAdapterConfig {
  /** Absolute local filesystem path to the `.gguf` LoRA adapter file. */
  path: string;
  /** Scaling factor applied to the adapter (default `1.0`; `0` loads without applying; negative values invert). */
  scale: number;
  /** Whether this adapter is loaded when starting llama-server (defaults to `true`). */
  enabled?: boolean | undefined;
}

/**
 * Local GGUF LoRA adapter discovered by scanning the configured models directory.
 */
export interface DiscoveredLoraAdapter {
  /** Absolute path to the LoRA `.gguf` file. */
  path: string;
  /** Display name extracted from GGUF metadata or filename stem. */
  name: string;
  /** Target model architecture from `general.architecture` (e.g. `"gemma4"`). */
  architecture: string;
  /** File size of the LoRA adapter in bytes. */
  fileSizeBytes: number;
  /** Optional base model display name from `general.base_model.0.name`. */
  baseModelName?: string | undefined;
}

/**
 * Runtime LoRA adapter state reported by llama-server's `/lora-adapters` endpoint.
 */
export interface RuntimeLoraAdapter {
  /** Zero-based adapter index assigned by llama-server in load order. */
  id: number;
  /** Adapter file path reported by llama-server. */
  path: string;
  /** Active scaling factor currently applied by llama-server. */
  scale: number;
}

/**
 * Configuration parameters for loading a GGUF model into llama-server.
 * Maps mostly to CLI flags for fine-tuned control over the inference engine.
 */
export interface ModelLoadConfig {
  /** Absolute path to the main .gguf model file. */
  modelPath: string;
  /** Optional path to a multimodal projection file (for vision/audio). */
  mmProjPath?: string | undefined;
  /**
   * Whether to load a companion multimodal projector (`--mmproj`) when available.
   * Defaults to `true`; set to `false` to reclaim VRAM for pure text chats.
   */
  loadMmproj?: boolean | undefined;
  /** Optional LoRA adapter GGUF files and scales loaded alongside the base model. */
  loraAdapters?: LoraAdapterConfig[] | undefined;
  /** Speculative decoding mode. */
  specType?: SpeculativeDecodeType | undefined;
  /** Absolute path to the draft model GGUF file. */
  specDraftModelPath?: string | undefined;
  /** Maximum number of draft tokens to generate. */
  specDraftNMax?: number | undefined;
  /** Minimum number of draft tokens (`--spec-draft-n-min`, llama-server default 0). */
  specDraftNMin?: number | undefined;
  /** Minimum probability for draft token acceptance. */
  specDraftPMin?: number | undefined;
  /** Size of the context window in tokens. */
  contextSize: number;
  /** Whether to enable context shifting (KV cache reuse). */
  contextShift: boolean;
  /** Number of model layers to offload to the GPU (`"auto"`, `"all"`, `-1`, or exact count). */
  gpuLayers: GpuLayersValue;
  /** Whether llama-server adjusts unset arguments to fit device memory (`--fit on|off`). */
  fit?: MemoryFitMode | undefined;
  /** Target free VRAM margin in MiB per device for `--fit` (`--fit-target N`; unset = llama-server default 1024). */
  fitTargetMib?: number | undefined;
  /** Keep dense FFN weights of the first N layers in CPU (`--n-cpu-ffn N`, `0` = disabled; for MoE use `--n-cpu-moe`). */
  nCpuFfn?: number | undefined;
  /** Keep all Mixture of Experts (MoE) routed expert weights on the CPU (`--cpu-moe`). */
  cpuMoe?: boolean | undefined;
  /** Keep the MoE routed expert weights of the first N layers on the CPU (`--n-cpu-moe N`). */
  nCpuMoe?: number | undefined;
  /** GPU cache size in MiB for CPU-offloaded MoE experts (`--moe-cache-mib N`, `0` = disabled). */
  moeCacheMib?: number | undefined;
  /** Share (`0..1`) of MoE cache misses computed on CPU instead of uploading to GPU (`--moe-cache-cpu-share F`). */
  moeCacheCpuShare?: number | undefined;
  /** Number of compute threads. */
  threads: number;
  /** Physical batch size for input processing. */
  batchSize: number;
  /** Logical batch size. */
  microBatchSize: number;
  /** Number of threads to use during batch and prompt processing. Defaults to threads. */
  threadsBatch?: number;
  /** RoPE scaling strategy for extended context. */
  ropeScaling: "none" | "linear" | "yarn";
  /** Base frequency for RoPE. */
  ropeFreqBase: number;
  /** Frequency scale for RoPE. */
  ropeFreqScale: number;
  /** Quantization format for Key cache. */
  kvCacheTypeK: "f16" | "f32" | "bf16" | "q8_0" | "q4_0" | "q4_1" | "iq4_nl" | "q5_0" | "q5_1";
  /** Quantization format for Value cache. */
  kvCacheTypeV: "f16" | "f32" | "bf16" | "q8_0" | "q4_0" | "q4_1" | "iq4_nl" | "q5_0" | "q5_1";
  /** Whether to use unified KV cache shared across sequences. */
  kvUnified?: boolean;
  /** Enable memory locking to prevent swapping. */
  mlock: boolean;
  /** Disable memory mapping (mmap). */
  noMmap: boolean;
  /** Enable continuous batching. */
  contBatching: boolean;
  /** Flash Attention configuration. */
  flashAttn: "on" | "off" | "auto";
  /** Full-size SWA cache. */
  swaFull: boolean;
  /** Disable KV offload. */
  noKvOffload: boolean;
  /** Cache reuse. */
  cacheReuse: number;
  /** Maximum RAM prompt-cache size in MiB (`--cache-ram N`; `-1` = unlimited, `0` = disabled, unset = llama-server default 8192). */
  cacheRamMib?: number | undefined;
  /**
   * Whether to persist slot 0's KV prompt cache to disk across chat switches and reloads (`--slot-save-path`).
   * Defaults to `false` (disabled, matching llama-server's `--slot-save-path` default).
   */
  slotCacheEnabled?: boolean | undefined;
  /** Max number of context checkpoints per slot (ctx-checkpoints). */
  contextCheckpoints?: number;
  /** ID of the main GPU to use. */
  mainGpu?: number;
  /** Tensor split ratios across multiple GPUs. */
  tensorSplit?: number[];
  /** NUMA (Non-Uniform Memory Access) optimization strategy. */
  numa?: "distribute" | "isolate" | "numactl";
  /** Server log verbosity level. */
  logLevel?: number;
  /** Fixed seed override for reproducibility. */
  seedOverride?: number;
  /** Jinja chat-template body written to a temp file at load time. */
  chatTemplateContent?: string;
  /** Maximum number of image tokens for dynamic image resolution at model load time. */
  imageMaxTokens?: number;
  /**
   * Minimum number of image tokens. Always emitted alongside `--image-max-tokens`
   * (defaults to 70 when unset).
   */
  imageMinTokens?: number;
  /**
   * Target video frame rate passed as llama-server `--video-fps`.
   * Defaults to 4 when unset.
   */
  videoFps?: number | undefined;
  /** ID of the preset used to generate this config. */
  presetId?: string;
}

/**
 * Request payload for loading a model into llama-server.
 * Extends the CLI-backed load config with runtime-only preset state.
 */
export interface LoadModelRequest extends ModelLoadConfig {
  /** Optional thinking tag override associated with the selected load preset. */
  thinkingTagOverride?: ThinkingTagConfig | undefined;
}

/**
 * Per-block tensor byte sizes extracted from a GGUF file's tensor table.
 */
export interface GgufLayerTensorBytes {
  /** Attention, norm, router, and recurrent/SSM tensor bytes in this block. */
  attentionBytes: number;
  /** Dense FFN and shared-expert weight bytes in this block. */
  denseFfnBytes: number;
  /** Routed MoE expert tensor bytes (`*_exps`) in this block. */
  moeExpertBytes: number;
}

/**
 * Exact tensor payload breakdown measured from GGUF tensor headers (across all shards).
 */
export interface GgufTensorBreakdown {
  /** Total tensor payload bytes measured across all tensors. */
  totalBytes: number;
  /** Non-block tensors: token embeddings, output head, final norm, and PLE tables. */
  nonLayerBytes: number;
  /** Per-layer input embedding (PLE) tensor bytes (subset of {@link nonLayerBytes}). */
  perLayerEmbeddingBytes: number;
  /** Aggregate attention, norm, and recurrent/SSM tensor bytes across all blocks. */
  attentionBytes: number;
  /** Aggregate dense FFN and shared-expert tensor bytes across all blocks. */
  denseFfnBytes: number;
  /** Aggregate routed MoE expert tensor bytes across all blocks. */
  moeExpertBytes: number;
  /** Optional per-block breakdown ordered `[0..blockCount-1]` for exact prefix offload math. */
  perLayer?: GgufLayerTensorBytes[] | undefined;
  /** Number of GGUF shards aggregated into this breakdown (`1` for standalone GGUFs). */
  shardCount?: number | undefined;
}

/**
 * Metadata extracted from a GGUF file for display and optimization purposes.
 */
export interface GgufDisplayMetadata {
  /** The model architecture, such as "llama" or "mistral". */
  architecture: string;
  /** Canonical model name or display title extracted from GGUF metadata. */
  name: string;
  /** GGUF file size in bytes. */
  fileSizeBytes: number;
  /** Maximum supported token context length for this model. */
  contextLength: number | undefined;
  /** Embedding dimension length, if supported by the model. */
  embeddingLength: number | undefined;
  /** Total number of attention heads in the transformer. */
  attentionHeadCount: number | undefined;
  /** Number of key/value attention heads, if separate from the main attention heads. */
  attentionHeadCountKv: number | undefined;
  /** Per-head key dimension from `${arch}.attention.key_length`, when explicitly present. */
  attentionKeyLength?: number | undefined;
  /** Per-head value dimension from `${arch}.attention.value_length`, when explicitly present. */
  attentionValueLength?: number | undefined;
  /** Per-head SWA key dimension from `${arch}.attention.key_length_swa`, when explicitly present. */
  attentionKeyLengthSwa?: number | undefined;
  /** Per-head SWA value dimension from `${arch}.attention.value_length_swa`, when explicitly present. */
  attentionValueLengthSwa?: number | undefined;
  /** Sliding-window attention span in tokens from `${arch}.attention.sliding_window`, when positive. */
  slidingWindowSize?: number | undefined;
  /** Number of non-shared layers using full-context attention (allocating KV up to `n_ctx`). */
  fullAttentionLayerCount?: number | undefined;
  /** Number of non-shared layers using sliding-window attention (allocating bounded SWA KV). */
  swaLayerCount?: number | undefined;
  /** Number of recurrent/SSM/linear-attention layers (fixed state, zero token-growing KV cache). */
  recurrentLayerCount?: number | undefined;
  /** Fixed recurrent/SSM state footprint in bytes across recurrent layers (independent of context length). */
  recurrentStateBytes?: number | undefined;
  /** Schema version of parsed KV geometry so cached GGUF rows auto-refresh after parser upgrades. */
  kvGeometryVersion?: number | undefined;
  /** Total K elements per context token across all non-shared full-attention layers. */
  kvFullKeyDimsPerToken?: number | undefined;
  /** Total V elements per context token across all non-shared full-attention layers. */
  kvFullValueDimsPerToken?: number | undefined;
  /** Total K elements per SWA token across all non-shared sliding-window layers. */
  kvSwaKeyDimsPerToken?: number | undefined;
  /** Total V elements per SWA token across all non-shared sliding-window layers. */
  kvSwaValueDimsPerToken?: number | undefined;
  /**
   * Per-layer input embedding width from `${arch}.embedding_length_per_layer_input`,
   * when positive (e.g. `256` on Gemma 4 E2B/E4B edge checkpoints).
   */
  perLayerInputEmbeddingLength?: number | undefined;
  /**
   * Number of KV-shared layers from `${arch}.attention.shared_kv_layers`,
   * when positive (e.g. `20` on Gemma 4 E2B, `18` on Gemma 4 E4B).
   */
  sharedKvLayers?: number | undefined;
  /** Number of transformer blocks or layers. */
  blockCount: number | undefined;
  /** Total routed expert count from `${arch}.expert_count` on MoE models, when positive. */
  expertCount?: number | undefined;
  /** Active experts per token from `${arch}.expert_used_count` on MoE models, when positive. */
  expertUsedCount?: number | undefined;
  /** Size of the feed-forward network layer. */
  feedForwardLength: number | undefined;
  /** Quantization type string from GGUF metadata. */
  quantType: string | undefined;
  /** Exact tensor byte breakdown measured from GGUF tensor headers, when available. */
  tensorBreakdown?: GgufTensorBreakdown | undefined;
  /** Whether the model contains a vision encoder. */
  hasVisionEncoder: boolean;
  /** Whether the model contains an audio encoder. */
  hasAudioEncoder: boolean;
  /**
   * Whether the GGUF-embedded Jinja chat template can describe tools and replay
   * `tool_calls`. Derived at scan time; not a GGUF boolean like vision/audio.
   */
  hasToolCalling: boolean;
  /** Whether the model is a draft/assistant model for speculative decoding. */
  isDraftModel: boolean;
  /** Whether the GGUF file is a LoRA adapter (`general.type = adapter` / `adapter.type = lora`). */
  isLoraAdapter?: boolean | undefined;
  /** Optional base model name from `general.base_model.0.name` (common on adapters/finetunes). */
  baseModelName?: string | undefined;
  /** Recommended temperature default from the model metadata. */
  defaultTemperature: number | undefined;
  /** Recommended top-k default. */
  defaultTopK: number | undefined;
  /** Recommended top-p default. */
  defaultTopP: number | undefined;
  /** Recommended minimum top-p default. */
  defaultMinP: number | undefined;
  /** Recommended repeat penalty default. */
  defaultRepeatPenalty: number | undefined;
  /** Optional default chat template from the model metadata. */
  chatTemplate: string | undefined;
}

/**
 * Represents a single model file entry in the model library tree.
 */
export interface ModelEntry {
  /** Publisher or namespace for the model. */
  publisher: string;
  /** Model display name. */
  modelName: string;
  /** Absolute path to the primary GGUF model file. */
  primaryPath: string;
  /** Optional path to an associated multimodal projection file. */
  mmProjPath?: string | undefined;
  /** Optional path to an associated draft model for speculative decoding. */
  draftModelPath?: string | undefined;
  /**
   * llama-server `--spec-type` required by {@link draftModelPath}.
   * Specialized companions (`gemma4-assistant`, DFlash, DSpark, Eagle3) must not
   * be loaded as `draft-simple`.
   */
  draftSpecType?: DraftSpeculativeType | undefined;
  /** Optional metadata extracted from the GGUF file. */
  metadata?: GgufDisplayMetadata | undefined;
}

/**
 * Configuration for parsing and displaying thinking tokens/tags in model responses.
 */
export interface ThinkingTagConfig {
  /** Opening tag string used to delimit thinking content. */
  openTag: string;
  /** Closing tag string used to delimit thinking content. */
  closeTag: string;
  /** Optional token passed to the chat template as `enable_token` when set. */
  enableToken: string | undefined;
}

/**
 * Status representation tracking the underlying target `llama-server`.
 */
export type LlamaServerStatus = "idle" | "loading" | "running";

/**
 * Performance metrics returned by llama-server after a completion request.
 */
export interface LlamaTimings {
  /** Total predicted generation time in milliseconds. */
  predicted_ms: number;
  /** Total predicted token count. */
  predicted_n: number;
  /** Predicted tokens generated per second. */
  predicted_per_second: number;
  /** Average milliseconds per predicted token. */
  predicted_per_token_ms: number;
  /** Time spent evaluating the prompt in milliseconds. */
  prompt_ms: number;
  /**
   * Prompt tokens processed for this request.
   * On `/v1/chat/completions` this excludes tokens reused from cache (`cache_n`).
   */
  prompt_n: number;
  /** Prompt throughput in tokens per second. */
  prompt_per_second: number;
  /** Average milliseconds per prompt token. */
  prompt_per_token_ms: number;
  /**
   * Prompt tokens reused from the prompt cache.
   * This is the `/v1/chat/completions` name. Context occupancy is
   * `cache_n + prompt_n + predicted_n`.
   */
  cache_n?: number;
  /**
   * Legacy `/completion` count of prompt tokens reused from cache.
   * Used only when `cache_n` is absent.
   */
  tokens_cached?: number;
  /**
   * Legacy `/completion` count of prompt tokens evaluated in total.
   * Used only when `cache_n` is absent.
   */
  tokens_evaluated?: number;
  /** Optional number of speculative draft tokens proposed. */
  draft_n?: number;
  /** Optional number of speculative draft tokens accepted. */
  draft_n_accepted?: number;
  /** Alternate llama-server name for accepted draft tokens. */
  n_draft_accepted?: number;
}

/**
 * Persisted response metrics for a completed assistant message.
 */
export interface MessageMetrics {
  /** Number of output tokens produced for the message. */
  predictedTokens: number;
  /** Output token throughput in tokens per second. */
  tokensPerSecond: number;
  /** Number of prompt tokens evaluated for the request. */
  promptTokens: number;
  /** Prompt evaluation throughput in tokens per second. */
  promptTokensPerSecond: number;
  /** Number of prompt tokens reused from cache. */
  cachedPromptTokens: number;
  /** Number of prompt tokens evaluated by the model. */
  evaluatedPromptTokens: number;
  /** Generation (decode) duration in milliseconds. */
  generationMs?: number;
  /** Prompt-evaluation duration in milliseconds. */
  promptMs?: number;
  /** Wall-clock duration of the thinking/reasoning phase in milliseconds. */
  thinkingDurationMs?: number;
  /** Reason the generation stopped. */
  stopReason?:
    | "eos"
    | "max_tokens"
    | "stop_string"
    | "error"
    | "contextLengthReached"
    | "tool_calls"
    | "cancelled";
  /**
   * How the thinking trace was extracted for this message.
   * `native` is llama-server `reasoning_content`; `tags` is in-stream delimiters.
   */
  thinkingSource?: "native" | "tags";
  /** Number of speculative draft tokens proposed, when reported. */
  draftTokens?: number;
  /** Number of speculative draft tokens accepted, when reported. */
  draftTokensAccepted?: number;
}

/**
 * Websocket packet representation for an incremental generation delta token.
 */
export interface WsTokenFrame {
  /** Packet type identifier for a token stream message. */
  type: "token";
  /** Chat session identifier. */
  chatId: string;
  /** Message identifier for the assistant response. */
  messageId: string;
  /** Optional generation session identifier. */
  generationId?: string | undefined;
  /** Delta text emitted by the model. */
  delta: string;
  /** Optional thinking trace delta content. */
  thinkingDelta?: string | undefined;
  /** Character length of accumulated visible content immediately before `delta`. */
  contentOffset?: number | undefined;
  /** Character length of accumulated thinking content immediately before `thinkingDelta`. */
  thinkingOffset?: number | undefined;
  /** Optional number of cached tokens in this delta. */
  tokensCached?: number | undefined;
  /** Optional prompt token count associated with this packet. */
  promptTokens?: number | undefined;
  /** Optional current context size in tokens. */
  contextSize?: number | undefined;
  /** Exact cumulative predicted tokens reported by llama-server (`timings.predicted_n`). */
  predictedTokens?: number | undefined;
  /** Live token generation speed in tokens/second (`timings.predicted_per_second`). */
  tokensPerSecond?: number | undefined;
  /**
   * Wall-clock thinking duration once the think block has closed.
   * Present on later token frames so the thought bubble can freeze its timer
   * while the visible answer is still streaming.
   */
  thinkingDurationMs?: number | undefined;
}

/**
 * Live prompt-evaluation progress frame emitted while llama-server prefills text and media tokens.
 */
export interface WsPromptProgressFrame {
  /** Packet type identifier for prompt-evaluation progress events. */
  type: "prompt_progress";
  /** Chat session identifier. */
  chatId: string;
  /** Message identifier for the pending assistant response. */
  messageId: string;
  /** Optional generation session identifier. */
  generationId?: string | undefined;
  /** Number of prompt tokens evaluated so far. */
  processed: number;
  /** Total number of prompt tokens in this completion request. */
  total: number;
  /** Number of prompt tokens reused from KV cache. */
  cache: number;
  /** Loaded context window size in tokens. */
  contextSize?: number | undefined;
}

/**
 * Websocket packet boundary describing generation completion and final timings.
 */
export interface WsStopFrame {
  /** Packet type identifier for a generation stop event. */
  type: "stop";
  /** Chat session identifier. */
  chatId: string;
  /** Message identifier for the completed assistant message. */
  messageId: string;
  /** Optional generation session identifier. */
  generationId?: string | undefined;
  /** Reason the generation stopped. */
  stopReason:
    | "eos"
    | "max_tokens"
    | "stop_string"
    | "error"
    | "contextLengthReached"
    | "tool_calls"
    | "cancelled";
  /** Timing metrics for the completed generation. */
  timings: LlamaTimings;
  /** Optional total prompt tokens used. */
  promptTokens?: number;
  /** Optional context size at stop time. */
  contextSize?: number;
  /** Optional full assembled assistant content. */
  fullContent?: string;
  /** Optional raw content before any normalization. */
  fullRawContent?: string;
  /** Optional thinking trace content captured during generation. */
  fullThinking?: string;
  /** Optional wall-clock duration of the thinking phase in milliseconds. */
  thinkingDurationMs?: number;
  /** Optional updated swipe variants when the assistant turn has multiple swipes. */
  swipes?: MessageSwipe[] | undefined;
  /** Optional zero-based active swipe index matching {@link swipes}. */
  activeSwipeIndex?: number | undefined;
}

/**
 * Event-driven error packet propagating backend generation context failures explicitly to clients.
 */
export interface WsErrorFrame {
  /** Packet type identifier for an error event. */
  type: "error";
  /** Chat session identifier. */
  chatId: string;
  /** Optional message identifier associated with the error. */
  messageId?: string | undefined;
  /** Optional generation session identifier associated with the error. */
  generationId?: string | undefined;
  /** Error message describing the failure. */
  message: string;
}

/**
 * Raw streaming context output payload tracking `stdout/stderr` natively from the target server process.
 */
export interface WsLogFrame {
  /** Packet type identifier for a log event. */
  type: "log";
  /** Severity level for this log entry. */
  level: "info" | "warn" | "error" | "debug" | "server";
  /** Log message body. */
  body: string;
  /** Timestamp when the log was emitted. */
  ts: number;
}

/**
 * Dedicated boundary for UI clients monitoring if a model needs explicit hardware-loading contexts.
 */
export interface WsServerStatusFrame {
  /** Packet type identifier for server-status events. */
  type: "server_status";
  /** Current server status. */
  status: LlamaServerStatus;
}

/**
 * Real-time model loading progress emitted from `llama-server`'s `/models/sse` endpoint.
 */
export interface WsLoadProgressFrame {
  /** Packet type identifier for model-loading progress events. */
  type: "load_progress";
  /** Overall percentage (`0`–`100`), or `null` while indeterminate. */
  progress: number | null;
  /** Active loading stage (`starting`, `text_model`, `spec_model`, `mmproj_model`, `finalizing`). */
  stage: string;
  /** Human-readable status description for the active loading stage. */
  detail?: string | undefined;
}

/**
 * Asynchronous response payload for automatically determining short display names for active conversations.
 */
export interface WsAutonameFrame {
  /** Packet type identifier for an autoname result. */
  type: "autoname_result";
  /** Chat session identifier. */
  chatId: string;
  /** Suggested display name for the chat. */
  name: string;
}

/**
 * Trigger packet demanding client-side explicitly verify or populate tool calls asynchronously.
 */
export interface WsToolCallFrame {
  /** Packet type identifier for a tool call request. */
  type: "tool_call";
  /** Chat session identifier. */
  chatId: string;
  /** Message identifier for the tool call. */
  messageId: string;
  /** Optional generation session identifier. */
  generationId?: string | undefined;
  /** Tool calls included in this request. */
  toolCalls: {
    /** Unique tool call identifier. */
    id: string;
    /** Tool call payload type, always "function". */
    type: "function";
    /** Metadata for invoking the tool function. */
    function: {
      /** Function name to invoke. */
      name: string;
      /** JSON string of tool arguments. */
      arguments: string;
    };
  }[];
}

/**
 * Explicit state transition for the tool-approval phase of a generation.
 */
export interface WsToolApprovalStateFrame {
  /** Packet type identifier for tool-approval state changes. */
  type: "tool_approval_state";
  /** Chat session identifier. */
  chatId: string;
  /** Message identifier for the assistant message awaiting approval. */
  messageId: string;
  /** Optional generation session identifier. */
  generationId?: string | undefined;
  /** Whether the generation is currently blocked on user approval. */
  pending: boolean;
  /** Whether execution should resume after leaving the approval phase. */
  resumeGeneration?: boolean | undefined;
  /** Optional active tool call identifier. */
  toolCallId?: string | undefined;
  /** Reason for the state transition. */
  reason?:
    | "awaiting_user"
    | "approved"
    | "rejected"
    | "timeout"
    | "cancelled"
    | "disconnected"
    | "unloaded"
    | undefined;
}

/**
 * Broadcast wrapper directly sending standard explicitly populated ChatMessage models safely over websocket tunnels.
 */
export interface WsMessageFrame {
  /** Packet type identifier for a chat message event. */
  type: "message";
  /** Chat session identifier. */
  chatId: string;
  /** Chat message payload. */
  message: ChatMessage;
}

/**
 * Unified type representing all potential messages a server may emit natively across connected websocket channels.
 */
export interface WsPresetsUpdatedFrame {
  type: "presets_updated";
}

/**
 * Lightweight keepalive frame exchanged by the browser and the Bun server.
 *
 * Protocol-level WebSocket pongs can sit behind a token flood, so both sides
 * also speak this application frame. Receiving one means that side is still
 * scheduled and the socket is still delivering data.
 */
export interface WsHeartbeatFrame {
  /** Packet type identifier for a keepalive. */
  type: "heartbeat";
  /** Sender clock in milliseconds, when the sender included one. */
  ts?: number;
}

export type WsFrame =
  | WsTokenFrame
  | WsPromptProgressFrame
  | WsStopFrame
  | WsErrorFrame
  | WsLogFrame
  | WsServerStatusFrame
  | WsLoadProgressFrame
  | WsAutonameFrame
  | WsToolCallFrame
  | WsToolApprovalStateFrame
  | WsMessageFrame
  | WsPresetsUpdatedFrame
  | WsHeartbeatFrame;

/**
 * Configuration payload enabling explicitly formatted JSON definitions mapping functions for standard LLM tool calling contexts.
 */
export interface ToolDefinition {
  /** Unique name of the tool. */
  name: string;
  /** Human-readable description of the tool. */
  description: string;
  /** JSON schema parameters for the tool payload. */
  parameters: Record<string, unknown>;
}

/**
 * Execution context passed as an optional second argument to a tool's `execute` method.
 */
export interface ToolExecutionContext {
  /** Signal aborted when the generation is cancelled or the tool execution times out. */
  signal?: AbortSignal | undefined;
}

/**
 * Executable tool module shape used by built-in and user TypeScript tools.
 *
 * Every tool file must default-export an object matching this interface:
 * `{ name, description, parameters, execute }`.
 */
export interface LlamaForgeTool extends ToolDefinition {
  /**
   * Runs the tool with the model's parsed JSON arguments after user approval.
   *
   * @param args - Object decoded from the tool-call arguments JSON string.
   * @param context - Optional execution context providing cancellation/timeout signaling.
   * @returns A JSON-serializable result, or a pre-serialized JSON string.
   */
  execute(
    args: Record<string, unknown>,
    context?: ToolExecutionContext,
  ): Promise<unknown> | unknown;
}

/**
 * Whether a discovered tool ships with LlamaForge or was loaded from a user tools folder.
 */
export type ToolSource = "builtin" | "user";

/**
 * Tool metadata returned to the client for inference-preset toggles.
 * The `execute` implementation is never serialized over the API.
 */
export interface AvailableTool extends ToolDefinition {
  /** Origin of the tool module. */
  source: ToolSource;
  /** Basename of the TypeScript file that exported the tool. */
  fileName: string;
}

/**
 * Specific configuration dictating format compliance boundaries like nested strict object hierarchies via JSON forms.
 */
export interface StructuredOutputConfig {
  /** Whether structured output generation is enabled. */
  enabled: boolean;
  /** Schema used to validate structured output. */
  schema: Record<string, unknown>;
}

/**
 * Enumerated strategies for evaluating the context length boundaries explicitly handling model overflow contexts natively.
 */
export type ContextOverflowPolicy = "StopAtLimit" | "TruncateMiddle" | "RollingWindow";

/**
 * Sampler stage identifiers accepted by llama-server's `--samplers` / per-request `samplers` chain.
 */
export type SamplerName =
  | "penalties"
  | "dry"
  | "top_n_sigma"
  | "top_k"
  | "typ_p"
  | "top_p"
  | "min_p"
  | "xtc"
  | "temperature";

/**
 * Default llama-server sampler chain execution order.
 */
export const DEFAULT_SAMPLER_ORDER: readonly SamplerName[] = [
  "penalties",
  "dry",
  "top_n_sigma",
  "top_k",
  "typ_p",
  "top_p",
  "min_p",
  "xtc",
  "temperature",
];

/**
 * Database representation natively governing settings for text completion API parameter bindings natively mapping onto the target inference server.
 */
export interface InferencePreset {
  /** Unique preset ID. */
  id: string;
  /** Human-readable inference preset name. */
  name: string;
  /** Optional source model path for this preset. */
  sourceModelPath?: string | undefined;
  /** Whether this preset is the default preset. */
  isDefault: boolean;
  /** Sampling temperature for generation. */
  temperature: number;
  /** Top-k sampling parameter. */
  topK: number;
  /** Top-p sampling parameter. */
  topP: number;
  /** Minimum top-p value for nucleus sampling. */
  minP: number;
  /** Repetition penalty applied during generation. */
  repeatPenalty: number;
  /** Number of tokens to use for repeat penalty history. */
  repeatLastN: number;

  /** Typical p parameter for generation. */
  typicalP: number;
  /** Presence penalty for token selection. */
  presencePenalty: number;
  /** Frequency penalty for token selection. */
  frequencyPenalty: number;
  /** Mirostat algorithm mode. */
  mirostat: 0 | 1 | 2;
  /** Mirostat tau setting. */
  mirostatTau: number;
  /** Mirostat eta setting. */
  mirostatEta: number;
  /** Dynamic temperature range for adaptive sampling. */
  dynaTempRange: number;
  /** Exponent controlling dynamic temperature scaling. */
  dynaTempExponent: number;
  /** DRY sampling multiplier. */
  dryMultiplier?: number;
  /** DRY sampling base value. */
  dryBase?: number;
  /** DRY sampling allowed length. */
  dryAllowedLength?: number;
  /** DRY sampling penalty last N tokens. */
  dryPenaltyLastN?: number;
  /** DRY sampling sequence breakers. */
  drySequenceBreakers?: string[];
  /** XTC token removal probability. */
  xtcProbability?: number;
  /** XTC token removal probability threshold. */
  xtcThreshold?: number;
  /** Top-N-Sigma sampling cutoff (`-1` or `<= 0` disables; positive float keeps tokens within N std-devs of max logit). */
  topNSigma?: number | undefined;
  /** Optional custom ordered sampler chain passed as `samplers` to llama-server. Omit for server default order. */
  samplers?: SamplerName[] | undefined;
  /** Random seed for deterministic generation. */
  seed: number;
  /** Maximum token generation length. */
  maxTokens: number;
  /** Strings used to stop generation. */
  stopStrings: string[];
  /** Whether tool calls are enabled for this preset. */
  toolCallsEnabled: boolean;
  /** Available tool definitions for this preset. */
  tools: ToolDefinition[];
  /** Optional structured output configuration. */
  structuredOutput: StructuredOutputConfig | undefined;
  /** Optional policy for context overflow behavior. */
  contextOverflowPolicy?: ContextOverflowPolicy;
  /** Whether thinking tags are enabled. */
  thinkingEnabled?: boolean;
  /** Token cap for thinking/reasoning blocks (`-1` = unrestricted, `0` = immediate end, `N > 0` = token budget). */
  reasoningBudget?: number | undefined;
  /** Optional wrap-up phrase injected before the end-of-thinking tag when `reasoningBudget` is exhausted. */
  reasoningBudgetMessage?: string | undefined;
  /** Preset creation timestamp. */
  createdAt: number;
  /** Preset last update timestamp. */
  updatedAt: number;
}

/**
 * Database record detailing hardware bounds directly mapping physical hardware allocations towards explicit target loaded inference engines natively.
 */
export interface LoadPreset {
  /** Unique preset identifier. */
  id: string;
  /** Human-readable load preset name. */
  name: string;
  /** Absolute model path used by this preset. */
  modelPath: string;
  /** Whether this load preset is the default. */
  isDefault: boolean;
  /** Whether this preset is read-only. */
  isReadonly: boolean;
  /** Model load configuration associated with the preset. */
  config: ModelLoadConfig;
  /** Optional custom chat template override. */
  chatTemplateOverride?: string | undefined;
  /**
   * Whether generations using this load preset pass `preserve_thinking` to the
   * Jinja chat template. Independent of inference sampling presets.
   */
  preserveThinking?: boolean;
  /** Optional thinking tag override for the active loaded model. */
  thinkingTagOverride?: ThinkingTagConfig | undefined;
  /** Preset creation timestamp. */
  createdAt: number;
  /** Preset last update timestamp. */
  updatedAt: number;
}

/**
 * Partial load-preset write.
 *
 * `chatTemplateOverride: null` clears a saved Jinja override, and
 * `thinkingTagOverride: null` clears a saved thinking-tag override. Omitting
 * either key leaves the stored value unchanged.
 */
export type LoadPresetUpdate = Omit<
  Partial<LoadPreset>,
  "chatTemplateOverride" | "thinkingTagOverride"
> & {
  chatTemplateOverride?: string | null | undefined;
  thinkingTagOverride?: ThinkingTagConfig | null | undefined;
};

/**
 * Parameter mapping binding internal templates wrapping specifically how initial system configurations set context for initial chat nodes natively.
 */
export interface SystemPromptPreset {
  /** Unique system prompt preset identifier. */
  id: string;
  /** Display name of the system prompt preset. */
  name: string;
  /** System prompt content used for new chats. */
  content: string;
  /** Preset creation timestamp. */
  createdAt: number;
  /** Preset last update timestamp. */
  updatedAt: number;
}

/**
 * One stored alternative response ("swipe") for an assistant message turn.
 */
export interface MessageSwipe {
  /** Normalized visible assistant content for this swipe. */
  content: string;
  /** Raw assistant output before thinking-tag normalization. */
  rawContent: string;
  /** Optional extracted internal thinking trace for this swipe. */
  thinkingContent?: string | undefined;
  /** Optional persisted generation metrics for this swipe. */
  metrics?: MessageMetrics | undefined;
  /** Creation timestamp for this swipe in milliseconds since epoch. */
  createdAt: number;
}

/**
 * A single message entry within a chat session.
 */
export interface ChatMessage {
  /** Unique message identifier. */
  id: string;
  /** Chat session identifier containing the message. */
  chatId: string;
  /** Role of the author for this message. */
  role: "system" | "user" | "assistant" | "tool";
  /** Normalized message content displayed to the client. */
  content: string;
  /** Original raw message content prior to normalization. */
  rawContent: string;
  /** Optional extracted internal thinking content. */
  thinkingContent?: string | undefined;
  /** Position index of the message within the chat history. */
  position: number;
  /** Creation timestamp for the message. */
  createdAt: number;
  /** Optional tool call identifier if the message was generated by a tool. */
  toolCallId?: string | undefined;
  /** Optional raw JSON payload for tool call arguments. */
  toolCallsJson?: string | undefined;
  /** Optional persisted response metrics for assistant messages. */
  metrics?: MessageMetrics | undefined;
  /** Optional alternative response swipes stored for this assistant message. */
  swipes?: MessageSwipe[] | undefined;
  /** Zero-based index of the currently active entry in {@link swipes}. */
  activeSwipeIndex?: number | undefined;
  /** Optional attachments included with this message. */
  attachments?: Attachment[] | undefined;
}

/**
 * Upload records capturing standard multi-modal structures physically copied and retained via local `.llamaforge` storage.
 *
 * Attachments are persisted by reference to a relative `filePath`; binary content is not stored in the DB.
 */
export interface Attachment {
  /** Unique attachment identifier. */
  id: string;
  /** Message identifier that owns this attachment. */
  messageId: string;
  /** Attachment MIME type. */
  mimeType: string;
  /** Local relative file path of the stored attachment. */
  filePath: string;
  /** Original name of the uploaded file. */
  fileName: string;
  /** Optional visible resource budget for the attachment. */
  virBudget?: number | undefined;
  /** Optional model/encoder cache key corresponding to `virBudget` (server-side prompt loading only). */
  virKey?: string | undefined;
  /** Creation timestamp for the attachment record. */
  createdAt: number;
  /** True when extracted attachment text was cut to the prompt budget. */
  textTruncated?: boolean | undefined;
  /** Optional base64 payload used only during chat export/import. */
  base64Data?: string | undefined;
}

/**
 * Summary of multimodal attachment categories present anywhere in a chat transcript,
 * including messages outside the currently loaded pagination window.
 */
export interface ChatMediaSummary {
  /** Whether any message in the chat contains image or video attachments. */
  hasVision: boolean;
  /** Whether any message in the chat contains user-uploaded audio attachments. */
  hasAudio: boolean;
}

/**
 * A logical chat session containing a sequence of messages.
 */
export interface ChatSession {
  /** Unique chat session identifier. */
  id: string;
  /** Display name of the chat session. */
  name: string;
  /** Chat creation timestamp. */
  createdAt: number;
  /** Last update timestamp for the chat. */
  updatedAt: number;
  /** Optional parent chat identifier for branch sessions. */
  parentId?: string | undefined;
  /** Whether this chat is a branch of another chat. */
  isBranch: boolean;
  /** Optional selected model path for the chat. */
  modelPath?: string | undefined;
  /** Optional selected system prompt preset identifier. */
  systemPresetId?: string | undefined;
  /** Optional selected inference preset identifier. */
  inferencePresetId?: string | undefined;
  /** Optional messages stored in this chat session. */
  messages?: ChatMessage[] | undefined;
  /** Total message count when the payload is a paginated window of the full transcript. */
  totalMessages?: number | undefined;
  /** Full-chat multimodal attachment summary spanning paginated and unpaginated turns. */
  mediaSummary?: ChatMediaSummary | undefined;
}

/**
 * System probe target defining limits and identities of external hardware accelerators globally mapped to explicitly support GPU bounds parsing natively.
 */
export interface GpuInfo {
  /** GPU device name. */
  name: string;
  /** Total video memory size in bytes. */
  vramBytes: number;
  /** Live free video memory in bytes, when reported by the GPU probe. */
  freeVramBytes?: number | undefined;
  /** GPU backend platform. */
  backend: "cuda" | "metal" | "rocm" | "vulkan" | "cpu" | "unknown";
}

/**
 * Overall configuration determining available memory, processing boundaries, and target devices explicitly queried at server boot explicitly.
 */
export interface HardwareInfo {
  /** Total system RAM in bytes. */
  totalRamBytes: number;
  /** Live available system RAM in bytes, when probed. */
  availableRamBytes?: number | undefined;
  /** Number of logical CPU threads available on the host. */
  cpuThreads: number;
  /** Number of physical CPU cores (excluding SMT/HT siblings), when probed. */
  cpuPhysicalCores?: number | undefined;
  /** Number of high-performance physical cores on hybrid CPUs, when probed. */
  cpuPerformanceCores?: number | undefined;
  /** Detected GPU devices. */
  gpus: GpuInfo[];
}

/**
 * User-selected tradeoff goal for the hardware auto-optimizer.
 */
export type OptimizationGoal = "balanced" | "max_context" | "max_speed";

/**
 * High-level placement strategy chosen by the hardware auto-optimizer.
 */
export type OptimizationStrategy =
  | "full_gpu"
  | "dense_n_cpu_ffn"
  | "dense_auto_fit"
  | "dense_partial_gpu"
  | "moe_auto_fit"
  | "moe_explicit_offload"
  | "cpu_only";

/**
 * Request body accepted by `POST /api/hardware/optimize`.
 */
export interface HardwareOptimizeRequest {
  /** Absolute path to the primary GGUF file. */
  modelPath: string;
  /** Optimization profile balancing speed, context length, and KV fidelity. */
  goal?: OptimizationGoal | undefined;
  /** Desired context length in tokens, or `"auto"` to solve automatically. */
  targetContextSize?: number | "auto" | undefined;
  /** Optional override for whether the companion multimodal projector should be loaded. */
  loadMmproj?: boolean | undefined;
  /** Current preset configuration used to factor in active companions and produce diffs. */
  currentConfig?: Partial<ModelLoadConfig> | undefined;
}

/**
 * Estimated VRAM and system RAM memory allocation for an optimized load configuration.
 */
export interface OptimizationMemoryBudget {
  /** Available VRAM budget (bytes) across confirmed GPUs (`0` on CPU-only hosts). */
  vramBudgetBytes: number;
  /** Total installed VRAM (bytes) across confirmed GPUs. */
  vramTotalBytes: number;
  /** Estimated GPU-resident model weights (bytes). */
  vramWeightsBytes: number;
  /** Estimated GPU KV cache size at the suggested context length (bytes). */
  vramKvCacheBytes: number;
  /** Estimated GPU companion overhead (mmproj, LoRAs, draft model) in bytes. */
  vramCompanionBytes: number;
  /** Estimated GPU compute/activation scratch buffer (bytes). */
  vramComputeBytes: number;
  /** Reserved free VRAM safety margin (bytes). */
  vramReserveBytes: number;
  /** Total host system RAM (bytes). */
  ramTotalBytes: number;
  /** Available host system RAM (bytes). */
  ramAvailableBytes: number;
  /** Estimated CPU-resident model weights (bytes). */
  ramWeightsBytes: number;
  /** Estimated host RAM used by KV cache (when CPU-only or `--no-kv-offload`). */
  ramKvCacheBytes: number;
  /** Estimated host RAM used by companions (mmproj, LoRAs, draft) when running CPU-only. */
  ramCompanionBytes?: number | undefined;
  /** Effective `--cache-ram` allocation in bytes. */
  ramPromptCacheBytes: number;
}

/**
 * Structured rationale entry explaining one optimized setting or tradeoff.
 */
export interface OptimizationExplanation {
  /** Load config field explained by this item, or `"general"` for strategy/advisory notes. */
  field: keyof ModelLoadConfig | "general";
  /** Concise headline summarizing the decision. */
  summary: string;
  /** Optional deeper rationale citing hardware/model numbers. */
  detail?: string | undefined;
  /** Display category. */
  kind: "change" | "tip" | "warning";
}

/**
 * Optional concrete comparison showing what disabling `--mmproj` unlocks under VRAM pressure.
 */
export interface OptimizationMmprojTradeoff {
  /** Companion projector size in bytes that would be reclaimed. */
  mmprojBytes: number;
  /** Human-readable description of the unlocked context or GPU offload improvement. */
  summary: string;
}

/**
 * Full response returned by `POST /api/hardware/optimize`.
 */
export interface HardwareOptimizationResult {
  /** Suggested partial load configuration to apply onto the preset. */
  config: Partial<ModelLoadConfig>;
  /** Effective optimization goal used. */
  goal: OptimizationGoal;
  /** Placement strategy selected by the solver. */
  strategy: OptimizationStrategy;
  /** Estimated VRAM and host RAM budget breakdown. */
  budget: OptimizationMemoryBudget;
  /** Ordered explanations and warnings describing each recommendation. */
  explanations: OptimizationExplanation[];
  /** Live hardware snapshot used to compute this recommendation. */
  hardware: HardwareInfo;
  /** Whether exact GGUF tensor headers were measured (vs metadata heuristic fallback). */
  usedExactTensorLayout: boolean;
  /** Optional tradeoff hint when disabling `--mmproj` significantly improves VRAM headroom. */
  mmprojTradeoff?: OptimizationMmprojTradeoff | undefined;
  /**
   * Optional preset config fields currently holding stale non-default values that
   * should be cleared back to unset/llama-server defaults when applied.
   */
  clearFields?: Array<keyof ModelLoadConfig> | undefined;
  /** Native context ceiling reported by the target model's GGUF metadata, when known. */
  modelContextLength?: number | undefined;
}

/**
 * Token occupancy of the currently selected conversation relative to the loaded context window.
 */
export interface ChatContextUsage {
  /** Estimated tokens currently occupied by the active conversation (system prompt included). */
  usedTokens: number;
  /** Loaded model context window in tokens, or `null` when no model is running. */
  contextSize: number | null;
}

/**
 * Memory consumed by LlamaForge itself (the Bun backend plus llama-server), excluding unrelated processes.
 */
export interface AppProcessUsage {
  /** Resident set size of the Bun process plus llama-server, in bytes. */
  ramBytes: number;
  /** GPU memory attributed to the llama-server process tree, in bytes. */
  vramBytes: number;
  /** PID of the active llama-server process, or `null` when no model is loaded. */
  llamaServerPid: number | null;
}

/**
 * Globally applicable application configuration and UI preferences.
 */
export interface AppSettings {
  /** Optional HTTP port for the local server. */
  serverPort?: number;
  /** Absolute path to the model storage directory. */
  modelsPath: string;
  /** Optional path to the llama-server executable. */
  llamaServerPath?: string;
  /** Optional override path to the nvidia-smi executable. */
  nvidiaSmiPath?: string;
  /** Optional override path to the rocm-smi executable. */
  rocmSmiPath?: string;
  /** Optional override path to the sysctl executable. */
  sysctlPath?: string;
  /** Optional override path to the system_profiler executable. */
  systemProfilerPath?: string;
  /** Optional override path to the PowerShell executable used for Windows probes. */
  powershellPath?: string;
  /** Preferred UI theme. */
  theme: "dark" | "light" | "system";
  /** Accent color used by the application UI. */
  accentColor: string;
  /** Base font size for the UI. */
  fontSize: number;
  /** Chat bubble display style. */
  chatBubbleStyle: "bubble" | "flat" | "compact";
  /** Whether to automatically name new chats. */
  autonameEnabled: boolean;
  /** Default inference preset ID for new chats. */
  defaultInferencePresetId?: string;
  /** Default system prompt preset ID for new chats. */
  defaultSystemPromptPresetId?: string;
  /** Whether the last loaded model should be automatically restored. */
  autoloadLastModel: boolean;
  /**
   * When enabled, video attachments that contain an audio stream also send that
   * soundtrack as a separate `input_audio` part, placed before any image or
   * video in the turn. The switch is ignored when `general.architecture` is
   * `lfm3` because that model receives the soundtrack from the video file. The
   * value remains stored and remains effective for every other architecture.
   */
  includeVideoAudio: boolean;
  /** Minimum allowed port for llama-server. */
  llamaPortRangeMin: number;
  /** Maximum allowed port for llama-server. */
  llamaPortRangeMax: number;
  /** Request timeout in seconds for server calls. */
  requestTimeoutSeconds: number;
  /** Application log level. */
  logLevel: "off" | "error" | "warn" | "info" | "debug" | "verbose";
  /** Whether to show the diagnostic console on startup. */
  showConsoleOnStartup: boolean;
  /** Optional last used model load configuration. */
  lastLoadConfig?: ModelLoadConfig;
  /** Optional last used thinking tag override associated with the loaded model. */
  lastLoadThinkingTagOverride?: ThinkingTagConfig;
}
