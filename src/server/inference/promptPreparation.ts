/**
 * @packageDocumentation
 * Prompt assembly, media budget assignment, overflow truncation, and request
 * body construction for llama-server `/v1/chat/completions` calls.
 */

import { createDefaultInferenceSampling } from "../../shared/defaults";
import { isExtractedVideoAudioAttachment } from "../../shared/extractedAudio";
import type {
  ChatMessage,
  ContextOverflowPolicy,
  GgufDisplayMetadata,
  InferencePreset,
  ModelLoadConfig,
  SamplerName,
} from "../../shared/types";
import { logDebug, logInfo, logVerbose, shouldEmitLog } from "../logger";
import {
  assignOutgoingVirBudgets,
  budgetFactorsForLoadedModel,
  sumMessageVirBudget,
} from "../mediaBudget";
import { attachPendingVideoSoundtracks } from "../multimodal";
import { countTemplatedPromptTokens, truncateMessages } from "../overflow";
import { getDb } from "../persistence/db";
import {
  type ApiMessageBuildContext,
  type ChatCompletionMessage,
  type PromptResponseFormat,
  type PromptThinkingConfig,
  type PromptTool,
  buildApiMessages,
} from "../promptPayload";

/**
 * OpenAI-compatible chat-completion request body sent to llama-server.
 */
export interface ChatCompletionRequestBody {
  /** Always true for streaming completions. */
  stream: boolean;
  /** Enables KV prompt cache reuse on llama-server. */
  cache_prompt: boolean;
  /** Includes live per-token timings (`prompt_n`, `cache_n`, `predicted_n`, speed) in SSE chunks. */
  timings_per_token: boolean;
  /** Streams live `prompt_progress` updates during multimodal/long prompt evaluation. */
  return_progress: boolean;
  /** Sampling temperature. */
  temperature: number;
  /** Top-K sampling cutoff. */
  top_k: number;
  /** Nucleus sampling threshold. */
  top_p: number;
  /** Min-P sampling threshold. */
  min_p: number;
  /** Typical-P sampling parameter. */
  typical_p: number;
  /** Repetition penalty factor. */
  repeat_penalty: number;
  /** Repetition penalty lookback window. */
  repeat_last_n: number;
  /** Presence penalty factor. */
  presence_penalty: number;
  /** Frequency penalty factor. */
  frequency_penalty: number;
  /** Mirostat mode (`0`, `1`, or `2`). */
  mirostat: 0 | 1 | 2;
  /** Mirostat target entropy. */
  mirostat_tau: number;
  /** Mirostat learning rate. */
  mirostat_eta: number;
  /** Dynamic temperature range. */
  dynatemp_range: number;
  /** Dynamic temperature exponent. */
  dynatemp_exponent: number;
  /** DRY repetition penalty multiplier. */
  dry_multiplier: number;
  /** DRY penalty base. */
  dry_base: number;
  /** DRY minimum allowed match length. */
  dry_allowed_length: number;
  /** DRY lookback horizon. */
  dry_penalty_last_n: number;
  /** DRY sequence breaker strings. */
  dry_sequence_breakers: string[];
  /** XTC token removal probability. */
  xtc_probability: number;
  /** XTC probability threshold. */
  xtc_threshold: number;
  /** Top-N-Sigma sampling cutoff (emitted when positive). */
  top_n_sigma?: number | undefined;
  /** Custom ordered sampler chain (emitted when overridden). */
  samplers?: SamplerName[] | undefined;
  /** Per-request reasoning/thinking token budget (`0` = immediate end, `N > 0` = token cap). */
  reasoning_budget_tokens?: number | undefined;
  /** Optional message injected before the end-of-thinking tag when reasoning budget runs out. */
  reasoning_budget_message?: string | undefined;
  /** Deterministic RNG seed when explicitly configured. */
  seed?: number | undefined;
  /** Maximum predicted tokens (`-1` for unbounded). */
  n_predict: number;
  /** Stop sequences. */
  stop: string[];
  /** Ordered OpenAI-style messages sent to `/v1/chat/completions`. */
  messages: ChatCompletionMessage[];
  /** Optional enabled function tool schemas. */
  tools?: PromptTool[];
  /** Optional JSON-schema structured output constraint. */
  response_format?: PromptResponseFormat;
  /** Optional Jinja chat-template kwargs for thinking control. */
  chat_template_kwargs?: PromptThinkingConfig["chat_template_kwargs"];
  /** Reasoning extraction mode (`"none"` keeps delimiters in `delta.content`). */
  reasoning_format?: "none";
}

/**
 * Inputs required to prepare a single `/v1/chat/completions` request payload.
 */
export interface PrepareCompletionRequestParams {
  /** Chat session identifier. */
  chatId: string;
  /** Generation session identifier. */
  generationId: string;
  /** Full chat history (including optional leading synthetic system message). */
  rawMessages: ChatMessage[];
  /** Active llama-server port. */
  port: number;
  /** Active llama-server load config, when available. */
  serverConfig: ModelLoadConfig | null;
  /** Active model GGUF metadata, when available. */
  modelMeta: GgufDisplayMetadata | null;
  /** Resolved inference preset for this chat, if any. */
  infPreset: InferencePreset | undefined;
  /** Enabled function tool schemas for this request, if any. */
  requestTools: PromptTool[] | undefined;
  /** Optional JSON-schema structured output constraint. */
  requestResponseFormat: PromptResponseFormat | undefined;
  /** Thinking template kwargs and reasoning format. */
  requestThinkingConfig: PromptThinkingConfig;
  /** Context used to convert chat rows into OpenAI-style API messages. */
  apiMessageContext: ApiMessageBuildContext;
  /** Active model context window size in tokens. */
  ctxSize: number;
  /** Context overflow truncation strategy. */
  overflowPolicy: ContextOverflowPolicy;
  /** Abort signal checked before expensive media/truncation/tokenization steps. */
  abortSignal: AbortSignal;
}

/**
 * Outcome of preparing a chat-completion request payload.
 */
export type PrepareCompletionRequestResult =
  | {
      /** Indicates the generation was aborted during preparation. */
      aborted: true;
      /** Counted prompt tokens when abortion happened after tokenization. */
      promptTokensCount?: number | undefined;
    }
  | {
      /** Preparation completed and the request is ready to dispatch. */
      aborted: false;
      /** Target llama-server `/v1/chat/completions` URL. */
      endpoint: string;
      /** Exact prompt token count (text + media encoder tokens). */
      promptTokensCount: number;
      /** Serialized-ready chat-completion request body. */
      requestBody: ChatCompletionRequestBody;
    };

/**
 * Reads the video-audio switch without applying the stored log level.
 *
 * `loadSettings` also resets the process log level, which would hide a verbose
 * line that is emitted later in the same send.
 *
 * @returns `true` when extracted video soundtracks should be sent.
 */
export function readIncludeVideoAudio(): boolean {
  try {
    const row = getDb()
      .query<{ settings_json: string }, []>("SELECT settings_json FROM settings WHERE id = 1")
      .get();
    if (!row) return false;
    const parsed = JSON.parse(row.settings_json) as { includeVideoAudio?: unknown };
    return parsed.includeVideoAudio === true;
  } catch {
    return false;
  }
}

/**
 * Summarizes a chat-completion `content` field as part types for logs.
 *
 * @param content - String body or OpenAI-style content-part array.
 * @returns `"text"` for a string body, or the ordered part `type` values.
 */
export function summarizeContentPartTypes(content: unknown): string | string[] {
  if (typeof content === "string") return "text";
  if (!Array.isArray(content)) return [];
  return content.map((part) => {
    if (part && typeof part === "object" && "type" in part && typeof part.type === "string") {
      return part.type;
    }
    return "unknown";
  });
}

/**
 * Builds a per-message outline of the llama-server payload for verbose and debug logs.
 *
 * Joins multimodal content-part arrays into a flat comma-separated string (`"input_audio, input_video, text"`)
 * so `content` stays at depth 2 and Bun's `console.debug` never collapses it to `[Array ...]`.
 *
 * @param messages - OpenAI-style messages about to be sent.
 * @returns Role plus formatted content-part type summary for each message.
 */
export function summarizeRequestMessages(
  messages: ChatCompletionMessage[],
): Array<{ role: string; content: string }> {
  return messages.map((message) => {
    const parts = summarizeContentPartTypes(message.content);
    return {
      role: message.role,
      content: Array.isArray(parts) ? (parts.length > 0 ? parts.join(", ") : "(empty)") : parts,
    };
  });
}

/**
 * Prepares multimodal attachments, truncates history according to the overflow
 * policy, counts templated prompt tokens, and builds the `/v1/chat/completions`
 * request body.
 *
 * Checks `abortSignal.aborted` before each expensive step so cancelled or deleted
 * chats bail out without performing wasted tokenization calls.
 *
 * @param params - Preparation inputs and active server configuration.
 * @returns Ready request payload or an early-abort indicator.
 */
export async function prepareCompletionRequest(
  params: PrepareCompletionRequestParams,
): Promise<PrepareCompletionRequestResult> {
  const {
    chatId,
    generationId,
    port,
    serverConfig,
    modelMeta,
    infPreset,
    requestTools,
    requestResponseFormat,
    requestThinkingConfig,
    apiMessageContext,
    ctxSize,
    overflowPolicy,
    abortSignal,
  } = params;

  if (abortSignal.aborted) {
    return { aborted: true };
  }

  const inferenceDefaults = createDefaultInferenceSampling();
  const safeInfPreset = infPreset ?? inferenceDefaults;
  let rawMessages = params.rawMessages;

  const hasAnyAttachments = rawMessages.some(
    (message) => message.attachments !== undefined && message.attachments.length > 0,
  );
  if (hasAnyAttachments) {
    const architecture = modelMeta?.architecture;
    const lfm3 = (architecture ?? "").toLowerCase() === "lfm3";
    const projectorEnabled = serverConfig?.loadMmproj !== false;
    const effectiveHasVision = projectorEnabled ? modelMeta?.hasVisionEncoder : false;
    const effectiveHasAudio = projectorEnabled ? modelMeta?.hasAudioEncoder : false;
    const sendExtractedAudio = !lfm3 && readIncludeVideoAudio() && effectiveHasAudio !== false;
    await attachPendingVideoSoundtracks(rawMessages, sendExtractedAudio);
    if (abortSignal.aborted) {
      return { aborted: true };
    }

    if (lfm3) {
      for (const message of rawMessages) {
        if (!message.attachments?.length) continue;
        message.attachments = message.attachments.filter(
          (attachment) => !isExtractedVideoAudioAttachment(attachment),
        );
      }
    }

    const budgetFactors = await budgetFactorsForLoadedModel(port, serverConfig, architecture, {
      ...(effectiveHasVision !== undefined ? { hasVisionEncoder: effectiveHasVision } : {}),
      ...(effectiveHasAudio !== undefined ? { hasAudioEncoder: effectiveHasAudio } : {}),
      includeVideoAudio: sendExtractedAudio,
      chatTemplateKwargs: requestThinkingConfig.chat_template_kwargs,
    });
    await assignOutgoingVirBudgets(rawMessages, budgetFactors, abortSignal);
    if (abortSignal.aborted) {
      return { aborted: true };
    }
  }

  const builtMessages = await buildApiMessages(rawMessages, apiMessageContext);
  if (abortSignal.aborted) {
    return { aborted: true };
  }

  const sourceIds = rawMessages.map((message) => message.id);
  const mediaTokens = hasAnyAttachments
    ? rawMessages.map((message) => sumMessageVirBudget(message))
    : new Array<number>(rawMessages.length).fill(0);
  const tokenOptions = {
    tools: requestTools,
    responseFormat: requestResponseFormat,
    chatTemplateKwargs: requestThinkingConfig.chat_template_kwargs,
    abortSignal,
  };

  const beforeMessageCount = rawMessages.length;
  logDebug("Checking context window budget", {
    ctxSize,
    overflowPolicy,
    messageCount: beforeMessageCount,
  });
  if (!port) {
    throw new Error("Cannot count prompt tokens without a loaded model.");
  }
  let countedPromptTokens: number | undefined;
  rawMessages = await truncateMessages(
    rawMessages,
    overflowPolicy,
    ctxSize,
    safeInfPreset.maxTokens || 4096,
    port,
    true,
    {
      ...tokenOptions,
      apiMessages: builtMessages,
      mediaTokens,
      onPromptTokensCounted: (tokens) => {
        countedPromptTokens = tokens;
      },
    },
  );
  if (abortSignal.aborted) {
    return { aborted: true, promptTokensCount: countedPromptTokens };
  }
  if (rawMessages.length < beforeMessageCount) {
    logInfo("Truncated message history to fit context window", {
      ctxSize,
      overflowPolicy,
      beforeMessages: beforeMessageCount,
      afterMessages: rawMessages.length,
    });
  }

  let apiMessages: ChatCompletionMessage[];
  let keptMediaTotal = 0;
  if (rawMessages.length === beforeMessageCount) {
    apiMessages = builtMessages;
    if (countedPromptTokens === undefined) {
      for (const value of mediaTokens) keptMediaTotal += value;
    }
  } else {
    const keptIds = new Set(rawMessages.map((message) => message.id));
    apiMessages = [];
    for (let index = 0; index < builtMessages.length; index++) {
      const source = sourceIds[index];
      if (!source || !keptIds.has(source)) continue;
      const built = builtMessages[index];
      if (!built) continue;
      apiMessages.push(built);
      if (countedPromptTokens === undefined) {
        keptMediaTotal += mediaTokens[index] ?? 0;
      }
    }
  }

  const promptTokensCount =
    countedPromptTokens ??
    (await countTemplatedPromptTokens({
      port,
      messages: apiMessages,
      tools: requestTools,
      responseFormat: requestResponseFormat,
      chatTemplateKwargs: requestThinkingConfig.chat_template_kwargs,
      mediaTokens: keptMediaTotal,
      stripMediaParts: true,
      abortSignal,
    }));
  if (abortSignal.aborted) {
    return { aborted: true, promptTokensCount };
  }

  logInfo("Prompt prepared", { tokens: promptTokensCount, model: serverConfig?.modelPath });

  // Always use /v1/chat/completions — llama-server is launched with --jinja
  // and handles chat template rendering natively.
  const requestBody: ChatCompletionRequestBody = {
    stream: true,
    cache_prompt: true,
    timings_per_token: true,
    return_progress: true,
    temperature: infPreset?.temperature ?? inferenceDefaults.temperature,
    top_k: infPreset?.topK ?? inferenceDefaults.topK,
    top_p: infPreset?.topP ?? inferenceDefaults.topP,
    min_p: infPreset?.minP ?? inferenceDefaults.minP,
    typical_p: infPreset?.typicalP ?? inferenceDefaults.typicalP,
    repeat_penalty: infPreset?.repeatPenalty ?? inferenceDefaults.repeatPenalty,
    repeat_last_n: infPreset?.repeatLastN ?? inferenceDefaults.repeatLastN,
    presence_penalty: infPreset?.presencePenalty ?? inferenceDefaults.presencePenalty,
    frequency_penalty: infPreset?.frequencyPenalty ?? inferenceDefaults.frequencyPenalty,
    mirostat: infPreset?.mirostat ?? inferenceDefaults.mirostat,
    mirostat_tau: infPreset?.mirostatTau ?? inferenceDefaults.mirostatTau,
    mirostat_eta: infPreset?.mirostatEta ?? inferenceDefaults.mirostatEta,
    dynatemp_range: infPreset?.dynaTempRange ?? inferenceDefaults.dynaTempRange,
    dynatemp_exponent: infPreset?.dynaTempExponent ?? inferenceDefaults.dynaTempExponent,
    dry_multiplier: infPreset?.dryMultiplier ?? inferenceDefaults.dryMultiplier ?? 0.0,
    dry_base: infPreset?.dryBase ?? inferenceDefaults.dryBase ?? 1.75,
    dry_allowed_length: infPreset?.dryAllowedLength ?? inferenceDefaults.dryAllowedLength ?? 2,
    dry_penalty_last_n: infPreset?.dryPenaltyLastN ?? inferenceDefaults.dryPenaltyLastN ?? 64,
    dry_sequence_breakers: infPreset?.drySequenceBreakers ??
      inferenceDefaults.drySequenceBreakers ?? ["\n", ":", '"', "*"],
    xtc_probability: infPreset?.xtcProbability ?? inferenceDefaults.xtcProbability ?? 0.0,
    xtc_threshold: infPreset?.xtcThreshold ?? inferenceDefaults.xtcThreshold ?? 0.1,
    seed: infPreset?.seed !== undefined && infPreset.seed !== -1 ? infPreset.seed : undefined,
    n_predict: infPreset?.maxTokens ?? inferenceDefaults.maxTokens,
    stop: infPreset?.stopStrings ?? inferenceDefaults.stopStrings,
    messages: apiMessages,
  };

  if (
    typeof infPreset?.topNSigma === "number" &&
    Number.isFinite(infPreset.topNSigma) &&
    infPreset.topNSigma > 0
  ) {
    requestBody.top_n_sigma = infPreset.topNSigma;
  }
  if (Array.isArray(infPreset?.samplers) && infPreset.samplers.length > 0) {
    requestBody.samplers = infPreset.samplers;
  }
  if (
    requestThinkingConfig.chat_template_kwargs.enable_thinking !== false &&
    typeof infPreset?.reasoningBudget === "number" &&
    Number.isFinite(infPreset.reasoningBudget) &&
    Math.trunc(infPreset.reasoningBudget) >= 0
  ) {
    const budgetTokens = Math.trunc(infPreset.reasoningBudget);
    requestBody.reasoning_budget_tokens = budgetTokens;
    if (budgetTokens > 0) {
      const budgetMsg = infPreset.reasoningBudgetMessage?.trim();
      if (budgetMsg) {
        requestBody.reasoning_budget_message = budgetMsg;
      }
    }
  }
  if (requestTools) {
    requestBody.tools = requestTools;
  }
  if (requestResponseFormat) {
    requestBody.response_format = requestResponseFormat;
  }
  if (requestThinkingConfig) {
    requestBody.chat_template_kwargs = requestThinkingConfig.chat_template_kwargs;
    if (requestThinkingConfig.reasoning_format) {
      requestBody.reasoning_format = requestThinkingConfig.reasoning_format;
    }
  }

  const endpoint = `http://127.0.0.1:${port}/v1/chat/completions`;
  const debugEnabled = shouldEmitLog("debug");
  const verboseEnabled = shouldEmitLog("verbose");
  const messageSummary =
    debugEnabled || verboseEnabled ? summarizeRequestMessages(requestBody.messages) : undefined;
  if (debugEnabled) {
    logDebug("Constructed inference request", {
      endpoint,
      promptTokensCount,
      ctxSize,
      messagesCount: requestBody.messages.length,
      messages: messageSummary,
    });
  }
  logInfo("Initiating model inference", {
    chatId,
    endpoint,
    messages: requestBody.messages.length,
    maxTokens: requestBody.n_predict,
    thinking: requestBody.chat_template_kwargs?.enable_thinking,
  });
  if (verboseEnabled) {
    logVerbose("Active inference settings", {
      chatId,
      generationId,
      modelPath: serverConfig?.modelPath,
      inferencePresetId: infPreset?.id ?? null,
      inferencePresetName: infPreset?.name ?? null,
      sampling: {
        temperature: requestBody.temperature,
        top_k: requestBody.top_k,
        top_p: requestBody.top_p,
        min_p: requestBody.min_p,
        typical_p: requestBody.typical_p,
        repeat_penalty: requestBody.repeat_penalty,
        repeat_last_n: requestBody.repeat_last_n,
        presence_penalty: requestBody.presence_penalty,
        frequency_penalty: requestBody.frequency_penalty,
        mirostat: requestBody.mirostat,
        mirostat_tau: requestBody.mirostat_tau,
        mirostat_eta: requestBody.mirostat_eta,
        dynatemp_range: requestBody.dynatemp_range,
        dynatemp_exponent: requestBody.dynatemp_exponent,
        dry_multiplier: requestBody.dry_multiplier,
        dry_base: requestBody.dry_base,
        dry_allowed_length: requestBody.dry_allowed_length,
        dry_penalty_last_n: requestBody.dry_penalty_last_n,
        dry_sequence_breakers: requestBody.dry_sequence_breakers,
        xtc_probability: requestBody.xtc_probability,
        xtc_threshold: requestBody.xtc_threshold,
        top_n_sigma: requestBody.top_n_sigma ?? null,
        samplers: requestBody.samplers ?? null,
        reasoning_budget_tokens: requestBody.reasoning_budget_tokens ?? null,
        reasoning_budget_message: requestBody.reasoning_budget_message ?? null,
        seed: requestBody.seed ?? null,
        n_predict: requestBody.n_predict,
        stop: requestBody.stop,
      },
      chat_template_kwargs: requestBody.chat_template_kwargs ?? null,
      reasoning_format: requestBody.reasoning_format ?? null,
      toolsEnabled: Boolean(requestBody.tools?.length),
      structuredOutput: Boolean(requestBody.response_format),
      messageCount: requestBody.messages.length,
      messages: messageSummary,
      promptTokensCount,
      ctxSize,
    });
  }

  return {
    aborted: false,
    endpoint,
    promptTokensCount,
    requestBody,
  };
}
