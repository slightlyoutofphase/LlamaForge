/**
 * @packageDocumentation
 * Builds the model-load request shared by the registry and the model library.
 */

import { resolveSpecDraftModelPath } from "../shared/defaults";
import { isExtractedVideoAudioAttachment } from "../shared/extractedAudio";
import type {
  ChatMediaSummary,
  ChatMessage,
  LoadModelRequest,
  LoadPreset,
  ModelEntry,
} from "../shared/types";

/**
 * Outcome of planning a model load against the current transcript.
 */
export type ModelLoadPlan =
  | { kind: "load"; request: LoadModelRequest }
  | {
      kind: "guard";
      reason: "vision" | "audio" | "both";
      messages: ChatMessage[];
      request: LoadModelRequest;
    };

/**
 * Builds the load request for a model and preset, or a multimodal guard when the transcript cannot move with it.
 *
 * The request always uses the selected model path. Preset sampling, the preset id, a thinking-tag override,
 * a chat-template override that differs from the model default, and the resolved draft path are included when set.
 * When speculative decoding is disabled (`specType === "off"` or unset), any stale `specDraftModelPath` is stripped
 * so it cannot leak into the load request or persisted `lastLoadConfig`.
 *
 * @param model - Model the user chose to load.
 * @param preset - Load preset that has already been resolved for that model.
 * @param messages - Loaded transcript window that would stay open after the load.
 * @param chatMediaSummary - Optional full-chat media summary covering messages outside the loaded window.
 * @returns A ready load request, or a guard describing attachments the model cannot accept.
 */
export function planModelLoad(
  model: ModelEntry,
  preset: LoadPreset,
  messages: readonly ChatMessage[],
  chatMediaSummary?: ChatMediaSummary | null,
): ModelLoadPlan {
  const request: LoadModelRequest = {
    ...preset.config,
    modelPath: model.primaryPath,
    presetId: preset.id,
  };
  if (preset.config.loadMmproj === false) {
    delete request.mmProjPath;
  }
  if (preset.thinkingTagOverride) {
    request.thinkingTagOverride = preset.thinkingTagOverride;
  }
  const specMode = preset.config.specType ?? "off";
  if (specMode === "off") {
    delete request.specDraftModelPath;
  } else {
    const resolvedDraftPath = resolveSpecDraftModelPath(
      preset.config.specType,
      preset.config.specDraftModelPath,
      model.draftModelPath,
      model.draftSpecType,
    );
    if (resolvedDraftPath) {
      request.specDraftModelPath = resolvedDraftPath;
    }
  }
  if (
    preset.chatTemplateOverride &&
    preset.chatTemplateOverride.length > 0 &&
    preset.chatTemplateOverride !== model.metadata?.chatTemplate
  ) {
    request.chatTemplateContent = preset.chatTemplateOverride;
  }

  const projectorEnabled = preset.config.loadMmproj !== false;
  const hasVision = projectorEnabled && model.metadata?.hasVisionEncoder === true;
  const hasAudio = projectorEnabled && model.metadata?.hasAudioEncoder === true;
  const visionMsgs = messages.filter((message) =>
    message.attachments?.some(
      (attachment) =>
        attachment.mimeType.startsWith("image/") || attachment.mimeType.startsWith("video/"),
    ),
  );
  const audioMsgs = messages.filter((message) =>
    message.attachments?.some(
      (attachment) =>
        !isExtractedVideoAudioAttachment(attachment) && attachment.mimeType.startsWith("audio/"),
    ),
  );

  const missingVision =
    !hasVision && (visionMsgs.length > 0 || chatMediaSummary?.hasVision === true);
  const missingAudio = !hasAudio && (audioMsgs.length > 0 || chatMediaSummary?.hasAudio === true);

  if (missingVision && missingAudio) {
    return {
      kind: "guard",
      reason: "both",
      messages: Array.from(new Set([...visionMsgs, ...audioMsgs])),
      request,
    };
  }
  if (missingVision) {
    return { kind: "guard", reason: "vision", messages: visionMsgs, request };
  }
  if (missingAudio) {
    return { kind: "guard", reason: "audio", messages: audioMsgs, request };
  }
  return { kind: "load", request };
}
