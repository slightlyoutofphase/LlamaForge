/**
 * @packageDocumentation
 * Preset CRUD route handlers (`/api/presets/:type` and `/api/presets/:type/:id`).
 */

import type { InferencePreset, LoadPreset, SystemPromptPreset } from "../../shared/types";
import {
  assertWritableInferencePreset,
  assertWritableLoadPreset,
  assertWritableLoadPresetConfig,
  assertWritableSystemPreset,
  createInferencePreset,
  createLoadPreset,
  createSystemPreset,
  deleteInferencePreset,
  deleteLoadPreset,
  deleteSystemPreset,
  getInferencePresets,
  getLoadPresets,
  getSystemPresets,
  type PresetMutationResult,
  PresetValidationError,
  updateInferencePreset,
  updateLoadPreset,
  updateSystemPreset,
} from "../persistence/presetRepo";
import { badRequest, getStringField, jsonResponse, readJsonObject } from "./httpHelpers";

/**
 * Handles all `/api/presets/*` HTTP endpoints.
 *
 * @param req - Incoming HTTP request.
 * @param url - Parsed request URL.
 * @returns A response when matched, or `null` when the route does not match.
 */
export async function handlePresetRoutes(req: Request, url: URL): Promise<Response | null> {
  if (!url.pathname.startsWith("/api/presets/")) {
    return null;
  }

  const parts = url.pathname.split("/");
  const type = parts[3] as string;
  const id = parts[4] as string;

  if (parts.length === 4 && req.method === "GET") {
    if (type === "load") return jsonResponse(await getLoadPresets());
    if (type === "inference") return jsonResponse(await getInferencePresets());
    if (type === "system") return jsonResponse(await getSystemPresets());
    return badRequest("Unknown preset type.");
  }

  if (parts.length === 4 && req.method === "POST") {
    const body = await readJsonObject(req);
    if (body instanceof Response) return body;
    const presetName = getStringField(body, "name");
    if (!presetName || presetName.length === 0) {
      return badRequest("Preset creation requires a name.");
    }
    if (type !== "load" && type !== "inference" && type !== "system") {
      return badRequest("Unknown preset type.");
    }

    try {
      if (type === "load") {
        assertWritableLoadPreset(body);
        await createLoadPreset(body as unknown as LoadPreset);
      } else if (type === "inference") {
        assertWritableInferencePreset(body);
        await createInferencePreset(body as unknown as InferencePreset);
      } else {
        assertWritableSystemPreset(body);
        await createSystemPreset(body as unknown as SystemPromptPreset);
      }
      return jsonResponse({ success: true });
    } catch (err: unknown) {
      if (err instanceof PresetValidationError) {
        return badRequest(err.message);
      }
      throw err;
    }
  }

  if (parts.length === 5 && req.method === "PUT") {
    const body = await readJsonObject(req);
    if (body instanceof Response) return body;
    if (type !== "load" && type !== "inference" && type !== "system") {
      return badRequest("Unknown preset type.");
    }

    let result: PresetMutationResult = "updated";
    try {
      if (type === "load") {
        if (
          Object.hasOwn(body, "chatTemplateOverride") &&
          body["chatTemplateOverride"] !== null &&
          typeof body["chatTemplateOverride"] !== "string"
        ) {
          return badRequest("chatTemplateOverride must be a string or null.");
        }
        if (body["config"] !== undefined) {
          assertWritableLoadPresetConfig(body["config"]);
        }
        result = await updateLoadPreset(id, body);
      } else if (type === "inference") {
        const rejected = ["isDefault", "sourceModelPath"].filter((key) => Object.hasOwn(body, key));
        if (rejected.length > 0) {
          return badRequest(
            `${rejected.join(" and ")} cannot be changed through the inference preset update.`,
          );
        }
        assertWritableInferencePreset(body);
        result = await updateInferencePreset(id, body);
      } else {
        result = await updateSystemPreset(id, body);
      }
    } catch (err: unknown) {
      if (err instanceof PresetValidationError) {
        return badRequest(err.message);
      }
      throw err;
    }

    if (result === "not_found") {
      return jsonResponse({ error: "Preset not found." }, 404);
    }
    if (result === "protected") {
      return jsonResponse({ error: "Preset is protected and cannot be modified." }, 403);
    }
    return jsonResponse({ success: true });
  }

  if (parts.length === 5 && req.method === "DELETE") {
    if (type !== "load" && type !== "inference" && type !== "system") {
      return badRequest("Unknown preset type.");
    }
    const result =
      type === "load"
        ? await deleteLoadPreset(id)
        : type === "inference"
          ? await deleteInferencePreset(id)
          : await deleteSystemPreset(id);

    if (result === "not_found") {
      return jsonResponse({ error: "Preset not found." }, 404);
    }
    if (result === "protected") {
      return jsonResponse({ error: "Preset is protected and cannot be deleted." }, 403);
    }
    return jsonResponse({ success: true });
  }

  return null;
}
