/**
 * @packageDocumentation
 * Shared HTTP request parsing, validation, and error-response helpers used by
 * all domain route handlers.
 */

import path from "node:path";
import type { ThinkingTagConfig } from "../../shared/types";
import { getServerStatus } from "../llamaServer";
import { logError, logWarn } from "../logger";
import { PresetValidationError } from "../persistence/presetRepo";
import { InvalidSettingsError } from "../persistence/settingsRepo";

/** Maximum character count permitted for user or edited chat message content. */
export const MAX_MESSAGE_CONTENT_LENGTH = 25000;
/** Maximum attachment count accepted on a single message send. */
export const MAX_MESSAGE_ATTACHMENTS = 5;
/** Maximum byte size accepted for a single uploaded attachment. */
export const MAX_ATTACHMENT_SIZE_BYTES = 10 * 1024 * 1024;

/**
 * Builds a JSON response with the standard API content type.
 *
 * @param body - Response payload to serialize.
 * @param status - HTTP status code to apply.
 * @returns JSON response object.
 */
export function jsonResponse(body: unknown, status = 200): Response {
  if (body === undefined) {
    return new Response(undefined, {
      status,
      headers: { "Content-Type": "application/json" },
    });
  }
  return Response.json(body, { status });
}

/**
 * Builds a standard HTTP 400 response for invalid client input.
 *
 * @param message - Human-readable validation error.
 * @returns JSON error response with status `400`.
 */
export function badRequest(message: string): Response {
  return jsonResponse({ error: message }, 400);
}

/**
 * Returns a 409 when no llama-server process is ready to generate.
 *
 * @returns A JSON error response, or `null` when generation can start.
 */
export function modelServerUnavailableResponse(): Response | null {
  const server = getServerStatus();
  if (server.status === "running" && server.port) return null;
  return jsonResponse({ error: "Llama-server is not running." }, 409);
}

/**
 * Maps a thrown route error onto a JSON status the client can display.
 *
 * Validation errors are 400, "Not running" / "Generation cancelled." are 409,
 * missing chats or messages are 404, and other failures stay 500 with a JSON
 * error payload instead of Bun's plain-text error page.
 *
 * @param err - Failure thrown by a route handler.
 * @param fallback - Message used when `err` has no usable text.
 * @returns JSON error response.
 */
export function routeErrorResponse(err: unknown, fallback: string): Response {
  const message = err instanceof Error && err.message.trim() ? err.message : fallback;
  let status = 500;
  if (
    err instanceof PresetValidationError ||
    err instanceof InvalidSettingsError ||
    message.startsWith("Cannot continue")
  ) {
    status = 400;
  } else if (message === "Llama-server is not running." || message === "Generation cancelled.") {
    status = 409;
  } else if (
    message === "Chat not found" ||
    message === "Message not found" ||
    message === "Message not found in chat"
  ) {
    status = 404;
  }

  if (status >= 500) {
    logError(fallback, err);
  } else {
    logWarn(fallback, message);
  }
  return jsonResponse({ error: message }, status);
}

/**
 * Checks whether a value is a non-array plain object.
 *
 * @param value - Unknown value to validate.
 * @returns `true` when the value is a plain object-like record.
 */
export function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * Reads a string field from an object payload.
 *
 * @param record - Object payload containing request data.
 * @param key - Field name to extract.
 * @returns String field value, or `undefined` when the field is missing or not a string.
 */
export function getStringField(record: Record<string, unknown>, key: string): string | undefined {
  const value = record[key];
  return typeof value === "string" ? value : undefined;
}

/**
 * Parses a query-string integer, rejecting NaN and clamping to an inclusive range.
 *
 * @param raw - Raw query parameter value.
 * @param fallback - Value used when the parameter is omitted.
 * @param min - Inclusive minimum.
 * @param max - Inclusive maximum.
 * @returns The parsed integer, or `null` when the raw value is present but not a finite integer.
 */
export function parseQueryInt(
  raw: string | null,
  fallback: number,
  min: number,
  max: number,
): number | null {
  if (raw === null || raw === "") return fallback;
  if (!/^-?\d+$/.test(raw)) return null;
  const parsed = Number.parseInt(raw, 10);
  if (!Number.isFinite(parsed)) return null;
  return Math.min(max, Math.max(min, parsed));
}

/**
 * Reads a JSON object body, returning a 400 response when parsing fails.
 *
 * @param req - Incoming HTTP request.
 * @returns Parsed object, or a 400 Response.
 */
export async function readJsonObject(req: Request): Promise<Record<string, unknown> | Response> {
  let parsed: unknown;
  try {
    parsed = await req.json();
  } catch {
    return badRequest("Invalid JSON payload.");
  }
  if (!isPlainObject(parsed)) {
    return badRequest("JSON payload must be an object.");
  }
  return parsed;
}

/**
 * Parses an optional thinking-tag override payload from a request body.
 *
 * Preserves an explicit empty string `enableToken: ""` so callers can clear
 * architecture defaults such as Gemma 4's `<|think|>` token via override.
 *
 * @param record - Request body payload.
 * @returns Parsed thinking-tag override, or `undefined` when none was supplied.
 * @throws {Error} If the override shape is invalid.
 */
export function getThinkingTagOverride(
  record: Record<string, unknown>,
): ThinkingTagConfig | undefined {
  const rawValue = record["thinkingTagOverride"];
  if (rawValue === undefined) {
    return undefined;
  }
  if (!isPlainObject(rawValue)) {
    throw new Error("thinkingTagOverride must be an object when provided.");
  }

  const openTag = getStringField(rawValue, "openTag");
  const closeTag = getStringField(rawValue, "closeTag");
  const enableToken = rawValue["enableToken"];

  if (!openTag || !closeTag) {
    throw new Error("thinkingTagOverride requires non-empty openTag and closeTag strings.");
  }
  if (enableToken !== undefined && typeof enableToken !== "string") {
    throw new Error("thinkingTagOverride.enableToken must be a string when provided.");
  }

  return {
    openTag,
    closeTag,
    enableToken: typeof enableToken === "string" ? enableToken : undefined,
  };
}

/**
 * Determines whether a multipart form entry is a browser `File` object.
 *
 * @param value - Multipart form value.
 * @returns `true` when the value behaves like a `File`.
 */
export function isRequestFile(value: unknown): value is File {
  return (
    typeof value === "object" &&
    value !== null &&
    "name" in value &&
    "type" in value &&
    "size" in value &&
    "arrayBuffer" in value
  );
}

/**
 * Resolves `relativePath` under `root`, rejecting empty, absolute, and escaping paths.
 *
 * @param root - Directory that must contain the result.
 * @param relativePath - Caller-supplied relative path.
 * @returns Absolute path inside `root`, or `null` when the path is unsafe.
 */
export function resolveContainedPath(root: string, relativePath: string): string | null {
  if (!relativePath || typeof relativePath !== "string") return null;
  const stripped = relativePath.replace(/^[\\/]+/, "").replace(/\\/g, "/");
  if (!stripped) return null;
  if (path.isAbsolute(stripped) || path.win32.isAbsolute(stripped)) return null;

  const normalized = path.normalize(stripped);
  if (normalized === ".." || normalized.startsWith(`..${path.sep}`)) return null;

  const absRoot = path.resolve(root);
  const absPath = path.resolve(absRoot, normalized);
  const relative = path.relative(absRoot, absPath);
  if (!relative || relative.startsWith("..") || path.isAbsolute(relative)) return null;
  return absPath;
}
