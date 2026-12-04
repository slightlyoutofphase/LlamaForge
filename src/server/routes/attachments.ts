/**
 * @packageDocumentation
 * Attachment serving route handler (`/api/attachments/*`).
 */

import path from "node:path";
import { serveAttachmentFile } from "../attachmentServe";
import { logError } from "../logger";
import { getAppDataDir, getDb } from "../persistence/db";
import { badRequest, resolveContainedPath } from "./httpHelpers";

/**
 * Strips leading slashes and any repeated `attachments/` prefix from a route
 * attachment path to produce the canonical relative path inside the attachments folder.
 *
 * @param attachPath - Decoded path segment from `/api/attachments/...`.
 * @returns Relative path inside `<appDataDir>/attachments`, or `null` when invalid.
 */
function canonicalRelativeAttachmentPath(attachPath: string): string | null {
  if (!attachPath || typeof attachPath !== "string") return null;
  if (path.isAbsolute(attachPath) || path.win32.isAbsolute(attachPath)) return null;

  let relative = attachPath.replace(/\\/g, "/").replace(/^\/+/, "");
  while (relative.startsWith("attachments/")) {
    relative = relative.slice("attachments/".length);
  }
  if (!relative || relative === "attachments") return null;
  return relative;
}

/**
 * Reads the human-readable filename stored for an attachment path, matching both
 * `attachments/<rel>` and `<rel>` storage forms so download filenames resolve
 * regardless of whether the request URL includes the `attachments/` prefix.
 *
 * @param attachPath - Decoded attachment path from the request URL.
 * @returns The original file name, or `null` when no row matches.
 */
function lookupAttachmentFileName(attachPath: string): string | null {
  const relative = canonicalRelativeAttachmentPath(attachPath);
  if (!relative) return null;
  const withPrefix = `attachments/${relative}`;
  try {
    const row = getDb()
      .query<{ file_name: string }, [string, string]>(
        "SELECT file_name FROM attachments WHERE file_path = ? OR file_path = ? LIMIT 1",
      )
      .get(withPrefix, relative);
    const name = row?.file_name?.trim();
    return name ? name : null;
  } catch (err: unknown) {
    logError("Attachment name lookup failed", err);
    return null;
  }
}

/**
 * Resolves a client attachment route parameter to a safe absolute file path
 * inside the attachments directory (never the app-data root).
 *
 * @param attachPath - Attachment path segment from the request URL.
 * @returns Absolute attachment path, or `null` when the path is unsafe.
 */
function normalizeAttachmentPath(attachPath: string): string | null {
  const relative = canonicalRelativeAttachmentPath(attachPath);
  if (!relative) return null;
  const attachmentsRoot = path.join(getAppDataDir(), "attachments");
  return resolveContainedPath(attachmentsRoot, relative);
}

/**
 * Handles `GET /api/attachments/*` requests.
 *
 * @param req - Incoming HTTP request.
 * @param url - Parsed request URL.
 * @returns A response when matched, or `null` when the route does not belong here.
 */
export async function handleAttachmentRoutes(req: Request, url: URL): Promise<Response | null> {
  if (req.method !== "GET" || !url.pathname.startsWith("/api/attachments/")) {
    return null;
  }

  let attachPath: string;
  try {
    attachPath = decodeURIComponent(url.pathname.slice("/api/attachments/".length));
  } catch {
    return badRequest("Invalid attachment path.");
  }

  const absPath = normalizeAttachmentPath(attachPath);
  if (!absPath) {
    return badRequest("Invalid attachment path.");
  }

  const file = Bun.file(absPath);
  if (await file.exists()) {
    return serveAttachmentFile(absPath, req, {
      downloadName: lookupAttachmentFileName(attachPath),
    });
  }
  return new Response("Not Found", { status: 404 });
}
