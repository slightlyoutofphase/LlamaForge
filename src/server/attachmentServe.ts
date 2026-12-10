/**
 * @packageDocumentation
 * HTTP helpers for serving persisted chat attachments, including media Range requests.
 */

import path from "node:path";

const EXTENSION_MIME: Record<string, string> = {
  ".mp4": "video/mp4",
  ".webm": "video/webm",
  ".mkv": "video/x-matroska",
  ".mov": "video/quicktime",
  ".avi": "video/x-msvideo",
  ".mp3": "audio/mpeg",
  ".wav": "audio/wav",
  ".flac": "audio/flac",
  ".ogg": "audio/ogg",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".gif": "image/gif",
  ".webp": "image/webp",
};

/**
 * Resolves a MIME type from Bun's file probe, falling back to a well-known extension map.
 *
 * @param absPath - Absolute attachment path.
 * @param probedType - MIME type reported by `Bun.file`.
 * @returns MIME type suitable for Content-Type.
 */
export function resolveAttachmentMime(absPath: string, probedType: string): string {
  if (probedType && probedType !== "application/octet-stream") return probedType;
  return (
    EXTENSION_MIME[path.extname(absPath).toLowerCase()] ?? probedType ?? "application/octet-stream"
  );
}

/**
 * Parsed HTTP `Range: bytes=` request.
 */
export interface ByteRange {
  /** Inclusive start offset. */
  start: number;
  /** Inclusive end offset. */
  end: number;
}

/**
 * Parses a single `bytes=` Range header against a known file size.
 *
 * @param rangeHeader - Raw `Range` header value.
 * @param size - Total file size in bytes.
 * @returns Inclusive start/end offsets, or `null` when the header is absent or unsatisfiable.
 */
export function parseByteRange(rangeHeader: string | null, size: number): ByteRange | null {
  if (!rangeHeader || size <= 0) return null;
  const match = rangeHeader.trim().match(/^bytes=(\d*)-(\d*)$/i);
  if (!match) return null;
  const startToken = match[1] ?? "";
  const endToken = match[2] ?? "";
  if (!startToken && !endToken) return null;

  let start: number;
  let end: number;
  if (!startToken) {
    const suffix = Number.parseInt(endToken, 10);
    if (!Number.isInteger(suffix) || suffix <= 0) return null;
    start = Math.max(0, size - suffix);
    end = size - 1;
  } else {
    start = Number.parseInt(startToken, 10);
    end = endToken ? Number.parseInt(endToken, 10) : size - 1;
  }

  if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end < start) {
    return null;
  }
  if (start >= size) return null;
  return { start, end: Math.min(end, size - 1) };
}

/**
 * Returns whether a MIME type should be presented inline in the chat UI.
 *
 * `image/svg+xml` is excluded so active SVG documents always download as
 * attachments rather than rendering inline.
 *
 * @param mimeType - Detected or stored attachment MIME type.
 * @returns `true` for safe raster image, audio, and video attachments.
 */
export function isInlineMediaMime(mimeType: string): boolean {
  const normalized = mimeType.split(";")[0]?.trim().toLowerCase() ?? "";
  if (normalized === "image/svg+xml") return false;
  return (
    normalized.startsWith("image/") ||
    normalized.startsWith("audio/") ||
    normalized.startsWith("video/")
  );
}

/**
 * Builds an RFC 5987-safe `Content-Disposition` header for an attachment response.
 *
 * Video and audio elements refuse to play when the resource is forced as an
 * attachment download, so safe media types are served `inline`.
 *
 * @param fileName - Original or stored filename.
 * @param mimeType - Attachment MIME type.
 * @returns Content-Disposition header value.
 */
export function attachmentContentDisposition(fileName: string, mimeType: string): string {
  const cleaned = fileName.replace(/["\\\r\n]/g, "").trim() || "download";
  const asciiFallback = cleaned.replace(/[^\x20-\x7e]/g, "_");
  const kind = isInlineMediaMime(mimeType) ? "inline" : "attachment";
  const encoded = encodeURIComponent(cleaned).replace(
    /[!'()*]/g,
    (ch) => `%${ch.charCodeAt(0).toString(16).toUpperCase()}`,
  );
  if (asciiFallback === cleaned) {
    return `${kind}; filename="${asciiFallback}"`;
  }
  return `${kind}; filename="${asciiFallback}"; filename*=UTF-8''${encoded}`;
}

/**
 * Checks whether a `Range` header specifies multiple comma-separated byte ranges.
 *
 * Per RFC 9110, servers that do not synthesize `multipart/byteranges` responses
 * should ignore multi-range headers and return `200 OK` with the full resource
 * rather than `416 Range Not Satisfiable`.
 *
 * @param rangeHeader - Raw `Range` header value.
 * @returns `true` when multiple byte ranges are requested.
 */
function isMultiByteRange(rangeHeader: string): boolean {
  return /^bytes\s*=.*,/i.test(rangeHeader.trim());
}

/**
 * Serves a local attachment file, honouring `Range` requests for media playback.
 *
 * @param absPath - Absolute path of a file already verified to be inside the attachments root.
 * @param request - Incoming HTTP request (Range header is read when present).
 * @param options - Optional original file name from the attachments table.
 * @returns HTTP response with the file body or a 206 slice.
 */
export async function serveAttachmentFile(
  absPath: string,
  request: Request,
  options?: {
    downloadName?: string | null | undefined;
    resolveDownloadName?: (() => string | null) | undefined;
  },
): Promise<Response> {
  const file = Bun.file(absPath);
  if (!(await file.exists())) {
    return new Response("Not Found", { status: 404 });
  }

  const rawDownloadName =
    options?.downloadName !== undefined ? options.downloadName : options?.resolveDownloadName?.();
  const cleanedName = (rawDownloadName ?? "").replace(/["\r\n]/g, "").trim();
  const fileName = cleanedName || path.basename(absPath);
  const mimeType = resolveAttachmentMime(absPath, file.type || "application/octet-stream");
  const size = file.size;
  const inlineMedia = isInlineMediaMime(mimeType);
  const disposition = attachmentContentDisposition(fileName, mimeType);
  const baseHeaders: Record<string, string> = {
    "Content-Type": mimeType,
    ...(inlineMedia ? { "Accept-Ranges": "bytes" } : {}),
    "Cache-Control": "private, max-age=31536000, immutable",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'",
    "Content-Disposition": disposition,
  };

  const rangeHeader = request.headers.get("Range");
  if (rangeHeader && inlineMedia && !isMultiByteRange(rangeHeader)) {
    const range = parseByteRange(rangeHeader, size);
    if (!range) {
      return new Response("Range Not Satisfiable", {
        status: 416,
        headers: {
          "Content-Type": "text/plain; charset=utf-8",
          "Content-Range": `bytes */${size}`,
          "X-Content-Type-Options": "nosniff",
          "Content-Security-Policy": "default-src 'none'",
        },
      });
    }
    const length = range.end - range.start + 1;
    return new Response(file.slice(range.start, range.end + 1), {
      status: 206,
      headers: {
        ...baseHeaders,
        "Content-Range": `bytes ${range.start}-${range.end}/${size}`,
        "Content-Length": String(length),
      },
    });
  }

  return new Response(file, {
    headers: {
      ...baseHeaders,
      "Content-Length": String(size),
    },
  });
}
