/**
 * @packageDocumentation
 * Handles multimodal data processing including attachment file storage, file URL construction, and PDF text extraction.
 */

import { realpathSync } from "node:fs";
import fs from "node:fs/promises";
import path from "node:path";
import type { Attachment, ChatMessage, GgufDisplayMetadata } from "../shared/types";
import { logInfo, logWarn } from "./logger";
import { getAppDataDir, getDb, resolveAppDataPath } from "./persistence/db";
import { loadSettings } from "./persistence/settingsRepo";
import {
  EXTRACTED_AUDIO_SUFFIX,
  isExtractedVideoAudioAttachment,
  resolveVideoAudioSidecar,
  videoAudioSidecarPaths,
} from "./videoAudio";

const MAX_EXTRACTED_TEXT_CHARS_PER_ATTACHMENT = 12_000;
const MAX_EXTRACTED_TEXT_CHARS_PER_MESSAGE = 24_000;
const ATTACHMENT_TEXT_BUDGET_EXHAUSTED_NOTICE =
  "[Attachment text omitted: message attachment text budget exhausted.]";

let resolveVideoAudioSidecarImpl: typeof resolveVideoAudioSidecar = resolveVideoAudioSidecar;

/**
 * Overrides video-soundtrack sidecar resolution for tests.
 *
 * @param impl - Replacement resolver, or `null` to restore the default.
 * @returns No return value.
 * @internal
 */
export function __setResolveVideoAudioSidecar(impl: typeof resolveVideoAudioSidecar | null): void {
  resolveVideoAudioSidecarImpl = impl ?? resolveVideoAudioSidecar;
}

// S8 fix: in-memory cache for extracted PDF text to avoid re-parsing on every generation
type ResolvedAttachmentText = {
  text: string;
  originalLength: number;
  truncated: boolean;
};

const _attachmentTextCache = new Map<string, ResolvedAttachmentText | null>();
const _ATTACHMENT_CACHE_MAX_SIZE = 50;
const MAX_PDF_EXTRACTION_BYTES = 50 * 1024 * 1024;
const MAX_TEXT_READ_BYTES = 10 * 1024 * 1024;
const MAX_FTYP_SCAN_BYTES = 4096;
const SAFE_STORAGE_SEGMENT = /^[a-zA-Z0-9_-]+$/;
const SAFE_EXTENSION_PATTERN = /^\.[a-zA-Z0-9_-]{1,16}$/;

let cachedAttachmentsRootPath = "";
let cachedRealAttachmentsRoot: string | null = null;

/**
 * Looks up a cached attachment text extraction result with LRU promotion.
 * Returns `undefined` on cache miss and `null` on a negatively-cached binary file.
 *
 * @param key - Resolved absolute attachment path.
 * @returns Cached extraction payload, `null` sentinel, or `undefined` on miss.
 */
function getCachedAttachmentText(key: string): ResolvedAttachmentText | null | undefined {
  if (!_attachmentTextCache.has(key)) return undefined;
  const value = _attachmentTextCache.get(key) ?? null;
  _attachmentTextCache.delete(key);
  _attachmentTextCache.set(key, value);
  return value;
}

/**
 * Stores an attachment text extraction result (or `null` negative sentinel) using LRU eviction.
 *
 * @param key - Resolved absolute attachment path.
 * @param value - Extracted text payload or `null` for non-UTF-8 binary files.
 * @returns The stored value.
 */
function rememberAttachmentText(
  key: string,
  value: ResolvedAttachmentText | null,
): ResolvedAttachmentText | null {
  _attachmentTextCache.delete(key);
  _attachmentTextCache.set(key, value);
  if (_attachmentTextCache.size > _ATTACHMENT_CACHE_MAX_SIZE) {
    const firstKey = _attachmentTextCache.keys().next().value;
    if (firstKey !== undefined) _attachmentTextCache.delete(firstKey);
  }
  return value;
}

/**
 * Reads the major brand and compatible brands from an ISO BMFF `ftyp` box.
 *
 * @param bytes - File prefix that begins with a box size and `ftyp`.
 * @returns Brand strings, including the trailing space on brands such as `M4A `.
 */
function isoBmffBrands(bytes: Uint8Array): string[] {
  if (bytes.length < 12) return [];
  if (bytes[4] !== 0x66 || bytes[5] !== 0x74 || bytes[6] !== 0x79 || bytes[7] !== 0x70) {
    return [];
  }
  const brands = [
    String.fromCharCode(bytes[8] ?? 0, bytes[9] ?? 0, bytes[10] ?? 0, bytes[11] ?? 0),
  ];
  const declaredSize =
    (((bytes[0] ?? 0) << 24) |
      ((bytes[1] ?? 0) << 16) |
      ((bytes[2] ?? 0) << 8) |
      (bytes[3] ?? 0)) >>>
    0;
  const maxBytes = Math.min(bytes.length, MAX_FTYP_SCAN_BYTES);
  const boxEnd = declaredSize >= 16 ? Math.min(maxBytes, declaredSize) : maxBytes;
  for (let offset = 16; offset + 4 <= boxEnd; offset += 4) {
    brands.push(
      String.fromCharCode(
        bytes[offset] ?? 0,
        bytes[offset + 1] ?? 0,
        bytes[offset + 2] ?? 0,
        bytes[offset + 3] ?? 0,
      ),
    );
  }
  return brands;
}

/**
 * Maps an ISO BMFF `ftyp` brand list to an image, audio, or video MIME type.
 *
 * @param bytes - File prefix containing the `ftyp` box.
 * @returns A specific MIME type, or `undefined` when the prefix is not `ftyp`.
 */
function mimeFromFtyp(bytes: Uint8Array): string | undefined {
  const brands = isoBmffBrands(bytes).map((brand) => brand.trim().toLowerCase());
  if (brands.length === 0) return undefined;
  if (brands.some((brand) => brand === "avif" || brand === "avis")) return "image/avif";
  if (
    brands.some((brand) => ["heic", "heix", "hevc", "hevx", "heif", "mif1", "msf1"].includes(brand))
  ) {
    return "image/heic";
  }
  if (brands.some((brand) => brand === "m4a" || brand === "m4b" || brand === "m4p")) {
    return "audio/mp4";
  }
  return "video/mp4";
}

/**
 * Reads a stored attachment as bytes, capped to `maxBytes` when the underlying
 * file supports slicing so oversized text files do not exhaust memory.
 *
 * @param filePath - Absolute path of the stored file.
 * @param maxBytes - Maximum number of bytes to read.
 * @returns The file bytes and whether the read was truncated at `maxBytes`.
 */
async function readStoredFileBytes(
  filePath: string,
  maxBytes: number = MAX_TEXT_READ_BYTES,
): Promise<{ bytes: Uint8Array; truncatedAtRead: boolean }> {
  const file = Bun.file(filePath) as Blob & {
    bytes?: () => Promise<Uint8Array>;
    slice?: (start?: number, end?: number) => Blob;
    arrayBuffer: () => Promise<ArrayBuffer>;
    text: () => Promise<string>;
  };
  const truncatedAtRead = typeof file.size === "number" && file.size > maxBytes;
  if (truncatedAtRead && typeof file.slice === "function") {
    const slice = file.slice(0, maxBytes);
    return { bytes: new Uint8Array(await slice.arrayBuffer()), truncatedAtRead: true };
  }
  if (typeof file.bytes === "function") {
    const bytes = await file.bytes();
    return bytes.byteLength > maxBytes
      ? { bytes: bytes.subarray(0, maxBytes), truncatedAtRead: true }
      : { bytes, truncatedAtRead: false };
  }
  try {
    const bytes = new Uint8Array(await file.arrayBuffer());
    return bytes.byteLength > maxBytes
      ? { bytes: bytes.subarray(0, maxBytes), truncatedAtRead: true }
      : { bytes, truncatedAtRead: false };
  } catch {
    const bytes = new TextEncoder().encode(await file.text());
    return bytes.byteLength > maxBytes
      ? { bytes: bytes.subarray(0, maxBytes), truncatedAtRead: true }
      : { bytes, truncatedAtRead: false };
  }
}

/**
 * Decodes a byte buffer as UTF-8 text in a single pass when it contains no NUL bytes.
 *
 * When `stripTrailingIncompleteUtf8` is set (after slicing a large file at a byte limit),
 * up to three trailing bytes belonging to an incomplete multi-byte code point are dropped
 * before fatal UTF-8 validation.
 *
 * @param bytes - Byte slice to decode.
 * @param stripTrailingIncompleteUtf8 - Whether the slice may end mid-code-point.
 * @returns The decoded UTF-8 string, or `null` when the bytes appear binary or invalid UTF-8.
 */
function decodeUtf8Text(bytes: Uint8Array, stripTrailingIncompleteUtf8 = false): string | null {
  if (bytes.includes(0)) return null;
  let target = bytes;
  if (stripTrailingIncompleteUtf8 && target.length > 0) {
    // Walk back past trailing UTF-8 continuation bytes (10xxxxxx) to check if the lead byte is complete.
    let i = target.length - 1;
    let continuations = 0;
    while (i >= 0 && continuations < 3 && ((target[i] ?? 0) & 0xc0) === 0x80) {
      continuations += 1;
      i -= 1;
    }
    if (i >= 0) {
      const lead = target[i] ?? 0;
      const expected =
        (lead & 0x80) === 0
          ? 1
          : (lead & 0xe0) === 0xc0
            ? 2
            : (lead & 0xf0) === 0xe0
              ? 3
              : (lead & 0xf8) === 0xf0
                ? 4
                : 0;
      if (expected > 1 && continuations + 1 < expected) {
        target = target.subarray(0, i);
      }
    }
  }
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(target);
  } catch {
    return null;
  }
}

interface PdfTextDocument {
  numPages: number;
  getPage: (pageNumber: number) => Promise<{
    getTextContent: () => Promise<{ items: readonly { str?: string }[] }>;
    cleanup?: (() => void) | undefined;
  }>;
  destroy?: (() => void | Promise<void>) | undefined;
}

/**
 * Extracts text from a PDF and always releases both per-page resources and the pdf.js document.
 *
 * @param data - PDF bytes.
 * @returns Concatenated page text.
 */
async function extractPdfText(data: Uint8Array): Promise<string> {
  const pdfjs = await import("pdfjs-dist");
  const doc = (await pdfjs.getDocument({ data }).promise) as PdfTextDocument;
  try {
    let fullText = "";
    for (let pageNumber = 1; pageNumber <= doc.numPages; pageNumber++) {
      const page = await doc.getPage(pageNumber);
      try {
        const content = await page.getTextContent();
        fullText += `${content.items
          .map((item) => (typeof item.str === "string" ? item.str : ""))
          .join(" ")}\n`;
      } finally {
        page.cleanup?.();
      }
      if (fullText.length > MAX_EXTRACTED_TEXT_CHARS_PER_ATTACHMENT) {
        break;
      }
    }
    return fullText;
  } finally {
    await releasePdfDocument(doc);
  }
}

/**
 * Releases a pdf.js document after text extraction.
 *
 * @param doc - Document returned by `getDocument`, which may not expose `destroy` in tests.
 * @returns A promise that resolves once cleanup finishes or is skipped.
 */
async function releasePdfDocument(doc: {
  destroy?: (() => void | Promise<void>) | undefined;
}): Promise<void> {
  if (typeof doc.destroy !== "function") return;
  try {
    await doc.destroy();
  } catch (err: unknown) {
    logWarn("PDF document cleanup failed", err);
  }
}

/**
 * Infers a MIME type from magic bytes, falling back to the client-supplied type.
 *
 * @param bytes - File prefix used for signature detection.
 * @param fallback - Client-supplied MIME type.
 * @returns Detected or fallback MIME type.
 */
function detectMimeFromMagic(bytes: Uint8Array, fallback: string): string {
  if (bytes.length >= 4) {
    if (bytes[0] === 0x25 && bytes[1] === 0x50 && bytes[2] === 0x44 && bytes[3] === 0x46) {
      return "application/pdf";
    }
    if (bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47) {
      return "image/png";
    }
    if (bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) {
      return "image/jpeg";
    }
    if (bytes[0] === 0x47 && bytes[1] === 0x49 && bytes[2] === 0x46) {
      return "image/gif";
    }
    if (
      bytes.length >= 12 &&
      bytes[0] === 0x52 &&
      bytes[1] === 0x49 &&
      bytes[2] === 0x46 &&
      bytes[3] === 0x46
    ) {
      const brand = String.fromCharCode(
        bytes[8] ?? 0,
        bytes[9] ?? 0,
        bytes[10] ?? 0,
        bytes[11] ?? 0,
      );
      if (brand === "WEBP") return "image/webp";
      if (brand === "WAVE") return "audio/wav";
    }
    const ftypMime = mimeFromFtyp(bytes);
    if (ftypMime) return ftypMime;
    if (bytes[0] === 0x1a && bytes[1] === 0x45 && bytes[2] === 0xdf && bytes[3] === 0xa3) {
      return "video/webm";
    }
  }
  return fallback || "application/octet-stream";
}

/**
 * Normalizes an attachment path stored in persistence into a safe POSIX-relative path.
 *
 * @param relativePath - Attachment path as stored in the database.
 * @returns A normalized relative path, or `null` when the path is unsafe.
 */
function normalizeStoredAttachmentPath(relativePath: string): string | null {
  if (!relativePath || typeof relativePath !== "string") return null;
  if (path.isAbsolute(relativePath)) return null;
  const normalized = path.posix.normalize(relativePath.replace(/\\/g, "/"));
  if (normalized === ".." || normalized.startsWith("../") || normalized.startsWith("/")) {
    return null;
  }

  return normalized;
}

/**
 * Resolves a stored attachment path back to an absolute filesystem path strictly inside
 * `.llamaforge/attachments/`.
 *
 * Rejects traversal segments, root/sibling files (such as `settings.json` or `llamaforge.db`),
 * and existing symlinks whose resolved realpath escapes the attachments root.
 *
 * @param relativePath - Persisted attachment path relative to `.llamaforge`.
 * @returns The absolute attachment path, or `null` when the path escapes `.llamaforge/attachments`.
 */
export function resolveStoredAttachmentPath(relativePath: string): string | null {
  const normalized = normalizeStoredAttachmentPath(relativePath);
  if (!normalized) return null;

  const appRoot = path.resolve(getAppDataDir());
  const attachmentsRoot = path.resolve(appRoot, "attachments");
  const absPath = path.resolve(appRoot, ...normalized.split("/"));
  const relative = path.relative(attachmentsRoot, absPath);
  if (!relative || relative === "." || relative.startsWith("..") || path.isAbsolute(relative)) {
    return null;
  }

  try {
    let realAttachmentsRoot: string;
    if (cachedAttachmentsRootPath === attachmentsRoot && cachedRealAttachmentsRoot !== null) {
      realAttachmentsRoot = cachedRealAttachmentsRoot;
    } else {
      realAttachmentsRoot = realpathSync(attachmentsRoot);
      cachedAttachmentsRootPath = attachmentsRoot;
      cachedRealAttachmentsRoot = realAttachmentsRoot;
    }
    let probe = absPath;
    while (probe !== attachmentsRoot && probe !== path.dirname(probe)) {
      try {
        const realProbe = realpathSync(probe);
        const realRel = path.relative(realAttachmentsRoot, realProbe);
        if (realRel.startsWith("..") || path.isAbsolute(realRel)) {
          return null;
        }
        break;
      } catch {
        probe = path.dirname(probe);
      }
    }
  } catch {
    // attachmentsRoot may not exist yet in unit tests or before first upload.
  }

  return absPath;
}

/**
 * Converts an absolute path inside `.llamaforge/attachments/` into a `file://` URL
 * relative to llama-server's `--media-path`.
 *
 * @param absPath - Absolute filesystem path.
 * @returns Relative `file://` URL, or `null` when the path escapes `.llamaforge/attachments/`.
 */
function toMediaPathUrlFromAbsolute(absPath: string): string | null {
  const attachmentsRoot = path.resolve(getAppDataDir(), "attachments");
  const relative = path.relative(attachmentsRoot, path.resolve(absPath)).split(path.sep).join("/");
  if (!relative || relative === "." || relative.startsWith("..") || path.isAbsolute(relative)) {
    return null;
  }
  return `file://${relative}`;
}

/**
 * Interface for internal attachment processing.
 *
 * Attachments are stored by reference to their persisted filesystem path.
 * Binary data is only read transiently when building request payloads.
 */
export interface ProcessedAttachment extends Attachment {
  /** The text extracted from the file (for PDF and text files). */
  extractedText?: string;
  /** Original extracted character count before any budgeting. */
  extractedTextOriginalLength?: number;
  /** Whether the extracted text was truncated before or during prompt assembly. */
  extractedTextWasTruncated?: boolean;
}

/**
 * Applies the per-attachment extraction length cap to attachment text.
 *
 * @param text - Raw extracted attachment text.
 * @returns Normalized extraction text together with truncation metadata.
 */
function clampExtractedText(text: string): ResolvedAttachmentText {
  let normalized = text;
  if (normalized.includes("\r")) {
    normalized = normalized.replace(/\r\n/g, "\n");
  }
  if (normalized.includes("\0")) {
    normalized = normalized.replace(/\0/g, "");
  }
  const originalLength = normalized.length;
  if (originalLength <= MAX_EXTRACTED_TEXT_CHARS_PER_ATTACHMENT) {
    return {
      text: normalized,
      originalLength,
      truncated: false,
    };
  }

  return {
    text: normalized.slice(0, MAX_EXTRACTED_TEXT_CHARS_PER_ATTACHMENT).trimEnd(),
    originalLength,
    truncated: true,
  };
}

/**
 * Stores normalized extracted text metadata on a processed attachment.
 *
 * @param attachment - Attachment object that should receive extraction metadata.
 * @param extractedText - Raw extracted text prior to clamping.
 * @returns No return value.
 */
function assignExtractedText(attachment: ProcessedAttachment, extractedText: string): void {
  const clamped = clampExtractedText(extractedText);
  attachment.extractedText = clamped.text;
  attachment.extractedTextOriginalLength = clamped.originalLength;
  attachment.extractedTextWasTruncated = clamped.truncated;
  attachment.textTruncated = clamped.truncated;
}

/**
 * Escapes special characters for safe embedding inside double-quoted XML attributes.
 *
 * @param value - Raw attribute string such as an uploaded filename or MIME type.
 * @returns Attribute-safe string.
 */
function escapeXmlAttribute(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/"/g, "&quot;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

/**
 * Prevents uploaded file contents from prematurely closing the enclosing `<attached_file>` tag.
 *
 * @param body - Extracted file text.
 * @returns Sanitized text safe to place inside `<attached_file>...</attached_file>`.
 */
function sanitizeAttachmentBody(body: string): string {
  return body.replace(/<\/attached_file>/gi, "<\\/attached_file>");
}

/**
 * Wraps extracted attachment text in an XML-delimited block so models distinguish
 * attached document content from the user's own instructions.
 *
 * @param fileName - Original attachment filename.
 * @param mimeType - Optional attachment MIME type.
 * @param body - Extracted text body to embed.
 * @param truncated - Whether the embedded text was truncated.
 * @param includedLength - Number of characters included in the prompt.
 * @param originalLength - Original extracted character count before truncation.
 * @returns A formatted `<attached_file>` block ready to inject into the LLM prompt.
 */
function formatAttachmentTextBlock(
  fileName: string,
  mimeType: string | undefined,
  body: string,
  truncated: boolean,
  includedLength: number,
  originalLength: number,
): string {
  const attrs = [`name="${escapeXmlAttribute(fileName)}"`];
  const baseMime = mimeType?.split(";")[0]?.trim();
  if (baseMime) {
    attrs.push(`mime_type="${escapeXmlAttribute(baseMime)}"`);
  }
  if (truncated) {
    attrs.push('truncated="true"');
    attrs.push(`kept_chars="${includedLength}"`);
    attrs.push(`total_chars="${originalLength}"`);
  }
  const safeBody = sanitizeAttachmentBody(body);
  const truncationNote = truncated
    ? `\n[Attachment text truncated: kept ${includedLength} of ${originalLength} characters.]`
    : "";
  return `<attached_file ${attrs.join(" ")}>\n${safeBody}${truncationNote}\n</attached_file>`;
}

/**
 * Formats attachment-derived text into bounded XML `<attached_file>` blocks and joins
 * them with `baseText` using fixed per-attachment and per-message character budgets.
 *
 * @param baseText - Existing message body (empty string when building standalone attachment blocks).
 * @param attachments - Attachments with extracted text populated.
 * @returns Message text augmented with bounded XML attachment blocks.
 */
export function mergeExtractedAttachmentText(
  baseText: string,
  attachments: Array<Pick<Attachment, "fileName"> & Partial<ProcessedAttachment>>,
): string {
  const blocks: string[] = [];
  let remainingBudget = MAX_EXTRACTED_TEXT_CHARS_PER_MESSAGE;

  for (const attachment of attachments) {
    if (!attachment.extractedText) {
      continue;
    }

    if (remainingBudget <= 0) {
      blocks.push(
        formatAttachmentTextBlock(
          attachment.fileName,
          attachment.mimeType,
          ATTACHMENT_TEXT_BUDGET_EXHAUSTED_NOTICE,
          false,
          0,
          attachment.extractedTextOriginalLength ?? attachment.extractedText.length,
        ),
      );
      continue;
    }

    const excerpt = attachment.extractedText.slice(0, remainingBudget);
    const includedLength = excerpt.length;
    const originalLength =
      attachment.extractedTextOriginalLength ?? attachment.extractedText.length;
    const truncated =
      Boolean(attachment.extractedTextWasTruncated) ||
      includedLength < attachment.extractedText.length;

    blocks.push(
      formatAttachmentTextBlock(
        attachment.fileName,
        attachment.mimeType,
        excerpt,
        truncated,
        includedLength,
        originalLength,
      ),
    );
    remainingBudget = Math.max(0, remainingBudget - includedLength);
  }

  if (blocks.length === 0) return baseText;
  const joinedBlocks = blocks.join("\n\n");
  return baseText ? `${baseText}\n\n${joinedBlocks}` : joinedBlocks;
}

/**
 * Input payload accepted by {@link processUpload}: a raw `ArrayBuffer`, a `Blob`/`File`
 * (streamed directly to disk without materializing large media files in RAM), or a
 * test double exposing `arrayBuffer()`.
 */
export type UploadInputData =
  | ArrayBuffer
  | Blob
  | {
      arrayBuffer: () => Promise<ArrayBuffer>;
      size?: number | undefined;
      slice?: ((start?: number, end?: number) => Blob) | undefined;
    };

/**
 * Saves an uploaded file to the local attachments directory and extracts its content.
 *
 * When given a `Blob` or `File`, only the leading 4 KiB are inspected for magic-byte
 * MIME detection and the file is streamed directly to disk via `Bun.write` without
 * materializing large images, audio clips, or videos into an `ArrayBuffer`.
 *
 * @param chatId - The ID of the parent chat.
 * @param messageId - The ID of the message this attachment belongs to.
 * @param fileName - Original filename.
 * @param suppliedMimeType - Client-supplied MIME type.
 * @param data - File contents (`ArrayBuffer` or `Blob`/`File`).
 * @returns A promise resolving to the {@link ProcessedAttachment}.
 * @throws {Error} If the file cannot be persisted or the attachment metadata cannot be stored.
 */
export async function processUpload(
  chatId: string,
  messageId: string,
  fileName: string,
  suppliedMimeType: string,
  data: UploadInputData,
): Promise<ProcessedAttachment> {
  if (!SAFE_STORAGE_SEGMENT.test(chatId) || !SAFE_STORAGE_SEGMENT.test(messageId)) {
    throw new Error("Invalid chatId or messageId for attachment upload.");
  }

  let arrayBufferRef: ArrayBuffer | null = null;
  let magicBytes: Uint8Array;
  let byteLength: number;
  if (data instanceof ArrayBuffer) {
    arrayBufferRef = data;
    byteLength = data.byteLength;
    magicBytes = new Uint8Array(data, 0, Math.min(byteLength, MAX_FTYP_SCAN_BYTES));
  } else if (data instanceof Blob) {
    byteLength = data.size;
    const prefixBlob =
      byteLength > MAX_FTYP_SCAN_BYTES && typeof data.slice === "function"
        ? data.slice(0, MAX_FTYP_SCAN_BYTES)
        : data;
    magicBytes = new Uint8Array(await prefixBlob.arrayBuffer());
  } else {
    const buffer = await data.arrayBuffer();
    arrayBufferRef = buffer;
    byteLength = buffer.byteLength;
    magicBytes = new Uint8Array(buffer, 0, Math.min(byteLength, MAX_FTYP_SCAN_BYTES));
  }

  const mimeType = detectMimeFromMagic(magicBytes, suppliedMimeType);
  const appData = resolveAppDataPath("attachments", chatId, messageId);
  await fs.mkdir(appData, { recursive: true });

  const rawExt = path.extname(fileName);
  const ext = SAFE_EXTENSION_PATTERN.test(rawExt) ? rawExt : "";
  const safeName = Bun.randomUUIDv7() + ext;
  const filePath = path.join(appData, safeName);

  await Bun.write(filePath, arrayBufferRef ?? (data as Blob));

  const relPath = path.relative(getAppDataDir(), filePath).split(path.sep).join("/");

  const attachment: ProcessedAttachment = {
    id: Bun.randomUUIDv7(),
    messageId,
    mimeType,
    filePath: relPath,
    fileName,
    createdAt: Date.now(),
  };

  // Convert/extract based on mime type
  if (mimeType === "application/pdf") {
    // M8 fix: skip extraction for very large PDFs to prevent OOM
    if (byteLength > MAX_PDF_EXTRACTION_BYTES) {
      logWarn(
        `[multimodal] PDF exceeds ${MAX_PDF_EXTRACTION_BYTES / (1024 * 1024)}MB limit for text extraction, skipping: ${fileName} (${(byteLength / (1024 * 1024)).toFixed(1)}MB)`,
      );
      assignExtractedText(
        attachment,
        `[PDF text extraction skipped: file size (${(byteLength / (1024 * 1024)).toFixed(1)}MB) exceeds the ${MAX_PDF_EXTRACTION_BYTES / (1024 * 1024)}MB extraction limit]`,
      );
    } else {
      try {
        const pdfBytes =
          arrayBufferRef !== null
            ? new Uint8Array(arrayBufferRef)
            : new Uint8Array(await (data as Blob).arrayBuffer());
        assignExtractedText(attachment, await extractPdfText(pdfBytes));
      } catch (e) {
        logWarn("PDF extraction failed", e);
        assignExtractedText(
          attachment,
          `[Error extracting PDF text: ${e instanceof Error ? e.message : String(e)}]`,
        );
      }
    }
  } else if (
    !mimeType.startsWith("image/") &&
    !mimeType.startsWith("audio/") &&
    !mimeType.startsWith("video/")
  ) {
    const truncatedAtRead = byteLength > MAX_TEXT_READ_BYTES;
    let textSlice: Uint8Array;
    if (arrayBufferRef !== null) {
      const fullBytes = new Uint8Array(arrayBufferRef);
      textSlice = truncatedAtRead ? fullBytes.subarray(0, MAX_TEXT_READ_BYTES) : fullBytes;
    } else {
      const blob = data as Blob;
      const sliced =
        truncatedAtRead && typeof blob.slice === "function"
          ? blob.slice(0, MAX_TEXT_READ_BYTES)
          : blob;
      const bytes = new Uint8Array(await sliced.arrayBuffer());
      textSlice =
        bytes.byteLength > MAX_TEXT_READ_BYTES ? bytes.subarray(0, MAX_TEXT_READ_BYTES) : bytes;
    }
    const decoded = decodeUtf8Text(textSlice, truncatedAtRead);
    if (decoded !== null) {
      assignExtractedText(attachment, decoded);
      if (truncatedAtRead) {
        attachment.extractedTextWasTruncated = true;
        attachment.textTruncated = true;
      }
    } else {
      logWarn(`[multimodal] Skipping text extraction for non-UTF-8 file: ${fileName}`);
      if (!mimeType || mimeType === "application/octet-stream" || mimeType.startsWith("text/")) {
        attachment.mimeType = "application/octet-stream";
      }
    }
  }

  // NOTE: We no longer store base64Data in the attachment object permanently to save RAM.
  // Instead, the server will read the file from `relPath` when it needs to send it to the LLM.

  // Save to DB, rolling back the written file if persistence fails.
  try {
    getDb()
      .query(
        "INSERT INTO attachments (id, message_id, mime_type, file_path, file_name, vir_budget, created_at, text_truncated) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
      )
      .run(
        attachment.id,
        attachment.messageId,
        attachment.mimeType,
        attachment.filePath,
        attachment.fileName,
        attachment.virBudget || null,
        attachment.createdAt,
        attachment.textTruncated ? 1 : 0,
      );
  } catch (dbErr) {
    await Bun.file(filePath)
      .delete()
      .catch(() => {});
    throw dbErr;
  }

  if (attachment.extractedText) {
    rememberAttachmentText(path.resolve(filePath), {
      text: attachment.extractedText,
      originalLength: attachment.extractedTextOriginalLength ?? attachment.extractedText.length,
      truncated: Boolean(attachment.extractedTextWasTruncated),
    });
  } else if (
    !attachment.mimeType.startsWith("image/") &&
    !attachment.mimeType.startsWith("audio/") &&
    !attachment.mimeType.startsWith("video/") &&
    attachment.mimeType !== "application/pdf"
  ) {
    rememberAttachmentText(path.resolve(filePath), null);
  }

  return attachment;
}

/**
 * Relative soundtrack path that sits beside a stored video attachment.
 *
 * @param videoRelativePath - Video `filePath` stored on the attachment row.
 * @returns Relative WAV path, or `null` when the video path is unsafe.
 */
function expectedSoundtrackRelativePath(videoRelativePath: string): string | null {
  const abs = resolveStoredAttachmentPath(videoRelativePath);
  if (!abs) return null;
  const audioAbs = videoAudioSidecarPaths(abs).audioPath;
  const rel = path.relative(getAppDataDir(), audioAbs).split(path.sep).join("/");
  if (!rel || rel.startsWith("..") || path.isAbsolute(rel)) return null;
  return rel;
}

/**
 * Finds a soundtrack attachment that already belongs to a video on the same message.
 *
 * @param attachments - Attachments currently associated with the message.
 * @param video - Video whose soundtrack should be located.
 * @returns Matching audio attachment, or `undefined` when none exists yet.
 */
function findExistingSoundtrack(
  attachments: readonly Attachment[],
  video: Attachment,
): Attachment | undefined {
  const expectedRel = expectedSoundtrackRelativePath(video.filePath);
  if (!expectedRel) return undefined;
  return attachments.find((attachment) => attachment.filePath === expectedRel);
}

/**
 * Inserts a cached video soundtrack as a real `attachments` row when missing.
 * The WAV file is not copied; the row points at the existing sidecar path.
 *
 * @param video - Parent video attachment.
 * @param audioAbs - Absolute path of the cached WAV.
 * @returns Attachment metadata for the soundtrack.
 */
function persistVideoSoundtrackAttachment(video: Attachment, audioAbs: string): Attachment {
  const relPath = path.relative(getAppDataDir(), audioAbs).split(path.sep).join("/");
  if (!relPath || relPath.startsWith("..") || path.isAbsolute(relPath)) {
    throw new Error(`Soundtrack path escaped the app data directory: ${audioAbs}`);
  }

  const videoStem = path.parse(video.fileName).name || path.parse(video.filePath).name;
  const fileName = `${videoStem}${EXTRACTED_AUDIO_SUFFIX}`;
  const db = getDb();
  const existing = db
    .query<
      {
        id: string;
        messageId: string;
        mimeType: string;
        filePath: string;
        fileName: string;
        virBudget: number | null;
        createdAt: number;
      },
      [string, string]
    >(
      "SELECT id, message_id as messageId, mime_type as mimeType, file_path as filePath, file_name as fileName, vir_budget as virBudget, created_at as createdAt FROM attachments WHERE message_id = ? AND file_path = ?",
    )
    .get(video.messageId, relPath);
  if (existing) {
    return {
      id: existing.id,
      messageId: existing.messageId,
      mimeType: existing.mimeType,
      filePath: existing.filePath,
      fileName: existing.fileName,
      createdAt: existing.createdAt,
      ...(existing.virBudget != null ? { virBudget: existing.virBudget } : {}),
    };
  }

  const attachment: Attachment = {
    id: Bun.randomUUIDv7(),
    messageId: video.messageId,
    mimeType: "audio/wav",
    filePath: relPath,
    fileName,
    createdAt: Date.now(),
  };

  const messageExists = db
    .query<{ id: string }, [string]>("SELECT id FROM messages WHERE id = ?")
    .get(video.messageId);
  if (!messageExists) {
    logWarn("Skipping soundtrack attachment persist because the parent message is missing", {
      messageId: video.messageId,
      filePath: relPath,
    });
    return attachment;
  }

  db.query(
    "INSERT INTO attachments (id, message_id, mime_type, file_path, file_name, vir_budget, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
  ).run(
    attachment.id,
    attachment.messageId,
    attachment.mimeType,
    attachment.filePath,
    attachment.fileName,
    null,
    attachment.createdAt,
  );
  logInfo(`Persisted extracted video soundtrack attachment ${relPath}`);
  return attachment;
}

/**
 * Extracts a video soundtrack and appends it to the in-memory message before
 * the single content-part build for this send.
 *
 * `buildContentParts` only reads attachments that are already present. This
 * function is the only caller that probes and inserts the soundtrack row.
 *
 * @param messages - Transcript that will be serialized once.
 * @param includeVideoAudio - Whether the loaded model should receive the wav.
 * @returns No return value.
 */
/** Maximum concurrent ffmpeg soundtrack extractions when a transcript contains multiple videos. */
const VIDEO_AUDIO_EXTRACT_CONCURRENCY = 2;

export async function attachPendingVideoSoundtracks(
  messages: readonly ChatMessage[],
  includeVideoAudio: boolean,
): Promise<void> {
  if (!includeVideoAudio) return;

  const jobs: Array<{
    attachments: Attachment[];
    video: Attachment;
    absolutePath: string;
    audioAbsolute: string | null;
  }> = [];

  for (const message of messages) {
    const attachments = message.attachments;
    if (!attachments) continue;
    const seenExpectedRel = new Set<string>();
    for (const video of attachments) {
      if (!video.mimeType.startsWith("video/")) continue;
      if (findExistingSoundtrack(attachments, video)) continue;
      const expectedRel = expectedSoundtrackRelativePath(video.filePath);
      if (expectedRel) {
        if (seenExpectedRel.has(expectedRel)) continue;
        seenExpectedRel.add(expectedRel);
      }
      const absolutePath = resolveStoredAttachmentPath(video.filePath);
      if (!absolutePath) continue;
      jobs.push({ attachments, video, absolutePath, audioAbsolute: null });
    }
  }

  if (jobs.length === 0) return;

  let nextIdx = 0;
  const workerCount = Math.min(VIDEO_AUDIO_EXTRACT_CONCURRENCY, jobs.length);
  await Promise.all(
    Array.from({ length: workerCount }, async () => {
      while (true) {
        const idx = nextIdx++;
        if (idx >= jobs.length) break;
        const job = jobs[idx];
        if (!job) continue;
        try {
          job.audioAbsolute = await resolveVideoAudioSidecarImpl(job.absolutePath);
        } catch (err: unknown) {
          logWarn(`Failed resolving extracted audio for video: ${job.video.filePath}`, err);
        }
      }
    }),
  );

  for (const job of jobs) {
    if (!job.audioAbsolute) continue;
    try {
      job.attachments.push(persistVideoSoundtrackAttachment(job.video, job.audioAbsolute));
    } catch (err: unknown) {
      logWarn(`Failed persisting extracted audio for video: ${job.video.filePath}`, err);
    }
  }
}

/**
 * One typed content part inside an OpenAI-style multimodal chat message.
 */
export type ChatContentPart =
  | { type: "text"; text: string }
  | { type: "image_url"; image_url: { url: string } }
  | { type: "input_audio"; input_audio: { url: string } }
  | { type: "input_video"; input_video: { url: string } };

/**
 * Builds the exact media content part(s) that {@link buildContentParts} will emit for
 * a single stored image, audio, or video attachment.
 *
 * Returns an empty array when the attachment is not a media type, its file is missing
 * on disk, its path is invalid, or the loaded model lacks the required encoder.
 *
 * @param attachment - Stored attachment to convert into media content part(s).
 * @param capabilities - Optional encoder capability flags for the loaded model.
 * @returns Ordered media content parts matching what `/v1/chat/completions` sends.
 */
export async function buildAttachmentMediaParts(
  attachment: Attachment,
  capabilities?: {
    hasVisionEncoder?: boolean | undefined;
    hasAudioEncoder?: boolean | undefined;
    includeVideoAudio?: boolean | undefined;
  },
): Promise<ChatContentPart[]> {
  const isImage = attachment.mimeType.startsWith("image/");
  const isAudio = attachment.mimeType.startsWith("audio/");
  const isVideo = attachment.mimeType.startsWith("video/");
  if (!isImage && !isAudio && !isVideo) return [];

  if ((isImage || isVideo) && capabilities?.hasVisionEncoder === false) return [];
  if (isAudio && capabilities?.hasAudioEncoder === false) return [];
  if (
    isAudio &&
    isExtractedVideoAudioAttachment(attachment) &&
    capabilities?.includeVideoAudio === false
  ) {
    return [];
  }

  const absPath = resolveStoredAttachmentPath(attachment.filePath);
  if (!absPath || !(await Bun.file(absPath).exists())) return [];

  const url = toMediaPathUrlFromAbsolute(absPath);
  if (!url) return [];

  if (isAudio) return [{ type: "input_audio", input_audio: { url } }];
  if (isVideo) return [{ type: "input_video", input_video: { url } }];
  return [{ type: "image_url", image_url: { url } }];
}

/**
 * Builds the content parts array for a multimodal LLM API request.
 * Converts mixed text and attachment objects into the appropriate nested JSON objects required by completions.
 *
 * @param text - The main message text payload.
 * @param attachments - A list of successfully verified and stored attachments.
 * @param metadata - Projecting boundaries like supported capabilities via the server config.
 * @returns The complex content parts array or a simple string if no supported attachments exist.
 */
export async function buildContentParts(
  text: string,
  attachments: Attachment[],
  metadata?: GgufDisplayMetadata,
): Promise<ChatContentPart[] | string> {
  // Multimodal guard

  let finalString = "";
  const parts: ChatContentPart[] = [];
  const extractedTextAttachments: ProcessedAttachment[] = [];
  const emittedSoundtrackPaths = new Set<string>();
  /**
   * Index where the next autoextracted soundtrack is inserted.
   * Gemma 4 ignores `input_audio` that follows an image or video in the same
   * user turn, so extracted soundtracks stay in a block at the front.
   */
  let extractedAudioInsertAt = 0;
  let includeVideoAudio: boolean | undefined;

  /**
   * Inserts an autoextracted soundtrack before any image or video part.
   *
   * @param part - `input_audio` part for the soundtrack.
   * @param filePath - Stored attachment path, used to avoid sending it twice.
   * @returns No return value.
   */
  function pushExtractedAudio(part: ChatContentPart, filePath: string): void {
    if (emittedSoundtrackPaths.has(filePath)) return;
    emittedSoundtrackPaths.add(filePath);
    parts.splice(extractedAudioInsertAt, 0, part);
    extractedAudioInsertAt += 1;
  }

  /**
   * Resolves whether extracted video soundtracks should be sent with `input_video`.
   * Skips settings I/O when the loaded model has no audio encoder.
   *
   * @returns `true` when the global toggle is on and the model can consume audio.
   */
  async function shouldIncludeVideoAudio(): Promise<boolean> {
    if (includeVideoAudio !== undefined) return includeVideoAudio;
    if (metadata && !metadata.hasAudioEncoder) {
      includeVideoAudio = false;
      return false;
    }
    const settings = await loadSettings();
    includeVideoAudio = settings.includeVideoAudio === true;
    return includeVideoAudio;
  }

  const hasAnyEmbeddedMarkers =
    text.includes("<attached_file ") || text.includes("--- Attached file: ");
  const remainingEmbeddedMarkers = new Map<string, number>();

  /**
   * Checks whether attachment text has already been embedded into the stored message body,
   * matching each pre-existing filename marker at most once so duplicate filenames are not dropped.
   *
   * @param attachment - Attachment whose extracted-text marker should be checked.
   * @returns `true` when an unconsumed embedded marker exists in `text` for this attachment.
   */
  const alreadyEmbeddedAttachmentText = (attachment: Attachment): boolean => {
    if (!hasAnyEmbeddedMarkers) return false;
    const markers = [
      `<attached_file name="${escapeXmlAttribute(attachment.fileName)}"`,
      `--- Attached file: ${attachment.fileName} ---`,
    ];
    for (const marker of markers) {
      let remaining = remainingEmbeddedMarkers.get(marker);
      if (remaining === undefined) {
        remaining = 0;
        let searchFrom = 0;
        while (true) {
          const idx = text.indexOf(marker, searchFrom);
          if (idx < 0) break;
          remaining += 1;
          searchFrom = idx + marker.length;
        }
        remainingEmbeddedMarkers.set(marker, remaining);
      }
      if (remaining > 0) {
        remainingEmbeddedMarkers.set(marker, remaining - 1);
        return true;
      }
    }
    return false;
  };

  /**
   * Resolves extracted prompt text for a persisted attachment when available.
   *
   * @param attachment - Attachment to inspect or lazily re-read from disk.
   * @returns Extraction text metadata, or `undefined` when no text should be embedded.
   */
  async function resolveAttachmentText(
    attachment: Attachment,
  ): Promise<ResolvedAttachmentText | undefined> {
    const casted = attachment as ProcessedAttachment;
    if (casted.extractedText) {
      return {
        text: casted.extractedText,
        originalLength: casted.extractedTextOriginalLength ?? casted.extractedText.length,
        truncated: casted.extractedTextWasTruncated ?? false,
      };
    }

    if (attachment.mimeType === "application/pdf") {
      const absPath = resolveStoredAttachmentPath(attachment.filePath);
      if (!absPath) return undefined;
      // S8 fix: check in-memory LRU cache before re-parsing
      const cached = getCachedAttachmentText(absPath);
      if (cached !== undefined) return cached ?? undefined;
      // M8 fix: check file size before extraction to prevent OOM
      try {
        const fileSize = Bun.file(absPath).size;
        if (fileSize > MAX_PDF_EXTRACTION_BYTES) {
          const sizeMsg = clampExtractedText(
            `[PDF text extraction skipped: file size (${(fileSize / (1024 * 1024)).toFixed(1)}MB) exceeds the ${MAX_PDF_EXTRACTION_BYTES / (1024 * 1024)}MB extraction limit]`,
          );
          rememberAttachmentText(absPath, sizeMsg);
          return sizeMsg;
        }
      } catch {
        // stat failed — let the downstream read attempt fail
      }
      try {
        const buffer = await Bun.file(absPath).arrayBuffer();
        const clamped = clampExtractedText(await extractPdfText(new Uint8Array(buffer)));
        rememberAttachmentText(absPath, clamped);
        return clamped;
      } catch (e) {
        logWarn("PDF extraction failed", e);
        return undefined;
      }
    }

    const absPath = resolveStoredAttachmentPath(attachment.filePath);
    if (!absPath) return undefined;
    const cached = getCachedAttachmentText(absPath);
    if (cached !== undefined) return cached ?? undefined;
    try {
      const { bytes, truncatedAtRead } = await readStoredFileBytes(absPath, MAX_TEXT_READ_BYTES);
      const decoded = decodeUtf8Text(bytes, truncatedAtRead);
      if (decoded === null) {
        rememberAttachmentText(absPath, null);
        return undefined;
      }
      const clamped = clampExtractedText(decoded);
      const extracted = truncatedAtRead ? { ...clamped, truncated: true } : clamped;
      rememberAttachmentText(absPath, extracted);
      return extracted;
    } catch (e) {
      logWarn(`Failed reading attachment file: ${attachment.filePath}`, e);
    }
    return undefined;
  }

  // Append extracted text attachments to prompt text, but avoid doubling text already embedded in the stored message.
  for (const a of attachments) {
    const isImage = a.mimeType.startsWith("image/");
    const isAudio = a.mimeType.startsWith("audio/");
    const isVideo = a.mimeType.startsWith("video/");

    if (!isImage && !isAudio && !isVideo) {
      if (hasAnyEmbeddedMarkers && alreadyEmbeddedAttachmentText(a)) {
        continue;
      }
      const extracted = await resolveAttachmentText(a);
      if (extracted) {
        extractedTextAttachments.push({
          ...a,
          extractedText: extracted.text,
          extractedTextOriginalLength: extracted.originalLength,
          extractedTextWasTruncated: extracted.truncated,
        });
      }
      continue;
    }

    try {
      if (isImage && metadata && !metadata.hasVisionEncoder) continue;
      if (isAudio && metadata && !metadata.hasAudioEncoder) continue;
      if (isVideo && metadata && !metadata.hasVisionEncoder) continue;
      if (isAudio && isExtractedVideoAudioAttachment(a) && !(await shouldIncludeVideoAudio())) {
        continue;
      }

      const absPath = resolveStoredAttachmentPath(a.filePath);
      if (!absPath) {
        logWarn(`Invalid attachment path: ${a.filePath}`);
        continue;
      }
      if (!(await Bun.file(absPath).exists())) {
        logWarn(`Attachment file missing: ${absPath}`);
        continue;
      }

      const url = toMediaPathUrlFromAbsolute(absPath);
      if (!url) {
        logWarn(`Invalid attachment media URL path: ${a.filePath}`);
        continue;
      }
      if (isAudio && isExtractedVideoAudioAttachment(a)) {
        if (emittedSoundtrackPaths.has(a.filePath)) continue;
        logInfo(`Pushing extracted video audio URL path: ${url}`);
        pushExtractedAudio({ type: "input_audio", input_audio: { url } }, a.filePath);
        continue;
      }
      const mediaPart: ChatContentPart = isAudio
        ? { type: "input_audio", input_audio: { url } }
        : isVideo
          ? { type: "input_video", input_video: { url } }
          : { type: "image_url", image_url: { url } };
      if (mediaPart.type === "input_video" && (await shouldIncludeVideoAudio())) {
        const existing = findExistingSoundtrack(attachments, a);
        if (existing && !emittedSoundtrackPaths.has(existing.filePath)) {
          const existingAbs = resolveStoredAttachmentPath(existing.filePath);
          const audioUrl = existingAbs ? toMediaPathUrlFromAbsolute(existingAbs) : null;
          if (!existingAbs || !audioUrl) {
            logWarn(`Invalid extracted video audio path: ${existing.filePath}`);
          } else if (!(await Bun.file(existingAbs).exists())) {
            logWarn(`Extracted video audio file missing: ${existingAbs}`);
          } else {
            logInfo(`Pushing extracted video audio URL path: ${audioUrl}`);
            pushExtractedAudio(
              { type: "input_audio", input_audio: { url: audioUrl } },
              existing.filePath,
            );
          }
        }
      }
      logInfo(`Pushing media URL path: ${url}`);
      parts.push(mediaPart);
    } catch (e) {
      logWarn(`Failed resolving attachment file: ${a.filePath}`, e);
    }
  }

  const attachmentsBlock = mergeExtractedAttachmentText("", extractedTextAttachments);
  if (attachmentsBlock && text) {
    finalString = `${attachmentsBlock}\n\n${text}`;
  } else {
    finalString = attachmentsBlock || text;
  }

  if (parts.length > 0) {
    parts.push({ type: "text", text: finalString });
    return parts;
  }

  return finalString;
}
