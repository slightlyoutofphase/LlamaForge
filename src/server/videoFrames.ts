/**
 * @packageDocumentation
 * Extracts still frames from uploaded videos so inference can avoid llama.cpp's
 * Windows ffmpeg-pipe deadlock on `input_video`.
 */

import fs from "node:fs/promises";
import path from "node:path";
import { spawn } from "bun";
import type { AppSettings } from "../shared/types";
import { logWarn } from "./logger";
import { loadSettings } from "./persistence/settingsRepo";

/** Maximum number of JPEG frames sampled from a single video attachment. */
export const MAX_VIDEO_FRAMES = 16;

let cachedFfmpegPath: string | null | undefined;
/** Deduplicates concurrent extractions for the same `(outputDir, stem)` pair. */
const inFlightFrameExtractions = new Map<string, Promise<string[]>>();

/**
 * Builds ffmpeg arguments that sample up to {@link MAX_VIDEO_FRAMES} evenly spaced JPEG stills.
 *
 * When `durationSeconds` exceeds {@link MAX_VIDEO_FRAMES}, the frame rate is scaled to
 * `MAX_VIDEO_FRAMES / durationSeconds` so stills cover the full video rather than
 * truncating after the first 16 seconds.
 *
 * @param inputPath - Absolute path of the source video.
 * @param outputPattern - ffmpeg output pattern, e.g. `frame-%03d.jpg`.
 * @param durationSeconds - Optional video duration in seconds used to pace frame sampling.
 * @returns ffmpeg argv excluding the executable.
 */
export function buildFfmpegFrameArgs(
  inputPath: string,
  outputPattern: string,
  durationSeconds?: number,
): string[] {
  const fpsValue =
    typeof durationSeconds === "number" &&
    Number.isFinite(durationSeconds) &&
    durationSeconds > MAX_VIDEO_FRAMES
      ? Math.max(0.001, Number((MAX_VIDEO_FRAMES / durationSeconds).toFixed(4)))
      : 1;
  return [
    "-hide_banner",
    "-loglevel",
    "error",
    "-nostdin",
    "-y",
    "-i",
    inputPath,
    "-vf",
    `fps=${fpsValue},scale='min(1280,iw)':-2`,
    "-q:v",
    "3",
    "-frames:v",
    String(MAX_VIDEO_FRAMES),
    outputPattern,
  ];
}

/**
 * Uses a non-empty file stem so a nameless video still gets a flat frame file.
 *
 * @param stem - `path.parse` name of the source video.
 * @returns The stem, or `video` when the source name is blank.
 */
function frameStem(stem: string): string {
  const trimmed = stem.trim();
  return trimmed.length > 0 ? trimmed : "video";
}

/**
 * Escapes a file stem so it can be matched literally in a regular expression.
 *
 * @param value - Stem that may contain characters such as `+` or `(`.
 * @returns The stem with regex metacharacters escaped.
 */
function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/**
 * Builds the JPEG filename used for an extracted video frame.
 *
 * @param stem - File stem of the source video, without its extension.
 * @param index - 1-based frame index.
 * @returns File name such as `clip.frame-001.jpg`.
 */
export function videoFrameFileName(stem: string, index: number): string {
  return `${frameStem(stem)}.frame-${String(index).padStart(3, "0")}.jpg`;
}

/**
 * Builds the ffmpeg output pattern for one video's frames.
 *
 * Percent signs in the stem are doubled so ffmpeg treats them as literal characters.
 *
 * @param stem - File stem of the source video, without its extension.
 * @returns A pattern such as `clip.frame-%03d.jpg`.
 */
export function videoFrameOutputPattern(stem: string): string {
  return `${frameStem(stem).replaceAll("%", "%%")}.frame-%03d.jpg`;
}

/**
 * Lists existing extracted JPEG frames for one video in a directory.
 *
 * @param directory - Message folder that may already contain frame files.
 * @param stem - File stem of the source video, without its extension.
 * @returns Absolute paths for that video only, sorted by frame index.
 */
export async function listExistingVideoFrames(directory: string, stem: string): Promise<string[]> {
  const pattern = new RegExp(`^${escapeRegExp(frameStem(stem))}\\.frame-\\d{3}\\.jpg$`, "i");
  try {
    const entries = await fs.readdir(directory);
    return entries
      .filter((name) => pattern.test(name))
      .sort()
      .map((name) => path.join(directory, name));
  } catch {
    return [];
  }
}

/**
 * Resolves an ffmpeg executable from settings, PATH, or the llama-server directory.
 *
 * A missing executable is not cached, so installing ffmpeg is picked up on the next video.
 *
 * @param settings - Application settings that may include a llama-server path.
 * @returns Absolute or PATH-resolved ffmpeg command, or `null` when unavailable.
 */
export async function resolveFfmpegPath(settings: AppSettings): Promise<string | null> {
  if (cachedFfmpegPath) return cachedFfmpegPath;

  const exe = process.platform === "win32" ? "ffmpeg.exe" : "ffmpeg";
  const candidates: string[] = ["ffmpeg", exe];
  if (settings.llamaServerPath) {
    candidates.push(path.join(path.dirname(settings.llamaServerPath), exe));
  }

  for (const candidate of candidates) {
    if (await ffmpegExists(candidate)) {
      cachedFfmpegPath = candidate;
      return candidate;
    }
  }

  return null;
}

/**
 * Spawns a subprocess with a wall-clock timeout and 1-second `SIGKILL` escalation.
 *
 * @param cmd - Executable and arguments.
 * @param timeoutMs - Maximum runtime before terminating the child.
 * @returns Captured stdout/stderr and exit code (`null` on spawn error or timeout).
 */
async function runSubprocessWithKillEscalation(
  cmd: string[],
  timeoutMs: number,
): Promise<{ stdout: string; stderr: string; exitCode: number | null }> {
  try {
    const proc = spawn({
      cmd,
      stdout: "pipe",
      stderr: "pipe",
      windowsHide: true,
    });
    let timedOut = false;
    let killTimer: ReturnType<typeof setTimeout> | undefined;
    const timeout = setTimeout(() => {
      timedOut = true;
      try {
        proc.kill();
      } catch {
        // Already exited.
      }
      killTimer = setTimeout(() => {
        try {
          proc.kill("SIGKILL");
        } catch {
          // Already exited.
        }
      }, 1000);
    }, timeoutMs);
    try {
      const [stdout, stderr, exitCode] = await Promise.all([
        new Response(proc.stdout).text(),
        new Response(proc.stderr).text(),
        proc.exited,
      ]);
      return { stdout, stderr, exitCode: timedOut ? null : exitCode };
    } finally {
      clearTimeout(timeout);
      if (killTimer) clearTimeout(killTimer);
    }
  } catch {
    return { stdout: "", stderr: "", exitCode: null };
  }
}

/**
 * Probes whether an ffmpeg executable can be launched.
 *
 * @param command - Candidate ffmpeg path.
 * @returns `true` when `ffmpeg -version` exits successfully.
 */
async function ffmpegExists(command: string): Promise<boolean> {
  const result = await runSubprocessWithKillEscalation([command, "-hide_banner", "-version"], 4000);
  return result.exitCode === 0;
}

/**
 * Best-effort duration probe using sibling `ffprobe` so frame extraction spans the full video.
 *
 * @param ffmpegPath - Resolved ffmpeg binary path or command name.
 * @param inputPath - Absolute path of the video file.
 * @returns Positive duration in seconds, or `undefined` when unavailable.
 */
async function probeVideoDurationSeconds(
  ffmpegPath: string,
  inputPath: string,
): Promise<number | undefined> {
  const probeExe = process.platform === "win32" ? "ffprobe.exe" : "ffprobe";
  const ffprobeCmd =
    path.basename(ffmpegPath) === ffmpegPath
      ? probeExe
      : path.join(path.dirname(ffmpegPath), probeExe);
  const result = await runSubprocessWithKillEscalation(
    [
      ffprobeCmd,
      "-hide_banner",
      "-loglevel",
      "error",
      "-show_entries",
      "format=duration",
      "-of",
      "csv=p=0",
      inputPath,
    ],
    10_000,
  );
  if (result.exitCode !== 0) return undefined;
  const parsed = Number.parseFloat(result.stdout.trim());
  return Number.isFinite(parsed) && parsed > 0 ? parsed : undefined;
}

/**
 * Extracts evenly paced JPEG frames from a video file using ffmpeg.
 *
 * Frames already extracted for this video's stem are reused. Another video in the
 * same folder keeps its own `stem.frame-NNN.jpg` files. Extraction writes to a
 * staging directory first and renames frames into `outputDir` only after ffmpeg
 * succeeds, and concurrent callers for the same video coalesce on one extraction.
 *
 * @param inputPath - Absolute path of the source video.
 * @param outputDir - Directory that will receive JPEG frames.
 * @returns Absolute JPEG paths, or an empty array when extraction fails.
 */
export async function extractVideoFrames(inputPath: string, outputDir: string): Promise<string[]> {
  const stem = path.parse(inputPath).name;
  const existing = await listExistingVideoFrames(outputDir, stem);
  if (existing.length > 0) return existing;

  const dedupeKey = `${path.resolve(outputDir)}\0${frameStem(stem)}`;
  const inFlight = inFlightFrameExtractions.get(dedupeKey);
  if (inFlight) return inFlight;

  const task = extractVideoFramesUncached(inputPath, outputDir, stem).finally(() => {
    inFlightFrameExtractions.delete(dedupeKey);
  });
  inFlightFrameExtractions.set(dedupeKey, task);
  return task;
}

/**
 * Performs one staged ffmpeg frame extraction without coalescing callers.
 *
 * @param inputPath - Absolute path of the source video.
 * @param outputDir - Target directory for published JPEG frames.
 * @param stem - Source video filename stem.
 * @returns Published frame paths, or an empty array on failure.
 */
async function extractVideoFramesUncached(
  inputPath: string,
  outputDir: string,
  stem: string,
): Promise<string[]> {
  const existing = await listExistingVideoFrames(outputDir, stem);
  if (existing.length > 0) return existing;

  const settings = await loadSettings();
  const ffmpeg = await resolveFfmpegPath(settings);
  if (!ffmpeg) {
    logWarn("[videoFrames] ffmpeg was not found; video attachments cannot be sampled into stills.");
    return [];
  }

  await fs.mkdir(outputDir, { recursive: true });
  const tempDir = await fs.mkdtemp(path.join(outputDir, ".frames-tmp-"));
  const outputPattern = path.join(tempDir, videoFrameOutputPattern(stem));
  try {
    const durationSeconds = await probeVideoDurationSeconds(ffmpeg, inputPath);
    const result = await runSubprocessWithKillEscalation(
      [ffmpeg, ...buildFfmpegFrameArgs(inputPath, outputPattern, durationSeconds)],
      60_000,
    );
    if (result.exitCode !== 0) {
      logWarn("[videoFrames] ffmpeg frame extraction failed", {
        inputPath,
        exitCode: result.exitCode,
        stderr: result.stderr.slice(0, 500),
      });
      return [];
    }

    const stagedFrames = await listExistingVideoFrames(tempDir, stem);
    if (stagedFrames.length === 0) return [];
    const published: string[] = [];
    try {
      for (const stagedPath of stagedFrames) {
        const destPath = path.join(outputDir, path.basename(stagedPath));
        await fs.rename(stagedPath, destPath);
        published.push(destPath);
      }
      return published;
    } catch (renameErr) {
      // Roll back partial publishes so future calls do not cache an incomplete frame set.
      for (const partialPath of published) {
        await fs.unlink(partialPath).catch(() => {});
      }
      logWarn("[videoFrames] Failed to publish extracted frames atomically", {
        inputPath,
        error: renameErr instanceof Error ? renameErr.message : String(renameErr),
      });
      return [];
    }
  } finally {
    await fs.rm(tempDir, { recursive: true, force: true }).catch(() => {});
  }
}

/**
 * Clears the cached ffmpeg path and in-flight extraction map. Intended for tests.
 *
 * @returns No return value.
 * @internal
 */
export function __resetFfmpegCache(): void {
  cachedFfmpegPath = undefined;
  inFlightFrameExtractions.clear();
}
