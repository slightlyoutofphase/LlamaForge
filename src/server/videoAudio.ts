/**
 * @packageDocumentation
 * Probes video attachments for audio streams and extracts a cached WAV sidecar
 * so inference can send `input_video` and `input_audio` as separate parts.
 * The switch is ignored when `general.architecture` is `lfm3` because that
 * model receives the soundtrack from the video file. It stays effective for
 * every other architecture.
 */

import fs from "node:fs/promises";
import path from "node:path";
import { spawn } from "bun";
import {
  EXTRACTED_AUDIO_SUFFIX,
  NO_AUDIO_MARKER_SUFFIX,
  isExtractedVideoAudioAttachment,
  videoAudioSidecarOwnerStem,
} from "../shared/extractedAudio";
import type { AppSettings } from "../shared/types";
import { logInfo, logWarn } from "./logger";
import { loadSettings } from "./persistence/settingsRepo";

export {
  EXTRACTED_AUDIO_SUFFIX,
  NO_AUDIO_MARKER_SUFFIX,
  isExtractedVideoAudioAttachment,
  videoAudioSidecarOwnerStem,
};

const PROBE_TIMEOUT_MS = 10_000;
const EXTRACT_TIMEOUT_MS = 120_000;
const VERSION_TIMEOUT_MS = 4_000;

let cachedFfmpegPath: string | null | undefined;
/** Epoch milliseconds until a remembered ffmpeg miss may be searched again. */
let ffmpegMissUntil = 0;
const FFMPEG_MISS_TTL_MS = 60_000;
let cachedFfprobePath: string | null | undefined;
/** Epoch milliseconds until a remembered ffprobe miss may be searched again. */
let ffprobeMissUntil = 0;
const FFPROBE_MISS_TTL_MS = 60_000;
/** Test override: `present` skips the search, `missing` forces a miss, `real` searches. */
let ffprobeTestMode: "real" | "present" | "missing" = "real";
/** Counts real ffprobe searches, not TTL short-circuits. */
let ffprobeSearchCount = 0;
const inFlightSidecars = new Map<string, Promise<string | null>>();

/**
 * Probes whether the container declares an audio stream.
 * `null` means the probe failed and the result must not be cached as silence.
 */
export type VideoAudioProbeFn = (inputPath: string) => Promise<boolean | null>;

/**
 * Extracts the first audio stream from a video into `outputPath`.
 *
 * @returns `true` when extraction wrote a usable file.
 */
export type VideoAudioExtractFn = (inputPath: string, outputPath: string) => Promise<boolean>;

let probeImpl: VideoAudioProbeFn = probeVideoHasAudioStream;
let extractImpl: VideoAudioExtractFn = extractVideoAudioTrack;

/**
 * Absolute sidecar paths derived from a stored video attachment path.
 */
export interface VideoAudioSidecarPaths {
  /** PCM WAV extracted from the video soundtrack, when present. */
  audioPath: string;
  /** Empty marker file written when ffprobe reports no audio stream. */
  markerPath: string;
}

/**
 * Result of a timed subprocess used for ffprobe/ffmpeg helpers.
 */
interface TimedCommandResult {
  /** Process exit code, or `null` when the process could not be started. */
  exitCode: number | null;
  /** Captured standard output. */
  stdout: string;
  /** Captured standard error. */
  stderr: string;
}

/**
 * Builds the WAV and no-audio marker paths that sit beside a video attachment.
 *
 * @param videoAbsPath - Absolute path of the stored video file.
 * @returns Sidecar paths that share the video's directory and basename stem.
 */
export function videoAudioSidecarPaths(videoAbsPath: string): VideoAudioSidecarPaths {
  const parsed = path.parse(videoAbsPath);
  return {
    audioPath: path.join(parsed.dir, `${parsed.name}${EXTRACTED_AUDIO_SUFFIX}`),
    markerPath: path.join(parsed.dir, `${parsed.name}${NO_AUDIO_MARKER_SUFFIX}`),
  };
}

/**
 * Builds copy pairs so a branched video keeps its extracted-audio cache.
 *
 * @param oldVideoPath - Absolute path of the source video.
 * @param newVideoPath - Absolute path of the copied video.
 * @returns Old-to-new sidecar path pairs (files may not exist yet).
 */
export function videoAudioSidecarCopyPlan(
  oldVideoPath: string,
  newVideoPath: string,
): Array<{ oldPath: string; newPath: string }> {
  const oldSide = videoAudioSidecarPaths(oldVideoPath);
  const newSide = videoAudioSidecarPaths(newVideoPath);
  return [
    { oldPath: oldSide.audioPath, newPath: newSide.audioPath },
    { oldPath: oldSide.markerPath, newPath: newSide.markerPath },
  ];
}

/**
 * Derives an ffprobe command from a resolved ffmpeg path.
 *
 * Bare PATH lookups (`ffmpeg` / `ffmpeg.exe`) stay as bare `ffprobe` commands.
 * Absolute ffmpeg paths use the sibling `ffprobe` binary in the same directory.
 *
 * @param ffmpegPath - Resolved ffmpeg command or absolute path.
 * @returns ffprobe command suitable for `spawn`.
 */
export function ffprobeCommandFromFfmpeg(ffmpegPath: string): string {
  const probeExe = process.platform === "win32" ? "ffprobe.exe" : "ffprobe";
  if (path.basename(ffmpegPath) === ffmpegPath) {
    return probeExe;
  }
  return path.join(path.dirname(ffmpegPath), probeExe);
}

/**
 * Builds ffprobe arguments that inspect only the first audio stream's codec type.
 *
 * This is a container-metadata read; it does not decode audio samples.
 *
 * @param inputPath - Absolute path of the video to probe.
 * @returns ffprobe argv excluding the executable.
 */
export function buildFfprobeHasAudioArgs(inputPath: string): string[] {
  return [
    "-hide_banner",
    "-loglevel",
    "error",
    "-select_streams",
    "a:0",
    "-show_entries",
    "stream=codec_type",
    "-of",
    "csv=p=0",
    inputPath,
  ];
}

/** Maximum soundtrack duration extracted from a video attachment (1 hour). */
export const MAX_EXTRACTED_AUDIO_SECONDS = 3600;

/** Maximum extracted WAV size in bytes (~120 MB, matching 1h of 16 kHz mono PCM). */
export const MAX_EXTRACTED_AUDIO_BYTES = 120_000_000;

/**
 * Builds ffmpeg arguments that extract the first audio stream to bounded 16 kHz mono PCM WAV.
 *
 * Output is WAV because llama-server `input_audio` is decoded by miniaudio,
 * which accepts mp3, wav, and flac. Downmixing to 16 kHz mono matches audio
 * encoders and prevents multi-channel movies from writing gigabytes to disk.
 *
 * @param inputPath - Absolute path of the source video.
 * @param outputPath - Absolute path of the WAV sidecar to write.
 * @returns ffmpeg argv excluding the executable.
 */
export function buildFfmpegExtractAudioArgs(inputPath: string, outputPath: string): string[] {
  return [
    "-hide_banner",
    "-loglevel",
    "error",
    "-nostdin",
    "-y",
    "-i",
    inputPath,
    "-vn",
    "-map",
    "0:a:0",
    "-ac",
    "1",
    "-ar",
    "16000",
    "-t",
    String(MAX_EXTRACTED_AUDIO_SECONDS),
    "-fs",
    String(MAX_EXTRACTED_AUDIO_BYTES),
    "-c:a",
    "pcm_s16le",
    outputPath,
  ];
}

/**
 * Interprets ffprobe stdout from {@link buildFfprobeHasAudioArgs}.
 *
 * @param stdout - Raw ffprobe standard output.
 * @returns `true` when at least one audio stream was reported.
 */
export function ffprobeStdoutIndicatesAudio(stdout: string): boolean {
  return stdout.split(/\r?\n/).some((line) => {
    const trimmed = line.trim().toLowerCase();
    return trimmed === "audio" || trimmed.startsWith("audio,");
  });
}

/**
 * Resolves a cached WAV sidecar for a video, extracting at most once per file.
 *
 * Existing `{stem}.extracted-audio.wav` files are reused. Videos without an
 * audio stream write a `{stem}.no-audio` marker so later sends skip ffprobe.
 *
 * @param videoAbsPath - Absolute path of the stored video attachment.
 * @returns Absolute WAV path when audio exists, or `null` when it does not.
 */
export async function resolveVideoAudioSidecar(videoAbsPath: string): Promise<string | null> {
  const existing = inFlightSidecars.get(videoAbsPath);
  if (existing) return existing;

  const promise = resolveVideoAudioSidecarUncached(videoAbsPath).finally(() => {
    inFlightSidecars.delete(videoAbsPath);
  });
  inFlightSidecars.set(videoAbsPath, promise);
  return promise;
}

/**
 * Replaces the audio-stream probe used by {@link resolveVideoAudioSidecar}.
 *
 * @param impl - Replacement probe, or `null` to restore the ffprobe default.
 * @returns No return value.
 * @internal
 */
export function __setVideoAudioProbe(impl: VideoAudioProbeFn | null): void {
  probeImpl = impl ?? probeVideoHasAudioStream;
}

/**
 * Replaces the soundtrack extractor used by {@link resolveVideoAudioSidecar}.
 *
 * @param impl - Replacement extractor, or `null` to restore the ffmpeg default.
 * @returns No return value.
 * @internal
 */
export function __setVideoAudioExtract(impl: VideoAudioExtractFn | null): void {
  extractImpl = impl ?? extractVideoAudioTrack;
}

/**
 * Clears ffprobe path cache, in-flight sidecar work, and test overrides.
 *
 * @returns No return value.
 * @internal
 */
export function __resetVideoAudioState(): void {
  cachedFfmpegPath = undefined;
  ffmpegMissUntil = 0;
  cachedFfprobePath = undefined;
  ffprobeMissUntil = 0;
  ffprobeTestMode = "real";
  ffprobeSearchCount = 0;
  inFlightSidecars.clear();
  probeImpl = probeVideoHasAudioStream;
  extractImpl = extractVideoAudioTrack;
}

/**
 * Forces ffprobe lookup for tests.
 *
 * @param mode - `present` treats ffprobe as installed, `missing` treats it as absent, `real` searches.
 * @returns No return value.
 * @internal
 */
export function __setFfprobeAvailabilityForTests(mode: "real" | "present" | "missing"): void {
  ffprobeTestMode = mode;
  ffprobeMissUntil = 0;
  if (mode !== "present") cachedFfprobePath = undefined;
}

/**
 * Forgets a cached ffprobe miss so the next lookup searches again.
 *
 * @returns No return value.
 * @internal
 */
export function __expireFfprobeMissForTests(): void {
  ffprobeMissUntil = 0;
}

/**
 * Returns how many times ffprobe was actually searched, ignoring TTL hits.
 *
 * @returns Search count since the last reset.
 * @internal
 */
export function __ffprobeSearchCount(): number {
  return ffprobeSearchCount;
}

/**
 * Path of the marker written when ffprobe runs but cannot read a video.
 *
 * @param videoAbsPath - Absolute path of the video.
 * @returns Marker path beside the video.
 */
export function videoProbeFailedMarkerPath(videoAbsPath: string): string {
  const parsed = path.parse(videoAbsPath);
  return path.join(parsed.dir, `${parsed.name}.probe-failed`);
}

/**
 * Resolves one video's audio sidecar without coalescing concurrent callers.
 *
 * @param videoAbsPath - Absolute path of the stored video attachment.
 * @returns Absolute WAV path when audio exists, or `null` otherwise.
 */
async function resolveVideoAudioSidecarUncached(videoAbsPath: string): Promise<string | null> {
  const { audioPath, markerPath } = videoAudioSidecarPaths(videoAbsPath);

  if (await fileExistsNonEmpty(audioPath)) {
    logInfo(`[videoAudio] Reusing extracted soundtrack sidecar for ${videoAbsPath}`);
    return audioPath;
  }
  if (await fileExists(markerPath)) {
    return null;
  }
  const failedMarker = videoProbeFailedMarkerPath(videoAbsPath);
  const videoStat = await Bun.file(videoAbsPath)
    .stat()
    .catch(() => null);
  if (videoStat && (await probeFailedMarkerIsCurrent(failedMarker, videoStat.mtimeMs))) {
    return null;
  }

  const hasAudio = await probeImpl(videoAbsPath);
  if (hasAudio === null) {
    const probeWasReal = probeImpl === probeVideoHasAudioStream;
    const ffprobeKnown = ffprobeTestMode === "present" || Boolean(cachedFfprobePath);
    if (ffprobeKnown || probeWasReal) {
      const settings = await loadSettings();
      if (await resolveFfprobePath(settings)) await writeProbeFailedMarker(failedMarker);
    }
    return null;
  }
  if (hasAudio === false) {
    try {
      await Bun.write(markerPath, "");
    } catch (error) {
      logWarn("[videoAudio] Failed to write no-audio marker", {
        markerPath,
        error: error instanceof Error ? error.message : String(error),
      });
    }
    return null;
  }
  if (hasAudio !== true) {
    return null;
  }

  const tempAudioPath = `${audioPath}.${crypto.randomUUID()}.tmp.wav`;
  try {
    const extracted = await extractImpl(videoAbsPath, tempAudioPath);
    if (!extracted || !(await fileExistsNonEmpty(tempAudioPath))) {
      await removeIfPresent(tempAudioPath);
      return null;
    }
    await fs.rename(tempAudioPath, audioPath);
    logInfo(`[videoAudio] Extracted soundtrack sidecar for ${videoAbsPath}`);
    return audioPath;
  } catch (error) {
    logWarn("[videoAudio] Failed to finalize extracted soundtrack sidecar", {
      audioPath,
      error: error instanceof Error ? error.message : String(error),
    });
    await removeIfPresent(tempAudioPath);
    return null;
  }
}

/**
 * Probes a video container for an audio stream using ffprobe metadata.
 *
 * @param inputPath - Absolute path of the video to inspect.
 * @returns `true` when an audio stream exists, `false` when none exists, or `null` on probe failure.
 */
async function probeVideoHasAudioStream(inputPath: string): Promise<boolean | null> {
  const settings = await loadSettings();
  const ffprobe = await resolveFfprobePath(settings);
  if (!ffprobe) {
    logWarn("[videoAudio] ffprobe was not found; video soundtrack detection is unavailable.");
    return null;
  }

  const result = await runTimedCommand(
    [ffprobe, ...buildFfprobeHasAudioArgs(inputPath)],
    PROBE_TIMEOUT_MS,
  );
  if (result.exitCode === null) {
    return null;
  }
  if (result.exitCode !== 0) {
    logWarn("[videoAudio] ffprobe audio-stream probe failed", {
      inputPath,
      exitCode: result.exitCode,
      stderr: result.stderr.slice(0, 500),
    });
    return null;
  }
  return ffprobeStdoutIndicatesAudio(result.stdout);
}

/**
 * Extracts the first audio stream of a video to a PCM WAV sidecar.
 *
 * @param inputPath - Absolute path of the source video.
 * @param outputPath - Absolute path of the WAV file to write.
 * @returns `true` when ffmpeg exits successfully.
 */
async function extractVideoAudioTrack(inputPath: string, outputPath: string): Promise<boolean> {
  const settings = await loadSettings();
  const ffmpeg = await resolveFfmpegPath(settings);
  if (!ffmpeg) {
    logWarn("[videoAudio] ffmpeg was not found; video soundtrack extraction is unavailable.");
    return false;
  }

  await fs.mkdir(path.dirname(outputPath), { recursive: true });
  const result = await runTimedCommand(
    [ffmpeg, ...buildFfmpegExtractAudioArgs(inputPath, outputPath)],
    EXTRACT_TIMEOUT_MS,
  );
  if (result.exitCode === 0) {
    return true;
  }
  logWarn("[videoAudio] ffmpeg soundtrack extraction failed", {
    inputPath,
    outputPath,
    exitCode: result.exitCode,
    stderr: result.stderr.slice(0, 500),
  });
  return false;
}

/**
 * Checks whether a candidate executable exists via `Bun.which` (for bare PATH names)
 * or `Bun.file().exists()` (for explicit paths) before spawning a subprocess check.
 *
 * @param candidate - Bare executable name or explicit filesystem path.
 * @returns Resolved executable command when found, or `null` when absent.
 */
async function resolveExistingCandidate(candidate: string): Promise<string | null> {
  const hasSeparator = candidate.includes("/") || candidate.includes("\\");
  if (!hasSeparator) {
    return Bun.which(candidate);
  }
  try {
    return (await Bun.file(candidate).exists()) ? candidate : null;
  } catch {
    return null;
  }
}

/**
 * Resolves an ffmpeg executable from PATH or the llama-server directory.
 *
 * A missing executable is remembered for 60 seconds, so installing ffmpeg is picked up
 * on a later video without re-spawning subprocess probes on every call.
 *
 * @param settings - Application settings that may include a llama-server path.
 * @returns Absolute or PATH-resolved ffmpeg command, or `null` when unavailable.
 */
async function resolveFfmpegPath(settings: AppSettings): Promise<string | null> {
  if (cachedFfmpegPath) return cachedFfmpegPath;
  if (Date.now() < ffmpegMissUntil) return null;

  const exe = process.platform === "win32" ? "ffmpeg.exe" : "ffmpeg";
  const rawCandidates: string[] = ["ffmpeg", exe];
  if (settings.llamaServerPath) {
    rawCandidates.push(path.join(path.dirname(settings.llamaServerPath), exe));
  }

  const seen = new Set<string>();
  for (const raw of rawCandidates) {
    const resolved = await resolveExistingCandidate(raw);
    if (!resolved) continue;
    const key = process.platform === "win32" ? resolved.toLowerCase() : resolved;
    if (seen.has(key)) continue;
    seen.add(key);
    if (await commandSupportsVersion(resolved)) {
      cachedFfmpegPath = resolved;
      return resolved;
    }
  }

  ffmpegMissUntil = Date.now() + FFMPEG_MISS_TTL_MS;
  return null;
}

/**
 * Resolves an ffprobe executable next to ffmpeg or on PATH.
 *
 * A missing executable is remembered for 60 seconds, so installing ffprobe is picked up
 * on a later video without probing on every payload.
 *
 * @param settings - Application settings used to locate ffmpeg.
 * @returns Absolute or PATH-resolved ffprobe command, or `null` when unavailable.
 */
async function resolveFfprobePath(settings: AppSettings): Promise<string | null> {
  if (ffprobeTestMode === "present") return cachedFfprobePath || "ffprobe";
  if (cachedFfprobePath) return cachedFfprobePath;
  if (Date.now() < ffprobeMissUntil) return null;
  ffprobeSearchCount += 1;
  if (ffprobeTestMode === "missing") {
    ffprobeMissUntil = Date.now() + FFPROBE_MISS_TTL_MS;
    return null;
  }

  const rawCandidates: string[] = [];
  const ffmpeg = await resolveFfmpegPath(settings);
  if (ffmpeg) {
    rawCandidates.push(ffprobeCommandFromFfmpeg(ffmpeg));
  }
  const exe = process.platform === "win32" ? "ffprobe.exe" : "ffprobe";
  rawCandidates.push("ffprobe", exe);
  if (settings.llamaServerPath) {
    rawCandidates.push(path.join(path.dirname(settings.llamaServerPath), exe));
  }

  const seen = new Set<string>();
  for (const raw of rawCandidates) {
    const resolved = await resolveExistingCandidate(raw);
    if (!resolved) continue;
    const key = process.platform === "win32" ? resolved.toLowerCase() : resolved;
    if (seen.has(key)) continue;
    seen.add(key);
    if (await commandSupportsVersion(resolved)) {
      cachedFfprobePath = resolved;
      return resolved;
    }
  }

  ffprobeMissUntil = Date.now() + FFPROBE_MISS_TTL_MS;
  return null;
}

/**
 * Returns whether a failed-probe marker is still newer than the video.
 *
 * @param markerPath - `<stem>.probe-failed` path.
 * @param videoMtimeMs - Video modification time in milliseconds.
 * @returns `true` when the marker exists and is at least as new as the video.
 */
async function probeFailedMarkerIsCurrent(
  markerPath: string,
  videoMtimeMs: number,
): Promise<boolean> {
  try {
    const stat = await Bun.file(markerPath).stat();
    return stat.mtimeMs >= videoMtimeMs;
  } catch {
    return false;
  }
}

/**
 * Writes a failed-probe marker so the same file is not probed again until it changes.
 *
 * @param markerPath - Marker path beside the video.
 * @returns No return value.
 */
async function writeProbeFailedMarker(markerPath: string): Promise<void> {
  try {
    await Bun.write(markerPath, "");
  } catch (error) {
    logWarn("[videoAudio] Failed to write probe-failed marker", {
      markerPath,
      error: error instanceof Error ? error.message : String(error),
    });
  }
}

/**
 * Probes whether a command understands `-hide_banner -version`.
 *
 * @param command - Candidate executable path or PATH name.
 * @returns `true` when the process exits successfully.
 */
async function commandSupportsVersion(command: string): Promise<boolean> {
  const result = await runTimedCommand([command, "-hide_banner", "-version"], VERSION_TIMEOUT_MS);
  return result.exitCode === 0;
}

/**
 * Spawns a process, captures stdio, and kills it (with SIGKILL escalation) if it exceeds `timeoutMs`.
 *
 * @param cmd - Executable and arguments.
 * @param timeoutMs - Kill timeout in milliseconds.
 * @returns Captured exit code and stdio, with `exitCode` null when spawn fails or times out.
 */
async function runTimedCommand(cmd: string[], timeoutMs: number): Promise<TimedCommandResult> {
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
      return { exitCode: timedOut ? null : exitCode, stdout, stderr };
    } finally {
      clearTimeout(timeout);
      if (killTimer) clearTimeout(killTimer);
    }
  } catch {
    return { exitCode: null, stdout: "", stderr: "" };
  }
}

/**
 * Returns whether a path exists on disk.
 *
 * @param absPath - Absolute filesystem path.
 * @returns `true` when the file exists.
 */
async function fileExists(absPath: string): Promise<boolean> {
  try {
    return await Bun.file(absPath).exists();
  } catch {
    return false;
  }
}

/**
 * Returns whether a path exists and contains at least one byte.
 *
 * @param absPath - Absolute filesystem path.
 * @returns `true` when the file exists and is non-empty.
 */
async function fileExistsNonEmpty(absPath: string): Promise<boolean> {
  try {
    const stat = await Bun.file(absPath).stat();
    return stat.isFile() && stat.size > 0;
  } catch {
    return false;
  }
}

/**
 * Deletes a path when present, ignoring missing-file errors.
 *
 * @param absPath - Absolute filesystem path to remove.
 * @returns No return value.
 */
async function removeIfPresent(absPath: string): Promise<void> {
  try {
    await Bun.file(absPath).delete();
  } catch {
    // Missing output is the desired state after a failed extract.
  }
}
