/**
 * @packageDocumentation
 * Tracks real-time model-loading progress from `llama-server`'s `GET /models/sse`
 * endpoint across multi-stage loads (`text_model`, `spec_model`, `mmproj_model`).
 */

/**
 * Normalized model-loading progress snapshot broadcast to UI clients.
 */
export interface ModelLoadProgressSnapshot {
  /** Overall load percentage (`0`–`100`), or `null` while indeterminate. */
  progress: number | null;
  /** Active loading stage identifier (`starting`, `text_model`, `spec_model`, `mmproj_model`, `finalizing`). */
  stage: string;
  /** Human-readable description of the active stage. */
  detail: string;
}

/**
 * Parsed payload from one `llama-server` `/models/sse` `data:` JSON line.
 */
export interface ParsedModelSseEvent {
  /** Lifecycle status reported by llama-server (`loading`, `loaded`, `unloaded`, etc.). */
  status: string;
  /** Ordered list of loading stages, when supplied by the event. */
  stages?: string[] | undefined;
  /** Currently active stage identifier, when supplied by the event. */
  currentStage?: string | undefined;
  /** Fractional progress (`0`–`1`) within `currentStage`, when supplied. */
  stageValue?: number | undefined;
}

/**
 * Optional file sizes (in bytes) per loading stage used to weight multi-stage progress bars
 * proportionally to actual model/projector bytes loaded.
 */
export type StageByteWeights = Partial<Record<string, number>>;

const DEFAULT_STAGE_WEIGHTS: Record<string, number> = {
  text_model: 0.72,
  mmproj_model: 0.18,
  spec_model: 0.1,
};

const MIN_STAGE_WEIGHT = 0.08;

/**
 * Maps a `llama-server` stage identifier to a human-readable progress label.
 *
 * @param stage - Stage identifier emitted by `/models/sse` or the launcher.
 * @param isMapping - When `true`, reflects the brief initial `mmap` phase before tensor upload.
 * @returns Concise label suitable for the model-load progress bar.
 */
export function formatLoadStageDetail(stage: string, isMapping = false): string {
  switch (stage) {
    case "starting":
      return "Starting inference server";
    case "text_model":
      return isMapping ? "Mapping model weights" : "Loading model weights";
    case "spec_model":
      return "Loading draft model";
    case "mmproj_model":
      return "Loading vision/audio projector";
    case "finalizing":
      return "Finalizing context";
    default:
      return "Loading model";
  }
}

/**
 * Parses a single JSON payload from `llama-server`'s `/models/sse` stream.
 *
 * Accepts both the live `event: "status_change"` and documented `event: "model_status"`
 * shapes, including transitional stage-switch frames (`progress: { stage: "mmproj_model" }`).
 *
 * @param rawJson - Raw JSON text following `data:` in the SSE stream.
 * @returns Parsed event fields, or `null` when the payload is irrelevant or malformed.
 */
export function parseModelSseEvent(rawJson: string): ParsedModelSseEvent | null {
  const trimmed = rawJson.trim();
  if (!trimmed || trimmed === "[DONE]") return null;

  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    return null;
  }
  if (!parsed || typeof parsed !== "object") return null;

  const root = parsed as Record<string, unknown>;
  const eventName = typeof root["event"] === "string" ? root["event"] : "";
  if (eventName && eventName !== "status_change" && eventName !== "model_status") {
    return null;
  }

  const data =
    root["data"] && typeof root["data"] === "object"
      ? (root["data"] as Record<string, unknown>)
      : null;
  if (!data) return null;

  const status = typeof data["status"] === "string" ? data["status"] : "";
  if (!status) return null;

  const progress =
    data["progress"] && typeof data["progress"] === "object"
      ? (data["progress"] as Record<string, unknown>)
      : null;

  let stages: string[] | undefined;
  if (progress && Array.isArray(progress["stages"])) {
    const validStages = progress["stages"].filter(
      (item): item is string => typeof item === "string" && item.length > 0,
    );
    if (validStages.length > 0) {
      stages = validStages;
    }
  }

  let currentStage: string | undefined;
  if (progress && typeof progress["current"] === "string" && progress["current"].length > 0) {
    currentStage = progress["current"];
  } else if (progress && typeof progress["stage"] === "string" && progress["stage"].length > 0) {
    currentStage = progress["stage"];
  }

  let stageValue: number | undefined;
  if (progress && typeof progress["value"] === "number" && Number.isFinite(progress["value"])) {
    stageValue = Math.max(0, Math.min(1, progress["value"]));
  }

  return {
    status,
    ...(stages ? { stages } : {}),
    ...(currentStage ? { currentStage } : {}),
    ...(stageValue !== undefined ? { stageValue } : {}),
  };
}

/**
 * Computes normalized stage weights summing to `1.0` for the active stage list.
 *
 * When real file sizes are available for every stage, weights follow byte proportions
 * (clamped to {@link MIN_STAGE_WEIGHT} so small projectors still show visible progress).
 * Otherwise sensible per-stage defaults are normalized across the active stages.
 *
 * @param stages - Ordered stage names reported by `llama-server`.
 * @param stageBytes - Optional file sizes in bytes keyed by stage name.
 * @returns Array of normalized weights aligned with `stages`.
 */
export function resolveStageWeights(
  stages: readonly string[],
  stageBytes?: StageByteWeights,
): number[] {
  if (stages.length === 0) return [];
  if (stages.length === 1) return [1];

  const allHaveBytes =
    Boolean(stageBytes) &&
    stages.every((stage) => {
      const bytes = stageBytes?.[stage];
      return typeof bytes === "number" && Number.isFinite(bytes) && bytes > 0;
    });

  let rawWeights: number[];
  if (allHaveBytes && stageBytes) {
    const totalBytes = stages.reduce((sum, stage) => sum + (stageBytes[stage] ?? 0), 0);
    rawWeights = stages.map((stage) =>
      Math.max(MIN_STAGE_WEIGHT, (stageBytes[stage] ?? 0) / totalBytes),
    );
  } else {
    rawWeights = stages.map((stage) => DEFAULT_STAGE_WEIGHTS[stage] ?? 1 / stages.length);
  }

  const totalWeight = rawWeights.reduce((sum, weight) => sum + weight, 0);
  if (totalWeight <= 0) {
    return stages.map(() => 1 / stages.length);
  }
  return rawWeights.map((weight) => weight / totalWeight);
}

/**
 * Stateful monotonic reducer converting raw `/models/sse` events into smooth UI snapshots.
 *
 * Handles `noMmap: false` (default) cleanly without forcing slower load flags: while the
 * very first stage is still at `value === 0` (initial header/mmap phase), keeps `progress`
 * indeterminate (`null`) so the bar animates smoothly rather than appearing frozen at `0%`.
 * Once real tensor progress arrives (`value > 0` or a later stage begins), transitions cleanly
 * to a monotonic `0`–`100` determinate percentage across all stages.
 */
export class ModelLoadProgressTracker {
  private readonly stageBytes: StageByteWeights;
  private readonly useMmap: boolean;
  private knownStages: string[] = [];
  private highWaterPercent: number | null = null;
  private lastStage = "starting";

  /**
   * @param options - Optional stage file sizes and whether mmap is enabled (`!noMmap`).
   */
  constructor(options?: {
    stageBytes?: StageByteWeights | undefined;
    useMmap?: boolean | undefined;
  }) {
    this.stageBytes = options?.stageBytes ?? {};
    this.useMmap = options?.useMmap ?? true;
  }

  /**
   * Folds one parsed `/models/sse` event into a UI progress snapshot.
   *
   * @param event - Parsed event from {@link parseModelSseEvent}.
   * @returns Updated progress snapshot, or `null` when the event represents unload/no-op.
   */
  apply(event: ParsedModelSseEvent): ModelLoadProgressSnapshot | null {
    if (event.status === "unloaded" || event.status === "failed") {
      return null;
    }

    if (event.status === "loaded") {
      this.highWaterPercent = 100;
      this.lastStage = "finalizing";
      return {
        progress: 100,
        stage: "finalizing",
        detail: formatLoadStageDetail("finalizing"),
      };
    }

    if (event.status !== "loading") {
      return null;
    }

    if (event.stages && event.stages.length > 0) {
      this.knownStages = event.stages;
    }

    const activeStage = event.currentStage ?? this.lastStage;
    if (event.currentStage) {
      this.lastStage = event.currentStage;
    }

    const stages =
      this.knownStages.length > 0
        ? this.knownStages
        : activeStage && activeStage !== "starting"
          ? [activeStage]
          : [];

    if (stages.length === 0) {
      return {
        progress: this.highWaterPercent,
        stage: "starting",
        detail: formatLoadStageDetail("starting"),
      };
    }

    const stageIdx = stages.indexOf(activeStage);
    const effectiveIdx = Math.max(0, stageIdx);
    const weights = resolveStageWeights(stages, this.stageBytes);
    let completedFraction = 0;
    for (let i = 0; i < effectiveIdx; i++) {
      completedFraction += weights[i] ?? 0;
    }
    const stageWeight = weights[effectiveIdx] ?? 0;
    const stageValue = event.stageValue ?? 0;

    // While the initial stage has not reported any movement yet (for example during mmap
    // setup when `noMmap: false`), stay indeterminate instead of freezing at 0%.
    if (this.highWaterPercent === null && effectiveIdx === 0 && stageValue <= 0) {
      return {
        progress: null,
        stage: activeStage,
        detail: formatLoadStageDetail(activeStage, this.useMmap),
      };
    }

    const rawPercent = Math.round(
      Math.max(0, Math.min(1, completedFraction + stageWeight * stageValue)) * 100,
    );
    const percent =
      this.highWaterPercent === null ? rawPercent : Math.max(this.highWaterPercent, rawPercent);
    this.highWaterPercent = percent;

    const isDoneTransfer = percent >= 100 && effectiveIdx === stages.length - 1 && stageValue >= 1;
    const displayStage = isDoneTransfer ? "finalizing" : activeStage;

    return {
      progress: percent,
      stage: displayStage,
      detail: formatLoadStageDetail(displayStage),
    };
  }
}

/**
 * Watches `llama-server`'s `GET /models/sse` stream during startup and invokes `onSnapshot`
 * for each meaningful progress update.
 *
 * Exits quietly when aborted, when `status: "loaded"` arrives, or when an older `llama-server`
 * build does not implement `/models/sse` (HTTP 404/405/501).
 *
 * @param options - Target port, abort signal, tracker configuration, and callbacks.
 * @returns A promise that resolves once the SSE watcher finishes or is aborted.
 */
export async function watchModelLoadProgress(options: {
  port: number;
  signal: AbortSignal;
  stageBytes?: StageByteWeights | undefined;
  useMmap?: boolean | undefined;
  fetchImpl?: typeof fetch | undefined;
  onSnapshot: (snapshot: ModelLoadProgressSnapshot) => void;
}): Promise<void> {
  const { port, signal, stageBytes, useMmap, onSnapshot } = options;
  const fetchFn = options.fetchImpl ?? globalThis.fetch;
  const tracker = new ModelLoadProgressTracker({ stageBytes, useMmap });
  let lastBroadcastAt = 0;
  let lastKey = "";

  const emitSnapshot = (snapshot: ModelLoadProgressSnapshot, force = false): void => {
    const key = `${snapshot.stage}:${snapshot.progress ?? "indeterminate"}:${snapshot.detail}`;
    if (key === lastKey) return;
    const now = Date.now();
    const stageChanged = !lastKey.startsWith(`${snapshot.stage}:`);
    if (
      !force &&
      !stageChanged &&
      snapshot.progress !== 100 &&
      lastBroadcastAt > 0 &&
      now - lastBroadcastAt < 100
    ) {
      return;
    }
    lastKey = key;
    lastBroadcastAt = now;
    onSnapshot(snapshot);
  };

  while (!signal.aborted) {
    let res: Response;
    try {
      res = await fetchFn(`http://127.0.0.1:${port}/models/sse`, {
        headers: { Accept: "text/event-stream" },
        signal,
      });
    } catch {
      if (signal.aborted) return;
      await waitWithAbort(75, signal);
      continue;
    }

    if (signal.aborted) return;

    // Older llama-server builds without /models/sse return 404/405/501 — stop retrying cleanly.
    if (res.status === 404 || res.status === 405 || res.status === 501) {
      return;
    }
    if (!res.ok || !res.body) {
      await waitWithAbort(100, signal);
      continue;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let lineBuffer = "";
    let pendingData: string[] = [];

    const dispatchData = (): boolean => {
      if (pendingData.length === 0) return false;
      const raw = pendingData.join("\n");
      pendingData = [];
      const event = parseModelSseEvent(raw);
      if (!event) return false;
      const snapshot = tracker.apply(event);
      if (snapshot) {
        emitSnapshot(snapshot, event.status === "loaded");
      }
      return event.status === "loaded" || event.status === "unloaded" || event.status === "failed";
    };

    try {
      while (!signal.aborted) {
        const { done, value } = await reader.read();
        if (value) {
          lineBuffer += decoder.decode(value, { stream: true });
        }
        if (done) {
          lineBuffer += decoder.decode();
        }

        const lines = lineBuffer.split(/\r?\n/);
        lineBuffer = done ? "" : (lines.pop() ?? "");

        for (const line of lines) {
          if (line === "") {
            if (dispatchData()) return;
            continue;
          }
          if (line.startsWith("data:")) {
            pendingData.push(line.startsWith("data: ") ? line.slice(6) : line.slice(5));
          }
        }

        if (done) {
          if (dispatchData()) return;
          break;
        }
      }
    } catch {
      if (signal.aborted) return;
    } finally {
      await reader.cancel().catch(() => {});
    }

    if (signal.aborted) return;
    await waitWithAbort(150, signal);
  }
}

/**
 * Sleeps for `ms` milliseconds or resolves immediately when `signal` aborts.
 *
 * @param ms - Maximum wait duration in milliseconds.
 * @param signal - Abort signal cancelling the wait.
 * @returns A promise that resolves when the delay ends or aborts.
 */
function waitWithAbort(ms: number, signal: AbortSignal): Promise<void> {
  if (signal.aborted || ms <= 0) return Promise.resolve();
  return new Promise((resolve) => {
    const onAbort = () => {
      clearTimeout(timer);
      resolve();
    };
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal.addEventListener("abort", onAbort, { once: true });
  });
}
