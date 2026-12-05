/**
 * @packageDocumentation
 * Tests for `llama-server` `/models/sse` loading progress parsing, multi-stage
 * weighting, mmap indeterminate handling, and SSE stream watching.
 */

import { describe, expect, it } from "bun:test";
import {
  formatLoadStageDetail,
  type ModelLoadProgressSnapshot,
  ModelLoadProgressTracker,
  parseModelSseEvent,
  resolveStageWeights,
  watchModelLoadProgress,
} from "../../src/server/modelLoadProgress";
import { asFetch } from "../fixtures";

describe("modelLoadProgress", () => {
  it("parses status_change, model_status, transitional stage, and loaded payloads", () => {
    expect(
      parseModelSseEvent(
        JSON.stringify({
          model: "qwen.gguf",
          event: "status_change",
          data: {
            status: "loading",
            progress: {
              stages: ["text_model", "mmproj_model"],
              current: "text_model",
              value: 0.782,
            },
          },
        }),
      ),
    ).toEqual({
      status: "loading",
      stages: ["text_model", "mmproj_model"],
      currentStage: "text_model",
      stageValue: 0.782,
    });

    // Live transitional event observed from llama-server between stages.
    expect(
      parseModelSseEvent(
        JSON.stringify({
          model: "qwen.gguf",
          event: "status_change",
          data: { status: "loading", progress: { stage: "mmproj_model" } },
        }),
      ),
    ).toEqual({
      status: "loading",
      currentStage: "mmproj_model",
    });

    expect(
      parseModelSseEvent(
        JSON.stringify({
          model: "qwen.gguf",
          event: "model_status",
          data: { status: "loaded" },
        }),
      ),
    ).toEqual({ status: "loaded" });

    expect(parseModelSseEvent("[DONE]")).toBeNull();
    expect(parseModelSseEvent("{broken")).toBeNull();
    expect(
      parseModelSseEvent(JSON.stringify({ model: "*", event: "models_reload", data: {} })),
    ).toBeNull();
  });

  it("weights stages proportionally by file size with a minimum visible floor", () => {
    const weights = resolveStageWeights(["text_model", "mmproj_model"], {
      text_model: 4_000_000_000,
      mmproj_model: 1_000_000_000,
    });
    expect(weights[0]).toBeCloseTo(0.8, 4);
    expect(weights[1]).toBeCloseTo(0.2, 4);

    // Very small projector still receives at least ~7-8% of the bar.
    const tinySidecar = resolveStageWeights(["text_model", "mmproj_model"], {
      text_model: 10_000_000_000,
      mmproj_model: 10_000_000,
    });
    expect(tinySidecar[1]).toBeGreaterThan(0.07);
    expect((tinySidecar[0] ?? 0) + (tinySidecar[1] ?? 0)).toBeCloseTo(1, 6);
  });

  it("stays indeterminate during initial mmap setup and progresses monotonically across stages", () => {
    const tracker = new ModelLoadProgressTracker({
      stageBytes: {
        text_model: 3_000_000_000,
        mmproj_model: 1_000_000_000,
      },
      useMmap: true,
    });

    // Initial connection before progress object appears -> indeterminate
    expect(tracker.apply({ status: "loading" })).toEqual({
      progress: null,
      stage: "starting",
      detail: formatLoadStageDetail("starting"),
    });

    // First stage at value 0 during mmap -> stays indeterminate ("Mapping model weights")
    expect(
      tracker.apply({
        status: "loading",
        stages: ["text_model", "mmproj_model"],
        currentStage: "text_model",
        stageValue: 0,
      }),
    ).toEqual({
      progress: null,
      stage: "text_model",
      detail: "Mapping model weights",
    });

    // Once llama.cpp begins tensor upload (value ~0.50 on mmap), switches to real percentage
    // 0.75 * 0.50 = 37.5% -> 38%
    expect(
      tracker.apply({
        status: "loading",
        stages: ["text_model", "mmproj_model"],
        currentStage: "text_model",
        stageValue: 0.5,
      }),
    ).toEqual({
      progress: 38,
      stage: "text_model",
      detail: "Loading model weights",
    });

    // Text model finishes -> 75%
    expect(
      tracker.apply({
        status: "loading",
        stages: ["text_model", "mmproj_model"],
        currentStage: "text_model",
        stageValue: 1,
      }),
    ).toEqual({
      progress: 75,
      stage: "text_model",
      detail: "Loading model weights",
    });

    // Transitional stage switch (`progress: { stage: "mmproj_model" }`) keeps 75% and updates label
    expect(
      tracker.apply({
        status: "loading",
        currentStage: "mmproj_model",
      }),
    ).toEqual({
      progress: 75,
      stage: "mmproj_model",
      detail: "Loading vision/audio projector",
    });

    // mmproj_model at value 0 stays at 75% (never drops to indeterminate or 0%)
    expect(
      tracker.apply({
        status: "loading",
        stages: ["text_model", "mmproj_model"],
        currentStage: "mmproj_model",
        stageValue: 0,
      }),
    ).toEqual({
      progress: 75,
      stage: "mmproj_model",
      detail: "Loading vision/audio projector",
    });

    // mmproj_model at 0.5 -> 75% + 12.5% = 88%
    expect(
      tracker.apply({
        status: "loading",
        stages: ["text_model", "mmproj_model"],
        currentStage: "mmproj_model",
        stageValue: 0.5,
      }),
    ).toEqual({
      progress: 88,
      stage: "mmproj_model",
      detail: "Loading vision/audio projector",
    });

    // mmproj_model finishes -> 100% finalizing
    expect(
      tracker.apply({
        status: "loading",
        stages: ["text_model", "mmproj_model"],
        currentStage: "mmproj_model",
        stageValue: 1,
      }),
    ).toEqual({
      progress: 100,
      stage: "finalizing",
      detail: "Finalizing context",
    });
  });

  it("streams snapshots from /models/sse and exits cleanly on loaded or HTTP 404", async () => {
    const encoder = new TextEncoder();
    const sseBody = [
      `data: ${JSON.stringify({ event: "status_change", data: { status: "loading", progress: { stages: ["text_model"], current: "text_model", value: 0 } } })}\n\n`,
      `data: ${JSON.stringify({ event: "status_change", data: { status: "loading", progress: { stages: ["text_model"], current: "text_model", value: 0.6 } } })}\n\n`,
      `data: ${JSON.stringify({ event: "status_change", data: { status: "loaded" } })}\n\n`,
    ].join("");

    const snapshots: ModelLoadProgressSnapshot[] = [];
    const controller = new AbortController();
    await watchModelLoadProgress({
      port: 12345,
      signal: controller.signal,
      useMmap: true,
      fetchImpl: asFetch(
        async () =>
          new Response(
            new ReadableStream({
              start(ctrl) {
                ctrl.enqueue(encoder.encode(sseBody));
                ctrl.close();
              },
            }),
            { status: 200, headers: { "Content-Type": "text/event-stream" } },
          ),
      ),
      onSnapshot: (snap) => snapshots.push(snap),
    });

    expect(snapshots[0]).toEqual({
      progress: null,
      stage: "text_model",
      detail: "Mapping model weights",
    });
    expect(snapshots.at(-1)).toEqual({
      progress: 100,
      stage: "finalizing",
      detail: "Finalizing context",
    });

    // Older llama-server without /models/sse returns 404 and exits immediately without retrying.
    let calls = 0;
    await watchModelLoadProgress({
      port: 12345,
      signal: new AbortController().signal,
      fetchImpl: asFetch(async () => {
        calls += 1;
        return new Response("Not Found", { status: 404 });
      }),
      onSnapshot: () => {},
    });
    expect(calls).toBe(1);
  });
});
